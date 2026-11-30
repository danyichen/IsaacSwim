from __future__ import annotations

import math

import numpy as np
import torch

from isaacswim.assets.bluerov import BLUEROV2_DAMPING, StationKeeper
from isaacswim.flow import GustyCurrent, Uniform
from isaacswim.np_math import rpy_to_quat
from isaacswim_bench.batch import BatchCurrent, BatchKeeper
from isaacswim_bench.nav import BatchNav, DeadReckoning, Instruments, NavConfig


def _states(rng, n):
    q = np.array([rpy_to_quat(rng.normal(0, 0.1, 3)) for _ in range(n)])
    return (rng.normal(0, 1, (n, 3)), q, rng.normal(0, 0.2, (n, 3)), rng.normal(0, 0.1, (n, 3)))


def test_batch_keeper_matches_one_station_keeper_per_row():
    rng = np.random.default_rng(1)
    n = 5
    ki = rng.uniform(5, 40, n)
    singles = [StationKeeper(ki=(k,) * 3, damping=BLUEROV2_DAMPING) for k in ki]
    batch = BatchKeeper(n, ki=np.repeat(ki[:, None], 3, axis=1), damping=BLUEROV2_DAMPING)
    for _ in range(50):
        p, q, v, w = _states(rng, n)
        target, yaw = rng.normal(0, 1, (n, 3)), rng.uniform(-3, 3, n)
        vel, rate = rng.normal(0, 0.1, (n, 3)), rng.normal(0, 0.1, n)
        got = batch.command(pos_w=p, quat_w=q, lin_vel_b=v, ang_vel_b=w, target_pos=target,
                            target_yaw=yaw, dt=1 / 120, target_vel=vel, target_yaw_rate=rate)
        for i, keeper in enumerate(singles):
            want, _ = keeper.command(pos_w=p[i], quat_w=q[i], lin_vel_b=v[i], ang_vel_b=w[i],
                                     target_pos=target[i], target_yaw=yaw[i], dt=1 / 120,
                                     target_vel=vel[i], target_yaw_rate=rate[i])
            np.testing.assert_allclose(got[i], want, rtol=1e-12, atol=1e-12)


def test_batch_nav_matches_dead_reckoning_with_the_same_noise_streams():
    rng = np.random.default_rng(2)
    n, dt, cfg = 4, 1 / 120, NavConfig().scaled(3.0)
    navs, inss = [], []
    batch = BatchNav(n, cfg)
    for i in range(n):
        q0 = rpy_to_quat((0, 0, 0.3 * i))
        ins = Instruments(cfg, np.random.default_rng([i, 7]))
        nav = DeadReckoning(cfg)
        nav.reset(np.full(3, float(i)), q0)
        batch.reset(i, np.full(3, float(i)), q0, Instruments(cfg, np.random.default_rng([i, 7])))
        navs.append(nav)
        inss.append(ins)
    clock = np.full(n, math.inf)
    rows = np.arange(n)
    seabed = -4.0
    for _ in range(300):
        p, q, v, w = _states(rng, n)
        p[3, 2] = seabed + 40.0
        batch.update(dt, rows, p, q, v, w, seabed)
        for i in range(n):
            ins, nav = inss[i], navs[i]
            quat, rates = ins.ahrs(q[i], w[i])
            dvl, ok = None, True
            clock[i] += dt
            if clock[i] >= 1.0 / cfg.dvl_hz - 1e-9:
                clock[i] = 0.0
                dvl, ok = ins.dvl(v[i], float(p[i, 2]) - seabed)
            nav.update(dt, quat=quat, ang_vel_b=rates, depth_z=ins.depth_z(p[i]), dvl=dvl,
                       dvl_valid=ok)
    for i in range(n):
        np.testing.assert_allclose(batch.pos[i], navs[i].pos, rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(batch.quat[i], navs[i].quat, rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(batch.vel_b[i], navs[i].vel_b, rtol=1e-10, atol=1e-12)
        assert batch.lock[i] == navs[i].lock
        assert math.isclose(batch.yaw(i), navs[i].yaw, abs_tol=1e-12)
    assert not batch.lock[3]


def test_batch_current_matches_gusty_and_uniform_fields():
    seabed, dt = -4.0, 1 / 120
    gusty = GustyCurrent(mean=(0.1, 0.05, 0.0), sigma=(0.05, 0.05, 0.02), tau=2.0,
                         seabed_z=seabed, seed=9)
    calm = Uniform((0.0, -0.2, 0.0), seabed_z=seabed, layer=1.5)
    batch = BatchCurrent(2, seabed_z=seabed)
    batch.set(0, mean=(0.1, 0.05, 0.0), sigma=(0.05, 0.05, 0.02), tau=2.0, seed=9)
    batch.set(1, mean=(0.0, -0.2, 0.0))
    pos = torch.tensor([[[0.0, 0.0, -3.5], [1.0, 2.0, -1.0]]] * 2)
    for _ in range(100):
        gusty.step(dt)
        calm.step(dt)
        batch.step(dt)
    got = batch(pos)
    torch.testing.assert_close(got[0], gusty(pos[0]))
    torch.testing.assert_close(got[1], calm(pos[1]))
    torch.testing.assert_close(batch.rows([1])(pos[1:]), calm(pos[1:]))
