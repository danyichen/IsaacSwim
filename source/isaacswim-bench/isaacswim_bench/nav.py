from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from isaacswim.np_math import quat_apply, quat_mul, quat_to_rpy, rpy_to_quat

__all__ = ["NavConfig", "Instruments", "DeadReckoning", "BatchNav", "yaw_rotate"]


@dataclass
class NavConfig:
    dvl_hz: float = 10.0
    dvl_sigma: float = 0.003
    dvl_scale_sigma: float = 0.005
    heading_bias_deg: float = 0.5
    attitude_sigma: float = 0.005
    gyro_sigma: float = 0.002
    depth_sigma: float = 0.01
    depth_tau: float = 0.5
    dropout_tau: float = 1.0

    def scaled(self, k: float) -> NavConfig:
        return NavConfig(dvl_hz=self.dvl_hz, dvl_sigma=k * self.dvl_sigma,
                         dvl_scale_sigma=k * self.dvl_scale_sigma,
                         heading_bias_deg=k * self.heading_bias_deg,
                         attitude_sigma=k * self.attitude_sigma,
                         gyro_sigma=k * self.gyro_sigma, depth_sigma=k * self.depth_sigma,
                         depth_tau=self.depth_tau, dropout_tau=self.dropout_tau)


def yaw_rotate(q, yaw: float) -> np.ndarray:
    return quat_mul(np.asarray(rpy_to_quat((0.0, 0.0, yaw))), np.asarray(q, dtype=np.float64))


def _small_rotation(rng, sigma: float) -> np.ndarray:
    half = 0.5 * rng.normal(0.0, sigma, 3)
    q = np.array([1.0, *half])
    return q / np.linalg.norm(q)


class Instruments:
    def __init__(self, cfg: NavConfig, rng: np.random.Generator, *, dvl=None,
                 barometer=None, surface_z: float = 0.0, max_altitude: float = 30.0):
        self.cfg, self.rng = cfg, rng
        self.os_dvl, self.os_baro = dvl, barometer
        self.surface_z, self.max_altitude = float(surface_z), float(max_altitude)
        self.heading_bias = math.radians(rng.normal(0.0, cfg.heading_bias_deg))
        self.dvl_scale = 1.0 + rng.normal(0.0, cfg.dvl_scale_sigma)

    def ahrs(self, quat, ang_vel_b):
        q = quat_mul(np.asarray(quat, dtype=np.float64),
                     _small_rotation(self.rng, self.cfg.attitude_sigma))
        w = np.asarray(ang_vel_b, dtype=np.float64) + self.rng.normal(0, self.cfg.gyro_sigma, 3)
        return yaw_rotate(q, self.heading_bias), w

    def depth_z(self, pos, state=None) -> float:
        if self.os_baro is not None:
            return self.surface_z - float(self.os_baro.measure(state)[0])
        return float(pos[2]) + self.rng.normal(0.0, self.cfg.depth_sigma)

    def dvl(self, lin_vel_b, altitude: float, state=None):
        if self.os_dvl is not None:
            v, ok = self.os_dvl.measure(state)
            v, ok = v[0].detach().cpu().numpy().astype(np.float64), bool(ok[0])
        else:
            ok = altitude <= self.max_altitude
            v = np.asarray(lin_vel_b, dtype=np.float64) \
                + self.rng.normal(0.0, self.cfg.dvl_sigma, 3)
        return (v * self.dvl_scale if ok else np.zeros(3)), ok


class DeadReckoning:
    def __init__(self, cfg: NavConfig):
        self.cfg = cfg
        self.reset(np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0]))

    def reset(self, pos, quat) -> None:
        self.pos = np.asarray(pos, dtype=np.float64).copy()
        self.quat = np.asarray(quat, dtype=np.float64).copy()
        self.vel_b = np.zeros(3)
        self.ang_vel_b = np.zeros(3)
        self.lock = True

    @property
    def yaw(self) -> float:
        return quat_to_rpy(self.quat)[2]

    def update(self, dt: float, *, quat, ang_vel_b, depth_z: float,
               dvl=None, dvl_valid: bool = True) -> None:
        self.quat = np.asarray(quat, dtype=np.float64)
        self.ang_vel_b = np.asarray(ang_vel_b, dtype=np.float64)
        if dvl is not None:
            self.lock = bool(dvl_valid)
            if self.lock:
                self.vel_b = np.asarray(dvl, dtype=np.float64).copy()
        if not self.lock:
            self.vel_b = self.vel_b * math.exp(-dt / self.cfg.dropout_tau)
        v_w = quat_apply(self.quat, self.vel_b)
        self.pos[:2] += v_w[:2] * dt
        a = dt / (self.cfg.depth_tau + dt)
        self.pos[2] = (1.0 - a) * (self.pos[2] + v_w[2] * dt) + a * float(depth_z)


def _qmul(a, b):
    aw, ax, ay, az = a[:, 0], a[:, 1], a[:, 2], a[:, 3]
    bw, bx, by, bz = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    return np.stack([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], axis=1)


class BatchNav:
    def __init__(self, num_envs: int, cfg: NavConfig):
        self.num_envs = int(num_envs)
        self.cfg = cfg
        n = self.num_envs
        self.pos = np.zeros((n, 3))
        self.quat = np.tile([1.0, 0.0, 0.0, 0.0], (n, 1))
        self.vel_b = np.zeros((n, 3))
        self.ang_vel_b = np.zeros((n, 3))
        self.lock = np.ones(n, dtype=bool)
        self.clock = np.full(n, math.inf)
        self.instruments: list[Instruments | None] = [None] * n
        self._bias_q = np.tile([1.0, 0.0, 0.0, 0.0], (n, 1))
        self._scale = np.ones(n)
        self._max_alt = np.full(n, 30.0)

    def reset(self, i: int, pos, quat, instruments: Instruments) -> None:
        self.pos[i] = pos
        self.quat[i] = quat
        self.vel_b[i] = 0.0
        self.ang_vel_b[i] = 0.0
        self.lock[i] = True
        self.clock[i] = math.inf
        self.instruments[i] = instruments
        self._bias_q[i] = rpy_to_quat((0.0, 0.0, instruments.heading_bias))
        self._scale[i] = instruments.dvl_scale
        self._max_alt[i] = instruments.max_altitude

    def yaw(self, i: int) -> float:
        return quat_to_rpy(self.quat[i])[2]

    def update(self, dt: float, rows, pos, quat, lin_vel_b, ang_vel_b, seabed_z, states=None):
        cfg = self.cfg
        self.clock[rows] += dt
        due = self.clock[rows] >= 1.0 / cfg.dvl_hz - 1e-9
        self.clock[rows[due]] = 0.0
        k = len(rows)
        z = np.zeros((k, 10))
        own = np.ones(k, dtype=bool)
        for j, i in enumerate(rows):
            ins = self.instruments[i]
            if ins.os_dvl is not None or ins.os_baro is not None:
                own[j] = False
                continue
            z[j, :6 + 3 * due[j] + 1] = ins.rng.standard_normal(7 + 3 * due[j])
        n6 = z[:, 6:9]
        last = np.where(due, 9, 6)
        depth_noise = z[np.arange(k), last]

        half = 0.5 * cfg.attitude_sigma * z[:, 0:3]
        small = np.concatenate([np.ones((k, 1)), half], axis=1)
        small /= np.linalg.norm(small, axis=1, keepdims=True)
        q_meas = _qmul(self._bias_q[rows], _qmul(quat, small))
        w_meas = ang_vel_b + cfg.gyro_sigma * z[:, 3:6]
        alt = pos[:, 2] - seabed_z
        dvl_ok = alt <= self._max_alt[rows]
        dvl_v = (lin_vel_b + cfg.dvl_sigma * n6) * np.where(dvl_ok, self._scale[rows], 0.0)[:, None]
        depth = pos[:, 2] + cfg.depth_sigma * depth_noise

        for j in np.flatnonzero(~own):
            i = rows[j]
            ins = self.instruments[i]
            state = None if states is None else states[j]
            q_meas[j], w_meas[j] = ins.ahrs(quat[j], ang_vel_b[j])
            if due[j]:
                dvl_v[j], dvl_ok[j] = ins.dvl(lin_vel_b[j], float(alt[j]), state)
            depth[j] = ins.depth_z(pos[j], state)

        self.quat[rows] = q_meas
        self.ang_vel_b[rows] = w_meas
        lock = self.lock[rows]
        lock[due] = dvl_ok[due]
        self.lock[rows] = lock
        vel = self.vel_b[rows]
        fresh = due & lock
        vel[fresh] = dvl_v[fresh]
        vel[~lock] *= math.exp(-dt / cfg.dropout_tau)
        self.vel_b[rows] = vel
        w, u = q_meas[:, 0:1], q_meas[:, 1:4]
        v_w = vel + 2.0 * np.cross(u, np.cross(u, vel) + w * vel)
        p = self.pos[rows]
        p[:, :2] += v_w[:, :2] * dt
        a = dt / (cfg.depth_tau + dt)
        p[:, 2] = (1.0 - a) * (p[:, 2] + v_w[:, 2] * dt) + a * depth
        self.pos[rows] = p
