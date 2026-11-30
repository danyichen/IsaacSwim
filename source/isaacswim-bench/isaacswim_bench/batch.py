"""Station keeping and currents for many vehicles at once."""

from __future__ import annotations

import math

import numpy as np
import torch

__all__ = ["BatchKeeper", "BatchCurrent", "quat_rotate_inverse", "rpy"]


def quat_rotate_inverse(q, v):
    w, u = q[:, 0:1], -q[:, 1:4]
    return v + 2.0 * np.cross(u, np.cross(u, v) + w * v)


def quat_rotate(q, v):
    w, u = q[:, 0:1], q[:, 1:4]
    return v + 2.0 * np.cross(u, np.cross(u, v) + w * v)


def rpy(q):
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    roll = np.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2.0 * (w * y - z * x), -1.0, 1.0))
    yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return roll, pitch, yaw


def wrap(a):
    return np.mod(a + math.pi, 2.0 * math.pi) - math.pi


class BatchKeeper:
    def __init__(self, num_envs: int, *, kp=(250.0, 250.0, 250.0), kd=(120.0, 120.0, 120.0),
                 ki=25.0, yaw_kp: float = 20.0, yaw_kd: float = 8.0,
                 attitude_kp: float = 30.0, attitude_kd: float = 10.0,
                 i_clamp: float = 25.0, v_max: float = 0.35, damping=None):
        self.num_envs = int(num_envs)
        self.kp = np.asarray(kp, dtype=np.float64)
        self.kd = np.asarray(kd, dtype=np.float64)
        self.ki = np.broadcast_to(np.asarray(ki, dtype=np.float64), (self.num_envs, 3)).copy()
        self.yaw_kp, self.yaw_kd = float(yaw_kp), float(yaw_kd)
        self.attitude_kp, self.attitude_kd = float(attitude_kp), float(attitude_kd)
        self.i_clamp, self.v_max = float(i_clamp), float(v_max)
        d = np.zeros((2, 4)) if damping is None else np.asarray(damping, dtype=np.float64)
        self.damping = d.reshape(2, 4)
        self.err_cap = np.where(self.kp > 0, self.v_max * self.kd / np.maximum(self.kp, 1e-9),
                                np.inf)
        self.i = np.zeros((self.num_envs, 3))

    def reset(self, env_ids=None) -> None:
        if env_ids is None:
            self.i[:] = 0.0
        else:
            self.i[env_ids] = 0.0

    def command(self, *, pos_w, quat_w, lin_vel_b, ang_vel_b, target_pos, target_yaw, dt,
                target_vel=None, target_yaw_rate=None):
        err_w = target_pos - pos_w
        err_b = quat_rotate_inverse(quat_w, err_w)
        err_p = np.clip(err_b, -self.err_cap, self.err_cap)

        self.i += err_b * dt
        i_force = np.clip(self.ki * self.i, -self.i_clamp, self.i_clamp)
        with np.errstate(divide="ignore", invalid="ignore"):
            self.i = np.where(self.ki > 0, i_force / np.maximum(self.ki, 1e-9), self.i)

        n = len(pos_w)
        v_ref = np.zeros((n, 3)) if target_vel is None else quat_rotate_inverse(quat_w, target_vel)
        r_ref = np.zeros(n) if target_yaw_rate is None else np.asarray(target_yaw_rate, float)
        lin, quad = self.damping
        ref = np.concatenate([v_ref, r_ref[:, None]], axis=1)
        drag = lin * ref + quad * np.abs(ref) * ref

        force_b = self.kp * err_p - self.kd * (lin_vel_b - v_ref) + i_force + drag[:, :3]
        roll, pitch, yaw = rpy(quat_w)
        yaw_err = wrap(np.asarray(target_yaw, dtype=np.float64) - yaw)
        moment_b = np.stack([
            -self.attitude_kp * roll - self.attitude_kd * ang_vel_b[:, 0],
            -self.attitude_kp * pitch - self.attitude_kd * ang_vel_b[:, 1],
            self.yaw_kp * yaw_err - self.yaw_kd * (ang_vel_b[:, 2] - r_ref) + drag[:, 3],
        ], axis=1)
        return np.concatenate([force_b, moment_b], axis=1)


def _shear(pos, seabed_z, layer):
    height = (pos[..., 2] - seabed_z).clamp(min=0.0)
    return (height / layer).clamp(0.0, 1.0).pow(1.0 / 7.0).unsqueeze(-1)


class BatchCurrent:
    def __init__(self, num_envs: int, *, seabed_z, layer: float = 1.5, device="cpu"):
        self.num_envs = int(num_envs)
        self.seabed_z = torch.as_tensor(np.broadcast_to(np.asarray(seabed_z, dtype=np.float32),
                                                        (self.num_envs,)).copy(), device=device)
        self.layer = float(layer)
        self.device = device
        self.mean = np.zeros((self.num_envs, 3))
        self.sigma = np.zeros((self.num_envs, 3))
        self.tau = np.ones(self.num_envs)
        self.gust = np.zeros((self.num_envs, 3))
        self.rngs: list[np.random.Generator | None] = [None] * self.num_envs
        self.vec = torch.zeros(self.num_envs, 3, device=device)
        self._gusty: list[int] = []

    def set(self, i: int, *, mean, sigma=(0.0, 0.0, 0.0), tau: float = 1.0, seed=None,
            reset: bool = True) -> None:
        self.mean[i] = mean
        self.sigma[i] = sigma
        self.tau[i] = float(tau)
        if reset:
            self.gust[i] = 0.0
            self.rngs[i] = None if seed is None else np.random.default_rng(seed)
        self._gusty = [k for k, r in enumerate(self.rngs) if r is not None]
        self._refresh()

    def _refresh(self) -> None:
        self.vec.copy_(torch.from_numpy(self.mean + self.gust).float())

    def step(self, dt: float) -> None:
        if not self._gusty:
            return
        for k in self._gusty:
            a = math.exp(-dt / self.tau[k])
            noise = self.rngs[k].standard_normal(3)
            self.gust[k] = a * self.gust[k] + self.sigma[k] * math.sqrt(1.0 - a * a) * noise
        self._refresh()

    def rows(self, env_ids):
        return _Rows(self, torch.as_tensor(np.asarray(env_ids), device=self.device))

    def __call__(self, pos: torch.Tensor) -> torch.Tensor:
        shape = (self.num_envs,) + (1,) * (pos.dim() - 2) + (3,)
        z = self.seabed_z.view(shape[:-1])
        v = self.vec.to(pos.device).view(shape)
        return v * _shear(pos, z.to(pos.device), self.layer)


class _Rows:
    def __init__(self, field: BatchCurrent, idx: torch.Tensor):
        self.field, self.idx = field, idx

    def step(self, dt: float) -> None:
        pass

    def __call__(self, pos: torch.Tensor) -> torch.Tensor:
        f = self.field
        shape = (len(self.idx),) + (1,) * (pos.dim() - 2) + (3,)
        z = f.seabed_z[self.idx].view(shape[:-1]).to(pos.device)
        v = f.vec[self.idx].to(pos.device).view(shape)
        return v * _shear(pos, z, f.layer)
