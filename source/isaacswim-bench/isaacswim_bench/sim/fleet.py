"""Every environment's vehicle, props and water in one physics scene, stepped as a batch."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch
from isaaclab.assets import Articulation

from isaacswim.actuators import JointServos, ThrusterArray, Thrusters
from isaacswim.assets.bluerov import BLUEROV2_DAMPING, build_hydro, gripper_shapes, robot_cfg
from isaacswim.control import VehicleState
from isaacswim.isaaclab import Vehicle, _lab

from ..batch import BatchCurrent, BatchKeeper
from ..core import yaw_quat
from ..nav import BatchNav
from ..platform import ARM_JOINTS, GRIP_JOINT
from . import scene as sc

__all__ = ["Fleet"]

SERVOS = {"arm": list(ARM_JOINTS), "camera": ["camera_mount_joint"], "gripper": [GRIP_JOINT]}


class _Props:
    def __init__(self, name, obj, envs, dynamic):
        self.name, self.obj, self.envs, self.dynamic = name, obj, list(envs), dynamic
        self.hydro = None
        self.moving = True


class Fleet:
    def __init__(self, sim, *, usd, physics_dt: float):
        self.sim = sim
        self.usd = usd
        self.physics_dt = float(physics_dt)
        self.slots = []
        self.robot = None
        self._cfg = None
        self._stamp = 0
        self._fetched = (-1, None)

    @property
    def num_envs(self) -> int:
        return len(self.slots)

    def add(self, slot) -> int:
        self.slots.append(slot)
        return len(self.slots) - 1

    def spawn_vehicle(self, root: str, pos, quat, joint_pos: dict) -> None:
        cfg = robot_cfg(self.usd, pos=pos, quat=quat, joint_pos=joint_pos)
        cfg.spawn.func(f"{root}/rov", cfg.spawn, translation=cfg.init_state.pos,
                       orientation=cfg.init_state.rot)
        if self._cfg is None:
            self._cfg = cfg

    def build(self) -> None:
        n = self.num_envs
        roots = [s.root for s in self.slots]
        if n == 1:
            pattern = roots[0]
        else:
            if roots != [f"/World/envs/env_{i}" for i in range(n)]:
                raise ValueError("batched environments live at /World/envs/env_<i>")
            pattern = "/World/envs/env_.*"
        cfg = self._cfg.replace(prim_path=f"{pattern}/rov", spawn=None)
        self.robot = Articulation(cfg)
        layouts = [s.layout for s in self.slots]
        shared = n == 1 or all(
            s.task.name == self.slots[0].task.name and layouts[0].same_layout(lay)
            for s, lay in zip(self.slots, layouts)
        )
        self.props: list[_Props] = []
        self.prop_rows: list[dict[str, tuple[_Props, int]]] = [{} for _ in range(n)]
        groups = [(pattern, range(n))] if shared else [(r, [i]) for i, r in enumerate(roots)]
        for root, envs in groups:
            layout = layouts[envs[0]]
            for name, obj in sc.prop_objects(layout, root).items():
                g = _Props(name, obj, envs, layout.prop(name).kind == "dynamic")
                self.props.append(g)
                for row, i in enumerate(envs):
                    self.prop_rows[i][name] = (g, row)

    def initialize(self) -> None:
        n = self.num_envs
        self.device = self.sim.device
        self._check_order()
        urdf = self.usd.with_suffix(".urdf")
        seabed = np.array([s.task.seabed_z for s in self.slots])
        self.seabed = seabed
        self.origins = np.array([s.origin for s in self.slots], dtype=np.float64)
        self.hydro, _ = build_hydro(
            self.robot, urdf, current=(0.0, 0.0, 0.0), surface_z=None,
            seabed_z=float(seabed[0]), device=self.device,
            extra_geom=gripper_shapes(self.usd.parent),
        )
        self.current = BatchCurrent(n, seabed_z=seabed, device=self.device)
        self.hydro.cfg.current_fn = self.current
        self.hydro.set_medium(self.hydro.cfg.medium)
        for g in self.props:
            layout = self.slots[g.envs[0]].layout
            if g.dynamic and g.name not in {j.body for j in layout.joints}:
                g.hydro = sc.prop_hydro(layout.prop(g.name), g.obj)
                g.hydro.cfg.current_fn = self.current.rows(g.envs)
                g.hydro.set_medium(g.hydro.cfg.medium)
        self.dynamic = [g for g in self.props if g.dynamic]
        self.thrusters = Thrusters(ThrusterArray(self.usd.parent / "thrusters.json"),
                                   body="base_link")
        self.servos = {k: JointServos(v, rate=None if k == "gripper" else 0.5, name=k)
                       for k, v in SERVOS.items()}
        self.vehicle = Vehicle(self.robot, hydro=self.hydro, seabed_z=float(seabed[0]),
                               actuators=[self.thrusters, *self.servos.values()])
        self.setpoints = {k: s.setpoint.detach().cpu().numpy().copy()
                          for k, s in self.servos.items()}
        self._dirty = set()
        self.keeper = BatchKeeper(n, ki=[[s.task.keeper_ki] * 3 for s in self.slots],
                                  damping=BLUEROV2_DAMPING)
        cfgs = [s.nav_cfg for s in self.slots]
        if any(c != cfgs[0] for c in cfgs):
            raise ValueError("batched environments need one navigation configuration")
        self.nav = BatchNav(n, cfgs[0])
        self.nav_rows = np.array([i for i, s in enumerate(self.slots) if s.nav_mode == "dvl"],
                                 dtype=np.int64)
        self._os_nav = any(s.oceansim for s in self.slots)
        self.jidx = {name: i for i, name in enumerate(self.robot.joint_names)}
        self.target_pos = np.zeros((n, 3))
        self.target_yaw = np.zeros(n)
        self.target_vel = np.zeros((n, 3))
        self.target_rate = np.zeros(n)
        self.wrench = np.zeros((n, 6))
        self.has_wrench = np.zeros(n, dtype=bool)
        self.scale = np.ones(n)

    def _check_order(self) -> None:
        view = _lab.physx_view(self.robot)
        paths = list(getattr(view, "prim_paths", None) or [])
        for i, s in enumerate(self.slots):
            if paths and not paths[i].startswith(f"{s.root}/"):
                raise RuntimeError(f"vehicle {i} is {paths[i]}, expected one under {s.root}")

    def set_servo(self, i: int, group: str, values) -> None:
        servo = self.servos[group]
        row = self.setpoints[group][i]
        if isinstance(values, dict):
            for name, v in values.items():
                row[servo._col[name]] = float(v)
        else:
            row[:] = np.asarray(values, dtype=np.float64)
        self._dirty.add(group)

    def set_target(self, i: int, pos, yaw, wrench=None, vel=None, rate=0.0) -> None:
        self.target_pos[i] = pos
        self.target_yaw[i] = yaw
        self.target_vel[i] = 0.0 if vel is None else vel
        self.target_rate[i] = rate
        self.has_wrench[i] = wrench is not None
        if wrench is not None:
            self.wrench[i] = wrench

    def reset_vehicle(self, i: int, pos_w, yaw: float, joint_pos: dict) -> None:
        r, dev = self.robot, self.device
        ids = torch.tensor([i], dtype=torch.long, device=dev)
        pose = torch.tensor([[*pos_w, *yaw_quat(yaw)]], dtype=torch.float32, device=dev)
        _lab.write_root_pose(r, pose, ids)
        _lab.write_root_velocity(r, torch.zeros(1, 6, device=dev), ids)
        q = _lab.data(r).default_joint_pos[i:i + 1].clone()
        for name, v in joint_pos.items():
            if name in self.jidx:
                q[0, self.jidx[name]] = float(v)
        _lab.write_joint_state(r, q, torch.zeros_like(q), ids)
        _lab.set_joint_position_target(r, q, env_ids=ids)
        r.reset(ids)
        self.vehicle.reset(env_ids=ids)
        for k, servo in self.servos.items():
            self.setpoints[k][i] = servo._default[i].detach().cpu().numpy()
            self._dirty.add(k)
        self.keeper.reset([i])
        self.scale[i] = 1.0
        self._stamp += 1

    def place_prop(self, i: int, name: str, pos_w, quat) -> None:
        g, row = self.prop_rows[i][name]
        sc.write_pose(g.obj, pos_w, quat, self.device, env_ids=[row])
        self._stamp += 1

    def physics_step(self, props_all: bool = True) -> None:
        self._before(props_all)
        self.sim.step(render=False)
        self._after()

    def _state(self):
        d = _lab.data(self.robot)
        st = torch.cat([d.root_pos_w, d.root_quat_w, d.root_lin_vel_b, d.root_ang_vel_b], 1)
        return st.detach().cpu().numpy().astype(np.float64)

    def _before(self, props_all: bool) -> None:
        dt = self.physics_dt
        st = self._state()
        p, q, v, w = st[:, 0:3] - self.origins, st[:, 3:7], st[:, 7:10], st[:, 10:13]
        rows = self.nav_rows
        if len(rows):
            states = None
            if self._os_nav:
                t = lambda x: torch.as_tensor(np.asarray(x, dtype=np.float32))[None]  # noqa: E731
                states = [SimpleNamespace(pos_w=t(st[i, 0:3]), quat_w=t(q[i]), lin_vel_b=t(v[i]))
                          for i in rows]
            self.nav.update(dt, rows, p[rows], q[rows], v[rows], w[rows], self.seabed[rows],
                            states)
            p[rows], q[rows] = self.nav.pos[rows], self.nav.quat[rows]
            v[rows], w[rows] = self.nav.vel_b[rows], self.nav.ang_vel_b[rows]
        W = self.keeper.command(pos_w=p, quat_w=q, lin_vel_b=v, ang_vel_b=w,
                                target_pos=self.target_pos, target_yaw=self.target_yaw, dt=dt,
                                target_vel=self.target_vel, target_yaw_rate=self.target_rate)
        if self.has_wrench.any():
            W[self.has_wrench] = self.wrench[self.has_wrench]
        command = {"thrusters": torch.as_tensor(W, dtype=torch.float64, device=self.device)}
        for k in self._dirty:
            command[k] = torch.as_tensor(self.setpoints[k], device=self.device)
        self._dirty.clear()
        self.vehicle.command(command)
        self.vehicle.apply(dt)
        np.minimum(self.scale, self.thrusters.info["scale"].numpy(), out=self.scale)
        for g in self.props:
            if g.hydro is None:
                continue
            if props_all:
                g.hydro.apply()
                vel = _lab.data(g.obj).body_com_vel_w[:, 0]
                g.moving = bool(((vel[:, :3].norm(dim=-1) > 5e-3)
                                 | (vel[:, 3:].norm(dim=-1) > 5e-2)).any())
            elif g.moving:
                g.hydro.apply()
        for g in self.dynamic:
            g.obj.write_data_to_sim()

    def _after(self) -> None:
        dt = self.physics_dt
        self.vehicle.update(dt)
        self._stamp += 1
        followers = [(i, s._followers) for i, s in enumerate(self.slots) if s._followers]
        if followers:
            st = self._state()
            for i, mounted in followers:
                for sensor in mounted:
                    sensor.follow(st[i, 0:3], st[i, 3:7])
        for g in self.dynamic:
            g.obj.update(dt)
        for s in self.slots:
            if s.on_physics_step is not None:
                s.on_physics_step()

    def fetch(self) -> dict:
        if self._fetched[0] == self._stamp:
            return self._fetched[1]
        d = _lab.data(self.robot)
        out = {"root": self._state(),
               "joint_pos": d.joint_pos.detach().cpu().numpy().astype(np.float64)}
        for g in self.dynamic:
            o = _lab.data(g.obj)
            out[g] = torch.cat([o.root_pos_w, o.root_quat_w], 1).detach().cpu().numpy() \
                .astype(np.float64)
        self._fetched = (self._stamp, out)
        return out

    def prop_pose(self, i: int, name: str, view: dict):
        g, row = self.prop_rows[i][name]
        x = view[g][row]
        return x[0:3] - self.origins[i], x[3:7]

    def vehicle_state(self, i: int) -> VehicleState:
        d = _lab.data(self.robot)
        s = slice(i, i + 1)
        return VehicleState(pos_w=d.root_pos_w[s], quat_w=d.root_quat_w[s],
                            lin_vel_b=d.root_lin_vel_b[s], ang_vel_b=d.root_ang_vel_b[s],
                            joint_pos=d.joint_pos[s], joint_vel=d.joint_vel[s],
                            joint_names=list(self.robot.joint_names),
                            body_names=list(self.robot.body_names),
                            time=self.slots[i]._t)
