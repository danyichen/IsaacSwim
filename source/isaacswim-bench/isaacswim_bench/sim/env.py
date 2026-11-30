from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import isaaclab.sim as sim_utils
import numpy as np

from isaacswim import OceanSimWater
from isaacswim.assets.bluerov import DEFAULT_USD, AlphaIK, ensure_built
from isaacswim.isaaclab import CameraRig, ChaseView, LinkView, ShowcaseVideo
from isaacswim.np_math import wrap_pi

from ..core import CurrentSpec, SceneSpec, Task, World, yaw_quat
from ..envbase import PROPRIO_KEYS, SURFACE_Z, BenchEnv
from ..nav import Instruments, NavConfig, yaw_rotate
from ..platform import (
    ARM_JOINTS,
    GRIP_CLOSED,
    GRIP_JOINT,
    GRIP_OPEN,
    TOOL_MOUNT_JOINT,
    TOOL_OFFSET,
    TOOL_TIP_LINK,
    tool_world,
)
from . import scene as sc
from .fleet import Fleet

__all__ = ["SimEnv", "VIEWS", "make_sim"]

WATERS = {
    "clear_ocean": OceanSimWater(veil="seaclear"),
    "hazy_ocean": OceanSimWater(veil="seaclear", scale=2.6),
    "harbour": OceanSimWater.jerlov("9", veil="murky"),
}

VIEWS = {
    "front": LinkView("base_link", (0.22, 0.0, 0.03), (1.0, 0.0, 0.0), 12.0),
    "arm": LinkView(
        "alpha_m2_1_2_link",
        (0.130, 0.0, -0.020),
        (math.sin(math.radians(-26.1)), 0.0, math.cos(math.radians(-26.1))),
        14.0,
    ),
    "down": LinkView("base_link", (0.65, 0.0, 0.15), (-0.10, 0.0, -1.0), 10.0),
}


CARROT_TAU = 0.5


def make_sim(physics_dt: float, device: str, *, antialiasing="auto", oceansim=False):
    render = {}
    if hasattr(sim_utils, "RenderCfg"):
        render["render"] = sim_utils.RenderCfg(
            antialiasing_mode="FXAA" if antialiasing == "auto" else antialiasing
        )
    sim = sim_utils.SimulationContext(
        sim_utils.SimulationCfg(
            dt=physics_dt,
            device=device,
            gravity=(0.0, 0.0, -9.81),
            enable_scene_query_support=bool(oceansim),
            **render,
        )
    )
    if not render and antialiasing is not None:
        try:
            import omni.replicator.core as rep

            rep.settings.set_render_rtx_realtime(
                antialiasing="DLAA" if antialiasing == "auto" else antialiasing
            )
        except Exception as exc:  # pragma: no cover
            print(f"[isaacswim_bench] antialiasing not set: {exc}", flush=True)
    return sim


class SimEnv(BenchEnv):
    def __init__(
        self,
        task,
        *,
        usd=DEFAULT_USD,
        device: str = "cpu",
        views=("front", "arm"),
        image_size=(128, 128),
        water: str | OceanSimWater | None = "clear_ocean",
        video: bool = False,
        video_height: int = 540,
        video_close: bool = True,
        video_specks: dict | None = None,
        specks_in_views: bool = False,
        arrows_in_views: bool = False,
        antialiasing: str | None = "auto",
        sonar: bool = False,
        sonar_pitch: float = 30.0,
        oceansim: bool = False,
        nav: str = "dvl",
        nav_cfg: NavConfig | None = None,
        physics_dt: float = 1.0 / 120.0,
        layout_seed: int = 0,
        fleet: Fleet | None = None,
        root="/World",
        origin=(0.0, 0.0, 0.0),
        **kw,
    ):
        self.root = root
        self.on_physics_step = None
        self.origin = np.asarray(origin, dtype=np.float64)
        self._shared = fleet is not None
        usd = Path(usd)
        if usd == Path(DEFAULT_USD):
            ensure_built()
        if not usd.is_file():
            raise FileNotFoundError(
                f"{usd} not found -- build the vehicle first: "
                "isaaclab.sh -p scripts/tools/build_bluerov.py"
            )
        urdf = usd.with_suffix(".urdf")
        super().__init__(
            task,
            arm=AlphaIK(
                urdf, tool_offset=TOOL_OFFSET, tip_link=TOOL_TIP_LINK, mount_joint=TOOL_MOUNT_JOINT
            ),
            **kw,
        )
        self.physics_dt = float(physics_dt)
        self.substeps = max(1, round(self.control_dt / self.physics_dt))
        self.control_dt = self.substeps * self.physics_dt
        self.actions.dt = self.control_dt
        self.views = tuple(views)
        unknown = set(self.views) - set(VIEWS) - {"chase"}
        if unknown:
            raise ValueError(f"unknown views {sorted(unknown)}; have {sorted(VIEWS)} and 'chase'")

        layout = task.scene(task.sample(np.random.default_rng(layout_seed)))
        layout.validate()
        self.layout = layout

        self.oceansim = bool(oceansim)
        if nav not in ("dvl", "truth"):
            raise ValueError(f"nav must be 'dvl' or 'truth', not {nav!r}")
        self.nav_mode = nav
        self._sensor_noise = float(kw.get("sensor_noise", 1.0))
        self.nav_cfg = (nav_cfg or NavConfig()).scaled(self._sensor_noise)
        self.instruments: Instruments | None = None
        if fleet is None:
            sim = make_sim(self.physics_dt, device, antialiasing=antialiasing,
                           oceansim=self.oceansim)
            fleet = Fleet(sim, usd=usd, physics_dt=self.physics_dt)
            dome = sim_utils.DomeLightCfg(intensity=900.0, color=(0.62, 0.78, 0.92))
            dome.func("/World/DomeLight", dome)
            ground = sim_utils.GroundPlaneCfg(color=layout.seabed_color)
            ground.func("/World/seabed", ground, translation=(0.0, 0.0, layout.seabed_z))
        self.fleet = fleet
        self.sim = fleet.sim
        self.index = fleet.add(self)
        sc.spawn_props(layout, root=self.root, origin=self.origin)
        sc.add_joints(layout, root=self.root, origin=self.origin)
        import omni.usd

        self.scene_task = task
        self.scenery_roots = task.dress(
            omni.usd.get_context().get_stage(),
            seed=layout_seed,
            root=self.root,
            origin=self.origin,
        )
        self.sonar_pitch = float(sonar_pitch)
        fleet.spawn_vehicle(
            self.root,
            np.asarray(layout.spawn_pos) + self.origin,
            yaw_quat(layout.spawn_yaw),
            self._joint_pose(layout),
        )
        self._device = device
        self._attach = dict(water=water, image_size=image_size, video=video,
                            video_height=video_height, video_close=video_close,
                            video_specks=video_specks, sonar=sonar)
        self.specks_in_views = bool(specks_in_views)
        self.arrows_in_views = bool(arrows_in_views)
        self.video_frame: np.ndarray | None = None
        if not self._shared:
            fleet.build()
            self.attach()
            self.sim.reset()
            fleet.initialize()
            self.initialize()

    @property
    def robot(self):
        return self.fleet.robot

    def attach(self) -> None:
        a, task, device = self._attach, self.task, self._device
        water = WATERS[a["water"]] if isinstance(a["water"], str) else a["water"]
        self.rig = None
        if self.views:
            self.rig = CameraRig(
                self.robot,
                {
                    v: ChaseView(**task.video_view) if v == "chase" else replace(VIEWS[v])
                    for v in self.views
                },
                size=tuple(int(x) for x in a["image_size"]),
                water=water,
                prim_root=f"{self.root}/cam",
                env=self.index,
            )
        self.showcase = None
        if a["video"]:
            self.showcase = ShowcaseVideo(
                self.robot,
                close=replace(VIEWS["arm"]) if a["video_close"] else None,
                chase=ChaseView(**task.video_view),
                height=a["video_height"],
                water=water,
                seabed_z=task.seabed_z,
                prim_root=f"{self.root}/video_cam",
                arrows={
                    "prim_root": f"{self.root}/rov",
                    "marker_path": f"{self.root}/thrust_arrows",
                },
                specks={**(a["video_specks"] or {}), "marker_path": f"{self.root}/current"},
                env=self.index,
            )
        mounted = {}
        if a["sonar"]:
            mounted["sonar"] = self._mount_sonar(device)
        if self.oceansim:
            import isaacswim.oceansim as osim

            self._enable_oceansim()
            mounted["dvl_os"] = osim.DVL(
                self._base_prim(),
                name=self.root.replace("/", "_") + "_dvl",
                max_range=10.0,
                vel_cov=(0.003 * self._sensor_noise) ** 2,
                device=device,
            )
        self.mounted = mounted
        self._followers = [s for s in mounted.values() if getattr(s, "mount", None)]

    def initialize(self) -> None:
        self.device = self.sim.device
        if self.oceansim:
            import isaacswim.oceansim as osim
            from isaacswim import Medium

            water = Medium(surface_height=SURFACE_Z)
            sigma_pa = 0.01 * self._sensor_noise * water.density * 9.81
            self.mounted["baro_os"] = osim.Barometer(
                self._base_prim(),
                water,
                name=self.root.replace("/", "_") + "_baro",
                as_depth=True,
                noise_cov=sigma_pa**2,
                device=self.device,
            )
            self._followers = [s for s in self.mounted.values() if getattr(s, "mount", None)]
        fleet = self.fleet
        self.thrusters = fleet.thrusters
        if self.showcase is not None:
            self.showcase.thrusters = self.thrusters
        self.dynamic = [p.name for p in self.layout.props if p.kind == "dynamic"]
        self._static = {n: self.layout.pose(n) for n in self.layout.poses}
        self._current = fleet.current.rows([self.index])
        if self.index == 0:
            self._check_physics_dt()

    @staticmethod
    def _joint_pose(spec: SceneSpec) -> dict:
        q = dict(spec.arm or {})
        q[GRIP_JOINT] = GRIP_OPEN
        q["camera_mount_joint"] = float(spec.camera_tilt)
        return q

    def _check_physics_dt(self) -> None:
        from isaaclab.sim.utils.stage import get_current_stage
        from pxr import PhysxSchema

        prim = get_current_stage().GetPrimAtPath(self.sim.cfg.physics_prim_path)
        hz = PhysxSchema.PhysxSceneAPI(prim).GetTimeStepsPerSecondAttr().Get()
        if hz is None or abs(float(hz) * self.physics_dt - 1.0) > 1e-3:
            raise RuntimeError(
                f"the PhysX scene steps at {hz} Hz, but this env integrates "
                f"at {1.0 / self.physics_dt:.0f} Hz"
            )

    @staticmethod
    def _enable_oceansim():
        import isaacswim.oceansim as osim

        if not osim.enable():
            raise RuntimeError("OceanSim could not be enabled.\n" + osim.OCEANSIM_INSTALL_HINT)

    def _base_prim(self) -> str:
        import omni.usd
        from pxr import Usd

        stage = omni.usd.get_context().get_stage()
        return next(
            str(p.GetPath())
            for p in Usd.PrimRange(stage.GetPrimAtPath(f"{self.root}/rov"))
            if p.GetName() == "base_link"
        )

    @property
    def sonar_grid(self) -> dict | None:
        sonar = getattr(self, "mounted", {}).get("sonar")
        return sonar.grid if sonar is not None and hasattr(sonar, "grid") else None

    @property
    def nav_pos(self) -> np.ndarray:
        return self.fleet.nav.pos[self.index].copy()

    def _mount_sonar(self, device):
        import isaacswim.oceansim as osim

        self._enable_oceansim()
        import omni.usd
        from pxr import Usd, UsdGeom

        stage = omni.usd.get_context().get_stage()
        for root, refl in (("/World/seabed", 1.0), (f"{self.root}/props", None)):
            for prim in Usd.PrimRange(stage.GetPrimAtPath(root)):
                if prim.IsA(UsdGeom.Gprim):
                    r = refl
                    if r is None:
                        name = str(prim.GetPath())[len(f"{self.root}/props") + 1 :].split("/")[0]
                        r = self.layout.prop(name).reflectivity
                    osim.set_sonar_reflectivity(str(prim.GetPath()), r)
        self.scene_task.label_sonar(osim, stage, self.scenery_roots)
        return osim.Sonar(
            self._base_prim(),
            pitch_deg=self.sonar_pitch,
            max_range=6.0,
            range_res=0.02,
            hori_res=1536,
            device=device,
        )

    def _reset_plant(self, spec: SceneSpec) -> World:
        if not self.layout.same_layout(spec):
            raise ValueError(
                f"{self.task.name}: this episode's props differ from the "
                "stage's; a task may only re-pose its props between episodes"
            )
        fleet, i = self.fleet, self.index
        self._static = {n: spec.pose(n) for n in spec.poses}
        for p in spec.props:
            pos, quat = spec.pose(p.name)
            fleet.place_prop(i, p.name, np.asarray(pos) + self.origin, quat)
        if spec.joints:
            sc.set_joint_friction(spec, root=self.root)
        fleet.reset_vehicle(i, np.asarray(spec.spawn_pos) + self.origin, spec.spawn_yaw,
                            self._joint_pose(spec))

        cur = spec.current
        seed = None
        if any(cur.sigma) or type(self.task).current is not Task.current:
            seed = int(self.rng.integers(2**31))
        fleet.current.set(i, mean=cur.mean, sigma=cur.sigma, tau=cur.tau, seed=seed)
        if self.showcase is not None:
            self.showcase.reset(current=self._current)

        fleet.keeper.ki[i] = self.task.keeper_ki
        self.instruments = Instruments(
            self.nav_cfg,
            np.random.default_rng([int(self.seed or 0), 0x4E4156]),
            dvl=self.mounted.get("dvl_os"),
            barometer=self.mounted.get("baro_os"),
            surface_z=SURFACE_Z,
        )
        spawn_q = np.asarray(yaw_quat(spec.spawn_yaw))
        fleet.nav.reset(i, spec.spawn_pos, yaw_rotate(spawn_q, self.instruments.heading_bias),
                        self.instruments)
        fleet.set_servo(i, "arm", {n: spec.arm[n] for n in ARM_JOINTS})
        fleet.set_servo(i, "camera", [float(spec.camera_tilt)])
        fleet.set_servo(i, "gripper", [GRIP_OPEN])
        self._grip = False
        self._tilt = float(spec.camera_tilt)
        self._t = 0.0
        hold, hold_yaw = np.asarray(spec.spawn_pos, dtype=np.float64), spec.spawn_yaw
        if self.nav_mode == "dvl":
            hold, hold_yaw = self.nav_pos, fleet.nav.yaw(i)
        self._settle_target = (hold, hold_yaw)
        if not self._shared:
            fleet.set_target(i, hold, hold_yaw)
            for _ in range(int(0.5 / self.physics_dt)):
                fleet.physics_step()
        self._t = 0.0
        self._carrot = None
        return self._snapshot()

    def _set_current(self, current: CurrentSpec) -> None:
        c = self.fleet.current
        c.set(self.index, mean=current.mean, sigma=current.sigma, tau=c.tau[self.index],
              reset=False)

    def _set_keeper_ki(self, ki: float) -> None:
        self.fleet.keeper.ki[self.index] = float(ki)

    def _begin_control(self, sp, dt: float) -> None:
        fleet, i = self.fleet, self.index
        self._grip = bool(sp.grip)
        fleet.set_servo(i, "arm", sp.arm)
        fleet.set_servo(i, "gripper", [GRIP_CLOSED if self._grip else GRIP_OPEN])
        fleet.scale[i] = 1.0
        if self._carrot is None:
            self._carrot_vel = np.zeros(4)
        else:
            v_max = fleet.keeper.v_max
            raw = np.append(
                np.clip((sp.pos - self._carrot[0]) / dt, -v_max, v_max),
                np.clip(wrap_pi(sp.yaw - self._carrot[1]) / dt, -1.0, 1.0),
            )
            self._carrot_vel += (raw - self._carrot_vel) * dt / (CARROT_TAU + dt)
        self._carrot = (np.array(sp.pos, dtype=np.float64), float(sp.yaw))
        fleet.set_target(i, sp.pos, sp.yaw, sp.wrench, self._carrot_vel[:3],
                         float(self._carrot_vel[3]))

    def _advance(self, sp, dt: float) -> World:
        self._begin_control(sp, dt)
        for k in range(self.substeps):
            self.fleet.physics_step(props_all=k == 0)
        self._t += self.substeps * self.physics_dt
        return self._snapshot()

    @property
    def camera_tilt(self) -> float:
        return self._tilt

    def _nav_pose(self):
        if self.nav_mode == "truth":
            return super()._nav_pose()
        return self.nav_pos, self.fleet.nav.yaw(self.index)

    def _nav_heading_error(self) -> float:
        if self.nav_mode == "truth" or self.instruments is None:
            return 0.0
        return self.instruments.heading_bias

    def report(self):
        out = super().report()
        if self.nav_mode == "dvl":
            out["nav_drift_m"] = float(np.linalg.norm((self.nav_pos - self.world.pos)[:2]))
        return out

    def _snapshot(self) -> World:
        fleet, i = self.fleet, self.index
        view = fleet.fetch()
        root = view["root"][i]
        pos, quat = root[0:3] - self.origin, root[3:7].copy()
        jp = view["joint_pos"][i]
        jidx = fleet.jidx
        arm_q = {n: float(jp[jidx[n]]) for n in ARM_JOINTS}
        tool, R = tool_world(pos, quat, self.arm, arm_q)
        objects = dict(self._static)
        for n in self.dynamic:
            objects[n] = fleet.prop_pose(i, n, view)
        joints = {}
        for j in self.layout.joints:
            _, q = objects[j.body]
            joints[j.name] = math.atan2(
                2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2)
            )
        return World(
            t=self._t,
            pos=pos,
            quat=quat,
            lin_vel_b=root[7:10].copy(),
            ang_vel_b=root[10:13].copy(),
            arm_q=arm_q,
            grip_q=float(jp[jidx[GRIP_JOINT]]),
            grip_closed=self._grip,
            tool_pos=tool,
            tool_R=R,
            objects=objects,
            joints=joints,
            seabed_z=self.task.seabed_z,
            thrust_scale=float(fleet.scale[i]),
        )

    def _extra_obs(self) -> dict:
        out = {}
        if self.showcase is not None:
            self.showcase.advance(self.thrusters.thrust[self.index], self.control_dt)
        if self.rig is not None:
            if self.showcase is not None:
                self.showcase.hide_drawings(
                    specks=not self.specks_in_views, arrows=not self.arrows_in_views
                )
            if "front" in self.rig.views:
                self.rig.views["front"].look = (math.cos(self._tilt), 0.0, math.sin(self._tilt))
            out.update(
                {
                    f"rgb_{k}": v
                    for k, v in self.rig.grab(self.sim.render, dt=self.physics_dt).items()
                }
            )
        if self.showcase is not None:
            self.video_frame = self.showcase.grab(self.sim.render, render_dt=self.physics_dt)
        if self.mounted:
            if "sonar" in self.mounted and self.rig is None and self.showcase is None:
                self.sim.render()
            state = self.fleet.vehicle_state(self.index)
            o = {}
            for name, sensor in self.mounted.items():
                r = sensor.measure(state)
                if isinstance(r, tuple):
                    o[name], o[f"{name}/valid"] = r
                else:
                    o[name] = r
            np32 = lambda t: t.detach().cpu().numpy().astype(np.float32).reshape(-1)  # noqa: E731
            if "sonar" in o:
                out["sonar"] = o["sonar"][0].detach().cpu().numpy().astype(np.float32)
            if "dvl_os" in o:
                out["dvl"] = np32(o["dvl_os"][0])
                out["dvl_valid"] = np32(o["dvl_os/valid"])
                out["depth"] = np32(o["baro_os"])
        return out

    def observe(self):
        obs = super().observe()
        if self.nav_mode == "dvl" and self.instruments is not None:
            ins = self.instruments
            imu = obs["imu"].astype(np.float64)
            imu[:4] = yaw_rotate(imu[:4], ins.heading_bias)
            obs["imu"] = imu.astype(np.float32)
            obs["dvl"] = (obs["dvl"] * ins.dvl_scale).astype(np.float32)
        obs["proprio"] = np.concatenate([obs[k] for k in PROPRIO_KEYS])
        return obs

    def close(self) -> None:
        self.sim.stop()
