"""Install IsaacSwim from this checkout into a fresh environment and use it as a user would.

    "${ISAACLAB_PATH}/isaaclab.sh" -p tests/full_check.py --workspace /tmp/isaacswim-check
    & "$env:ISAACLAB_PATH/isaaclab.bat" -p tests/full_check.py --workspace C:/isaacswim-check
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TASKS = ("station_keep", "pipeline_inspect", "target_approach", "dock", "sample_collect",
         "valve_turn")
REPLAYED = "sample_collect"
WINDOWS = os.name == "nt"


def isaac_sim_major() -> int:
    from importlib.metadata import version

    return int(version("isaacsim").split(".")[0])


HEADLESS = [] if isaac_sim_major() >= 6 else ["--headless"]


class Failed(Exception):
    pass


class Check:
    def __init__(self, ws: Path, isaaclab: Path, keep_going: bool):
        self.ws, self.isaaclab, self.keep_going = ws, isaaclab, keep_going
        self.src = ws / "IsaacSwim"
        self.venv = ws / "venv"
        self.bin = self.venv / ("Scripts" if WINDOWS else "bin")
        self.cache = ws / "cache"
        self.vcache = self.cache / "isaacsim6" if isaac_sim_major() >= 6 else self.cache
        self.logs = ws / "logs"
        self.results: list[dict] = []
        self.env = {k: v for k, v in os.environ.items()
                    if k not in ("CONDA_PREFIX", "CONDA_DEFAULT_ENV", "PYTHONPATH",
                                 "PYTHONHOME", "ISAACSWIM_CACHE", "VIRTUAL_ENV")}
        self.env.update(VIRTUAL_ENV=str(self.venv), ISAACSWIM_CACHE=str(self.cache),
                        ISAACLAB_PATH=str(isaaclab.parent), OMNI_KIT_ACCEPT_EULA="YES",
                        PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8",
                        PATH=f"{self.bin}{os.pathsep}{os.environ['PATH']}")
        self.env.pop("OCEANSIM_ROOT", None)

    def run(self, name: str, cmd: list[str], timeout: float, cwd: Path | None = None) -> str:
        self.logs.mkdir(parents=True, exist_ok=True)
        log = self.logs / f"{len(self.results):02d}_{name}.log"
        t0 = time.monotonic()
        with log.open("w", encoding="utf-8") as f:
            f.write("$ " + " ".join(cmd) + "\n")
            f.flush()
            try:
                rc = subprocess.run(cmd, cwd=cwd or self.src, env=self.env, stdout=f,
                                    stderr=subprocess.STDOUT, timeout=timeout).returncode
            except subprocess.TimeoutExpired:
                rc = "timeout"
        out = log.read_text(encoding="utf-8", errors="replace")
        if rc != 0:
            tail = "\n".join(out.splitlines()[-25:])
            raise Failed(f"`{' '.join(cmd)}` exited with {rc} after "
                         f"{time.monotonic() - t0:.0f} s; see {log}\n{tail}")
        return out

    def lab(self, name: str, *args, timeout: float = 1800, launcher: bool = False) -> str:
        if WINDOWS and not launcher:
            return self.python(name, *args, timeout=timeout)
        return self.run(name, [str(self.isaaclab), "-p", *map(str, args)], timeout)

    def python(self, name: str, *args, timeout: float = 600) -> str:
        return self.run(name, [str(self.bin / "python"), *map(str, args)], timeout)

    def stage(self, name: str, fn) -> None:
        print(f"[full_check] {name} ...", flush=True)
        t0 = time.monotonic()
        try:
            detail = fn() or ""
            ok, why = True, ""
        except Exception as exc:
            ok, why, detail = False, f"{type(exc).__name__}: {exc}", ""
        seconds = round(time.monotonic() - t0, 1)
        self.results.append({"stage": name, "ok": ok, "seconds": seconds, "detail": detail,
                             "error": why})
        print(f"[full_check] {name}: {'ok' if ok else 'FAILED'} ({seconds:.0f} s) {detail}",
              flush=True)
        if not ok:
            print(why, flush=True)
            if not self.keep_going:
                raise SystemExit(self.finish())

    def finish(self) -> int:
        failed = [r["stage"] for r in self.results if not r["ok"]]
        report = {"ok": not failed, "failed": failed, "stages": self.results}
        report["platform"] = {"os": sys.platform, "isaac_sim": isaac_sim_major()}
        (self.ws / "full_check.json").write_text(json.dumps(report, indent=2))
        print("\n| stage | result | seconds | detail |\n|---|---|---|---|")
        for r in self.results:
            print(f"| {r['stage']} | {'ok' if r['ok'] else 'FAILED'} | {r['seconds']:.0f} | "
                  f"{r['detail'] or r['error'].splitlines()[0]} |")
        print(f"\n[full_check] {'PASSED' if not failed else 'FAILED: ' + ', '.join(failed)}; "
              f"report in {self.ws / 'full_check.json'}", flush=True)
        return 1 if failed else 0


def summary(out: Path) -> dict:
    return json.loads((out / "summary.json").read_text())


def episodes(out: Path) -> list[dict]:
    return [json.loads(line) for line in (out / "episodes.jsonl").read_text().splitlines()]


def check_video(path: str, seconds: str, fps: str) -> str:
    import imageio.v2 as imageio
    import numpy as np

    assert Path(path).is_file(), f"{path} was not written"
    n, first, last, spread = 0, None, None, []
    with imageio.get_reader(path) as reader:
        for frame in reader:
            if first is None:
                first = frame.astype(float)
            if n % 10 == 0:
                spread.append(float(frame.std()))
            last = frame
            n += 1
    want = float(seconds) * float(fps)
    assert abs(n - want) <= 2, f"{Path(path).name}: {n} frames for {seconds} s at {fps} fps"
    assert min(spread) > 8.0, f"{Path(path).name} has a blank frame (pixel std {min(spread):.1f})"
    change = float(np.abs(last.astype(float) - first).mean())
    assert change > 2.0, f"{Path(path).name} barely changes from first to last frame"
    return f"{n} frames {first.shape[1]}x{first.shape[0]}"


def check_record(path: str, views: str) -> str:
    import h5py
    import numpy as np

    with h5py.File(path) as f:
        demos = list(f["data"])
        assert demos, f"{path} holds no demonstrations"
        for name in demos:
            g = f["data"][name]
            n = int(g.attrs["num_samples"])
            assert g["actions"].shape[0] == n and n > 0, f"{name}: {n} samples"
            assert np.isfinite(g["actions"][:]).all(), f"{name}: nonfinite actions"
            assert np.isfinite(g["obs/proprio"][:]).all(), f"{name}: nonfinite proprio"
            for v in filter(None, views.split(",")):
                img = g[f"obs/rgb_{v}"]
                assert img.shape[0] == n and img.ndim == 4, f"{name}: rgb_{v} {img.shape}"
                assert img[n // 2].std() > 4.0, f"{name}: rgb_{v} looks blank"
            if "sonar" in g["obs"]:
                sonar = g["obs/sonar"][:]
                assert sonar.shape[0] == n, f"{name}: sonar {sonar.shape}"
                assert np.isfinite(sonar).all() and sonar.any(), f"{name}: sonar is empty"
            assert json.loads(g.attrs["ep_meta"])["lang"], f"{name}: no instruction"
    return f"{len(demos)} demos"


INSPECT = {"--check-video": check_video, "--check-record": check_record}


def inspect(c: Check, name: str, kind: str, *args) -> str:
    script = c.src / "tests" / "full_check.py"
    out = c.python(name, script, f"--check-{kind}", *args)
    return out.strip().splitlines()[-1]


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] in INSPECT:
        try:
            print(INSPECT[sys.argv[1]](*sys.argv[2:]))
        except AssertionError as exc:
            print(exc)
            return 1
        return 0
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workspace", type=Path, required=True,
                    help="an empty or missing directory; everything is created inside it")
    ap.add_argument("--isaaclab", type=Path,
                    default=Path(os.environ.get("ISAACLAB_PATH", ""))
                    / ("isaaclab.bat" if WINDOWS else "isaaclab.sh"))
    ap.add_argument("--clone", metavar="URL",
                    help="install from a fresh git clone of URL instead of this checkout")
    ap.add_argument("--num-envs", type=int, default=8)
    ap.add_argument("--min-rtf", type=float, default=2.0 if WINDOWS else 6.0,
                    help="slowest acceptable simulated seconds per wall second, all "
                         "parallel environments together, startup included")
    ap.add_argument("--keep-going", action="store_true", help="run every stage after a failure")
    args = ap.parse_args()
    ws = args.workspace.resolve()
    if ws.exists() and any(ws.iterdir()):
        ap.error(f"{ws} is not empty")
    if not args.isaaclab.is_file():
        ap.error("set ISAACLAB_PATH or pass --isaaclab path/to/isaaclab.sh or .bat")
    ws.mkdir(parents=True, exist_ok=True)
    c = Check(ws, args.isaaclab.resolve(), args.keep_going)
    runs = c.src / "runs"

    def clone():
        c.run("git_clone", ["git", "clone", "--depth", "1", args.clone, str(c.src)], 600, cwd=ws)
        rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=c.src,
                             capture_output=True, text=True).stdout.strip()
        return f"cloned {args.clone} at {rev}"

    def copy_checkout():
        files = subprocess.run(["git", "ls-files", "-co", "--exclude-standard", "-z"], cwd=REPO,
                               check=True, capture_output=True).stdout.decode().split("\0")
        files = [f for f in files if f]
        for rel in files:
            src = REPO / rel
            if src.is_file():
                dst = c.src / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
        rev = subprocess.run(["git", "describe", "--always", "--dirty"], cwd=REPO,
                             capture_output=True, text=True).stdout.strip()
        return f"{len(files)} files at {rev}"

    def install():
        c.run("venv", [sys.executable, "-m", "venv", "--system-site-packages", str(c.venv)],
              120, cwd=ws)
        before = c.lab("pip_before", "-m", "pip", "freeze", launcher=True)
        c.lab("pip_install", "-m", "pip", "install", "-e", "source/isaacswim[build,video]",
              "-e", "source/isaacswim-bench[all]", timeout=900, launcher=True)
        after = c.lab("pip_after", "-m", "pip", "freeze", launcher=True)
        def pins(freeze):
            lines = (line.split("==") for line in freeze.splitlines()
                     if "==" in line and not line.startswith(("#", "-e")))
            return {name.lower(): version for name, version in lines
                    if not name.lower().startswith("isaacswim")}
        old = pins(before)
        changed = [f"{name} {old[name]} -> {version}" for name, version in pins(after).items()
                   if old.get(name, version) != version]
        assert not changed, f"the install changed Isaac Sim packages: {changed}"
        where = ws / "where.py"
        where.write_text("import isaacswim, isaacswim_bench\n"
                         "print(isaacswim.__version__, isaacswim.__file__, "
                         "isaacswim_bench.__file__)\n")
        out = c.lab("where", where, launcher=True)
        line = out.strip().splitlines()[-1]
        version, *paths = line.split()
        here = os.path.normcase(str(c.src))
        assert all(os.path.normcase(p).startswith(here) for p in paths), f"imported from {paths}"
        return f"isaacswim {version} from the copy"

    def no_isaac():
        c.python("terminal_velocity", "scripts/tutorials/sphere_terminal_velocity.py")
        out = runs / "kinematic"
        c.python("kinematic", "-m", "isaacswim_bench.run", "--task", "dock", "--plant",
                 "kinematic", "--episodes", "20", "--out", out)
        s = summary(out)
        assert s["success_rate"] >= 0.9, f"kinematic dock success {s['success_rate']}"
        return f"kinematic dock {s['successes']}/{s['episodes']}"

    def build():
        c.lab("build_bluerov", "scripts/tools/build_bluerov.py", timeout=2400)
        stamp = json.loads((c.vcache / "bluerov2_build.json").read_text())
        usd = c.vcache / "bluerov2_heavy_robotiq" / "bluerov2_heavy_robotiq.usda"
        assert usd.is_file(), f"{usd} missing after the build"
        c.lab("check_bluerov", "scripts/tools/check_bluerov.py", timeout=900)
        return f"built by {stamp['isaacswim']}, in-air checks pass"

    def first_swimmer():
        out = c.lab("first_swimmer", "scripts/tutorials/first_swimmer.py", timeout=900)
        sim = float(re.search(r"simulated terminal speed: ([\d.]+)", out).group(1))
        want = float(re.search(r"analytic terminal speed:\s+([\d.]+)", out).group(1))
        return f"terminal speed {sim:.4f} vs {want:.4f} m/s"

    def custom_scene():
        out = runs / "buoy"
        c.lab("custom_task", "-m", "isaacswim_bench.run", "--task",
              "scripts.tutorials.custom_task:BuoyHover", "--episodes", "2", "--views", "none",
              "--out", out)
        s = summary(out)
        assert s["successes"] == 2, f"custom task: {s['successes']}/2"
        return "BuoyHover 2/2 in Isaac Sim"

    details = {}

    def one_task(task):
        def go():
            out = runs / f"video_{task}"
            record = runs / f"{task}.hdf5"
            views = "front,arm,down" if task == REPLAYED else "front,arm"
            extra = ["--sonar"] if task == REPLAYED else []
            c.lab(f"task_{task}", "-m", "isaacswim_bench.run", "--task", task, "--episodes", "1",
                  "--views", views, *extra, "--video", "--video-height", "360",
                  "--record", record, "--keep-failed", "--out", out, timeout=2400)
            ep = episodes(out)[0]
            assert ep["success"], f"{task}: expert failed ({ep['failure']})"
            video = inspect(c, f"video_{task}", "video", out / f"{task}_{ep['seed']}.mp4",
                            ep["sim_seconds"], 20)
            inspect(c, f"record_{task}", "record", record, views)
            details[task] = record
            return f"success in {ep['sim_seconds']:.1f} s sim, {ep['wall_seconds']:.0f} s wall, " \
                   f"video {video}, {views}{' and sonar' if extra else ''} recorded"
        return go

    def replay():
        record = details[REPLAYED]
        out = c.python("inspect_demos", "scripts/tutorials/inspect_demos.py", record)
        assert "demo_0" in out, "inspect_demos listed no demo"
        mp4 = runs / "sensor_video.mp4"
        c.python("sensor_video", "scripts/tutorials/sensor_video.py", "--record", record,
                 "--out", mp4)
        assert mp4.is_file() and mp4.stat().st_size > 10_000, "sensor_video wrote no video"
        return f"replayed {record.name} without Isaac Sim"

    def parallel():
        out = runs / "parallel"
        n = args.num_envs
        t0 = time.monotonic()
        c.lab("parallel", "-m", "isaacswim_bench.run", "--task", "valve_turn", "--num-envs", n,
              "--episodes", 2 * n, "--views", "none", "--record", runs / "parallel.hdf5",
              "--out", out, timeout=2400)
        wall = time.monotonic() - t0
        eps = episodes(out)
        s = summary(out)
        sim = sum(e["sim_seconds"] for e in eps)
        rtf = sim / wall
        assert s["success_rate"] >= 0.8, f"parallel valve success {s['success_rate']}"
        assert rtf >= args.min_rtf, f"{n} environments ran at {rtf:.1f}x real time, " \
                                    f"below {args.min_rtf}x"
        demos = inspect(c, "record_parallel", "record", runs / "parallel.hdf5", "")
        tut = c.lab("parallel_tutorial", "scripts/tutorials/parallel_envs.py", "--num-envs", 4,
                    "--steps", 400, *HEADLESS)
        assert '"completed_episodes"' in tut, "parallel_envs.py did not finish"
        return f"{s['successes']}/{s['episodes']} with {n} envs at {rtf:.1f}x real time " \
               f"including startup, {demos} merged"

    def policy():
        out = runs / "policy"
        c.lab("policy", "-m", "isaacswim_bench.run", "--task", "dock", "--episodes", "2",
              "--seed0", "10000", "--views", "none", "--max-steps", "200", "--policy",
              "scripts.tutorials.example_policy:load", "--out", out)
        assert len(episodes(out)) == 2, "policy evaluation did not write two episodes"
        return "example policy evaluated"

    def rl():
        logs = runs / "rl"
        c.lab("rl_train", "scripts/demos/rl/train.py", "--task",
              "IsaacSwim-BlueROV-StationKeep-v0", "--num_envs", 32, "--max_iterations", 3,
              "--log_root", logs, *HEADLESS, timeout=1800)
        ckpts = sorted(logs.rglob("model_*.pt"), key=lambda p: p.stat().st_mtime)
        assert ckpts, "training wrote no checkpoint"
        c.lab("rl_play", "scripts/demos/rl/play.py", "--task",
              "IsaacSwim-BlueROV-StationKeep-v0", "--checkpoint", ckpts[-1], "--num_envs", 2,
              "--steps", 100, *HEADLESS, timeout=900)
        return f"trained 3 iterations, played {ckpts[-1].name}"

    def upgrade():
        stamp = c.vcache / "bluerov2_build.json"
        info = json.loads(stamp.read_text())
        current = info["isaacswim"]
        stamp.write_text(json.dumps({**info, "isaacswim": "0.0.0"}))
        out = runs / "upgrade"
        log = c.lab("upgrade", "-m", "isaacswim_bench.run", "--task", "station_keep",
                    "--episodes", "1", "--views", "none", "--out", out, timeout=2400)
        assert "rebuilding it for" in log, "an outdated vehicle was not rebuilt"
        assert json.loads(stamp.read_text())["isaacswim"] == current, "stamp not refreshed"
        assert summary(out)["successes"] == 1, "episode after the rebuild failed"
        return "outdated vehicle rebuilt automatically, episode succeeded"

    def oceansim():
        out = c.python("oceansim_install", "-c", "from isaacswim import oceansim; "
                       "print(oceansim.fetch())")
        root = Path(out.strip().splitlines()[-1])
        assert (root / "config" / "extension.toml").is_file(), f"no OceanSim extension in {root}"
        c.env["OCEANSIM_ROOT"] = str(root)
        return f"OceanSim downloaded; later stages load it from {root}"

    def record_demos():
        record = runs / "record_demos.hdf5"
        c.lab("record_demos", "scripts/tutorials/record_demos.py", "--task", "dock",
              "--episodes", 1, "--record", record, timeout=1200)
        return f"recorded {inspect(c, 'record_record_demos', 'record', record, '')}"

    def mujoco():
        c.lab("pip_mujoco", "-m", "pip", "install", "mujoco", timeout=900)
        out = c.python("port_from_mujoco", "scripts/tutorials/port_from_mujoco.py", "verify")
        assert "PASS" in out, "the MuJoCo port changed the fluid forces"
        work = runs / "mujoco_ingestion"
        c.lab("mujoco_ingestion", "scripts/tools/check_mujoco_ingestion.py", "--out", work,
              timeout=1200)
        failures = json.loads((work / "comparison.json").read_text())["failures"]
        assert not failures, f"MJCF import: {failures}"
        return "fluid forces match MuJoCo; imported MJCF swimmer tracks MuJoCo's motion"

    def oceansim_sensors():
        out = runs / "oceansim_sensors"
        c.lab("bluerov_oceansim", "scripts/demos/bluerov_oceansim.py", "--out", out,
              "--seconds", 6, timeout=1200)
        rep = json.loads((out / "oceansim_sensors.json").read_text())
        assert rep["sonar_valid_frac"] >= 0.9, f"sonar valid {rep['sonar_valid_frac']}"
        assert rep["camera_mean"] and rep["camera_mean"] > 5.0, "underwater camera is black"
        return f"camera, sonar, DVL and barometer; sonar valid {rep['sonar_valid_frac']:.2f}"

    def ecosystem():
        out = runs / "ecosystem"
        c.lab("ecosystem", "scripts/demos/ecosystem.py", "--out", out, timeout=1200)
        rep = json.loads((out / "ecosystem.json").read_text())
        assert not rep["validation_failures"], "; ".join(rep["validation_failures"])
        assert rep.get("ros_messages"), "no ROS 2 messages"
        return f"waves, sensors and {len(rep['ros_messages'])} ROS 2 topics; cmd_vel steered"

    def reef_tour():
        out = runs / "reef_tour"
        c.lab("reef_tour", "scripts/demos/reef_tour/tour.py", "--out", out, "--panel", 240,
              "--max-steps", 400, "--antialiasing", "FXAA", timeout=2400)
        rep = json.loads((out / "summary.json").read_text())
        assert rep["video_frames"] > 100, f"tour video has {rep['video_frames']} frames"
        assert (out / "tour.mp4").stat().st_size > 50_000, "tour video is nearly empty"
        return f"reef level downloaded, {rep['video_frames']} frames of the four-view tour"

    if args.clone:
        c.stage("fresh clone", clone)
    else:
        c.stage("copy checkout", copy_checkout)
    c.stage("fresh install", install)
    c.stage("without Isaac Sim", no_isaac)
    c.stage("build vehicle", build)
    c.stage("first simulation", first_swimmer)
    c.stage("OceanSim download", oceansim)
    c.stage("custom task and scene", custom_scene)
    for task in TASKS:
        c.stage(f"{task}: cameras, video, recording", one_task(task))
    c.stage("replay recordings", replay)
    c.stage("record demonstrations", record_demos)
    c.stage("parallel environments", parallel)
    c.stage("policy evaluation", policy)
    c.stage("reinforcement learning", rl)
    c.stage("MuJoCo port and import", mujoco)
    c.stage("OceanSim sensors", oceansim_sensors)
    c.stage("OceanSim and ROS 2", ecosystem)
    c.stage("reef course tour", reef_tour)
    c.stage("upgrade from an older build", upgrade)
    return c.finish()


if __name__ == "__main__":
    sys.exit(main())
