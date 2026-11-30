# Changelog

## Unreleased

- Parallel task environments step as one batch: one articulation, water model, thruster
  allocation, station keeper and navigation filter for every vehicle, and one rigid-body
  view per prop when the environments share a task. Eight environments run 3.4 times
  faster than before, and a single environment gives the same results as before.
- Task environments default to the CPU physics device for parallel runs as well;
  GPU PhysX's per-step latency makes it slower up to at least 64 environments.
- A vehicle built by another IsaacSwim version is rebuilt automatically, with its
  original build options, the first time it is used. The builder is also
  `python -m isaacswim.assets.bluerov.build`.
- `tests/full_check.py` installs a checkout into a fresh environment and runs it
  end to end: vehicle build, tutorials, every task with cameras, video and recording,
  parallel environments, policy evaluation, reinforcement learning and an upgrade.

## 0.1.2

- `auto_shapes=True` now builds a vehicle the way the BlueROV2 example builder does:
  it reads visual geometry, splits a multi-part mesh into its closed parts (one drag
  ellipsoid per part at least 3 cm across, Kutta lift off, inner parts left out) and
  keeps the whole mesh as a buoyancy-only shape. The previous behaviour, one
  ellipsoid per collision prim as MuJoCo reads geoms, is `auto_shapes="mujoco"`.
- `shapes_from_usd_stage` gains `split_parts` and `min_part_size`, and prefers visual
  geometry by default (`prefer_collision=False`).

## 0.1.1

- Fixed parallel environments failing to close on Isaac Lab 3.
- Fixed the RSL-RL demo on Isaac Lab 3, which uses RSL-RL 5.
- Releases are published to PyPI from GitHub Actions.

## 0.1.0

Initial research beta for Isaac Sim 5.1 and Isaac Lab 2.3 on Linux and Windows,
with a research preview for Isaac Sim 6.2 and Isaac Lab 3.0.

- Hydrodynamics with drag, lift, added mass and mesh buoyancy, in torch and
  NVIDIA Warp, checked against MuJoCo.
- Fluid shapes read from a robot's geometry per geom, as MuJoCo does, or from
  mass properties, URDF or MuJoCo models.
- Uniform, gusting, jet, pipe, boundary-layer and gridded currents.
- Thruster allocation, propeller and motor models, joint servos and navigation sensors.
- BlueROV2 Heavy asset builder with a Reach Alpha 5 arm and Robotiq 2F-85
  gripper. Every asset is downloaded from a pinned source with its licence; the
  Alpha 5 is for simulation only.
- The separate `isaacswim-bench` package: a framework for custom tasks and scenes,
  with scripted experts, parallel simulation, HDF5 demonstrations and video, plus
  six example tasks.
- Demos: a reef service mission and RSL-RL training.
- OceanSim camera, sonar, DVL, barometer and wave adapters, with the sonar
  displayed as an imaging-sonar fan; ROS 2 integration.
