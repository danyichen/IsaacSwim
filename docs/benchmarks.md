# Benchmark methods

How the [home page plots](index.md#benchmarks) were measured, on one Linux machine (RTX 4070,
i7-13700F) with IsaacSwim 0.1.2 on Isaac Sim 5.1 / Isaac Lab 2.3, Stonefish 1.5 and HoloOcean 2.3.

Every simulator runs with its defaults, with three exceptions: the vehicle is trimmed neutral and
level, IsaacSwim's acceleration added-mass term (off by default) is on, and Stonefish's physics
mesh, for which it has no default, is chosen by a convergence study. IsaacSwim and Stonefish fly a
bare BlueROV2 Heavy with the same mass, inertia, centre of gravity, trim and thruster layout.
IsaacSwim builds its water model with `auto_shapes=True` from the vehicle's geometry, in its default
fresh water; Stonefish computes drag and added mass on the faces of the vehicle mesh, in its default
water. HoloOcean flies its built-in BlueROV2.

In Stonefish, the full imported stock BlueROV2 has 168k triangles, which is prohibitively slow. It was welded and simplified to
several sizes, each flown through synthetic manoeuvres and compared with the
full-resolution mesh; we selected the lowest mesh face count that stayed within 5% error of the full resolution model, which came out to be 20k triangles, and that is the model we used for all the experiments.

Each timed job ran alone after a discarded warm-up, with engines interleaved. Physics results are
the median of three runs up to 64 vehicles and one run above.

| Plot | Workload | Score |
|---|---|---|
| **Physics** | 120 Hz. IsaacSwim and Stonefish hold station with IMU, DVL, pressure and odometry. HoloOcean runs constant thrust with one dynamics sensor. | Step time, without controller time. IsaacSwim shows the faster of CPU and GPU at each fleet size. |
| **Startup** | Each engine's native harness, with warm caches. | Time to the first step. Harness timers start at different points. |
| **Cameras** | One RGB camera per vehicle. | Highest real-time factor at which nearly all frames arrive. Hollow markers delivered too few frames. Crosses crashed or ran out of GPU resources. |
| **Accuracy** | Open-loop replay of recorded commands from [Marinarium](https://arxiv.org/abs/2602.23053) BlueROV2 Heavy runs, starting from each valid state in the last fifth of a run. | Error in position, attitude and velocity two seconds ahead. |


## Notes

- **Horizon.** The plot shows errors two seconds ahead. At 0.2 s Stonefish predicts position and
  linear velocity more accurately than IsaacSwim in all three runs, and in every quantity in the
  6-DOF run.
- **Thrust.** IsaacSwim and Stonefish both apply the T200 table thrust directly
  (IsaacSwim's default thrusters). With IsaacSwim's T200 propeller and motor model instead (50 ms
  controller lag; it saturates at least one command in 0%, 12% and 7% of samples), IsaacSwim's
  errors fall slightly in every run. HoloOcean's default 28.75 N thruster limit clips commands in up to 39%.
- **Stonefish's fluid update.** By default Stonefish updates fluid forces at 50 Hz; with that, a
  few starts diverge, so the replay updates them every step.

