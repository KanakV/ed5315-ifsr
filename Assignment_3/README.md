# Assignment 3 — Differential-Drive Wheel Odometry

Implemented in [`odometry.py`](odometry.py).

## What Was Implemented

- **`estimate_pose(robot_state, Vl, Vr)`**:
  - Tracks elapsed `dt = curr_time - previous_time` via `sim_interface.sim_time()` using module-level `previous_time`.
  - Converts noisy wheel angular velocities `Vl`, `Vr` to robot linear and angular velocities `(V, W)` via `differential_drive(Vl, Vr)`:
    - `V = 0.5 * (Vl + Vr) * wheel_radius`
    - `W = (Vr - Vl) * wheel_radius / track_width`
  - Projects `V` into the global frame via `to_global(V, theta)` (`Vx = V * cos(theta)`, `Vy = V * sin(theta)`).
  - Integrates `x += Vx * dt`, `y += Vy * dt`, and `theta = wrap(theta + W * dt)` using `atan2(sin, cos)` angle wrapping.
