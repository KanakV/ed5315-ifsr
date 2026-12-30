# Assignment 1 — Go-to-Goal & Reactive Obstacle Avoidance

Implemented in [`control.py`](control.py).

## What Was Implemented

- **`PIDController` & `FOVMask` helpers**:
  - `PIDController(Kp, Ki, Kd)`: discrete PID controller maintaining `prev_error` and `total_error`. Configured with `v_controller(0.25, 0, 0)`, `w_controller(0.5, 0, 0.1)`, and `obs_controller(0.5, 0, 0.15)`.
  - `FOVMask(c)`: cosine directional weighting `c + (1 - c) * (1 + cos(angle)) / 2` (default `c = 0.2`) to weight obstacles or bearings based on how directly ahead of the robot they lie.
- **`at_goal(robot_state, goal_state)`**: returns `True` when Euclidean distance to the goal is below `robot_params.goal_threshold`.
- **`gtg(robot_state, goal_state)`**: computes `timestep` from `sim_interface.sim_time()`, distance error (clamped `>= 1e-4`), and wrapped heading error (`circ_diff`). Outputs linear velocity `V` from `v_controller` scaled by `(1 + cos(orit_e)) / 2` and angular velocity `W` from `w_controller`.
- **`avoid_obstacles(robot_state, nearby_obstacles)`**: builds a repulsive vector `(net_x, net_y)` by summing unit vectors away from each obstacle, weighted by `1 / dist^2` and `fov_mask.mask(bearing)`. Steers toward `atan2(net_y, net_x)` with `obs_controller` for `W`, and scales `V` by `min_dist / robot_params.obstacle_sense_radius` capped at `pioneer_max_V`.
- **`navigation_state_machine(robot_state, goal_state, nearby_obstacles)`**: runs `gtg()` directly when `nearby_obstacles` is empty; when obstacles are present, blends `avoid_obstacles()` and `gtg()` as `behind_weight * obs + 0.4 * goal`, where `behind_weight = fov_mask.mask(bearing, c=0.0)` uses the nearest obstacle's bearing to attenuate obstacles behind the robot.
- **`differential_drive_ik(V, W)`**: clamps `V` and `W` to `±robot_params.pioneer_max_V` and `±robot_params.pioneer_max_W`, then converts to left/right wheel angular velocities `[Vl, Vr]` using `wheel_radius` and `track_width`.
