# Assignment 4 — EKF Localization

Implemented in [`localization.py`](localization.py).

## What Was Implemented

- **`estimate_pose(robot_state, Vl, Vr, tracked_obstacles, ground_truth_map)`**:
  - Maintains module-level 3×3 pose covariance `cov_pose` (initialized to `diag(1e-4, 1e-4, 1e-4)`) and `previous_time`, with measurement covariance `cov_sensor = diag(ekf_range_noise_std^2, ekf_bearing_noise_std^2)`.
  - **Current-step measurement filtering**: selects `tracked_obstacles` whose `detected_time` matches the pre-update `previous_time` (within `1e-5`, since `perception.py` stamps before `sim_interface.step()`) and whose `id` exists in `ground_truth_map`.
  - **Measurement update (`innovation`)**:
    - Recovers raw `(z_range, z_bearing)` from `(obs.world_x, obs.world_y)` relative to `robot_state`.
    - Computes expected `(h_range, h_bearing)` from the current estimate `robot_state_est` to `ground_truth_map[obs.id]`, wraps the bearing innovation `nu[1]`, and builds the 2×3 range-bearing Jacobian `H`.
    - Applies the Kalman update to `robot_state_est` (wrapping `theta`) and updates `cov_pose` using the Joseph form.
  - **Motion prediction (`jacobians` + `odometry.estimate_pose`)**:
    - Computes motion-model Jacobians `F_p` (w.r.t. `[x, y, theta]`) and `F_d` (w.r.t. wheel displacements `[D_R, D_L]`), with input noise `sigma_D = wheel_radius * wheel_velocity_noise_std * dt`.
    - Propagates `cov_pose = F_p @ cov_pose @ F_p.T + F_d @ cov_input @ F_d.T`, and calls `odometry.estimate_pose` on the corrected state to advance the pose mean.
