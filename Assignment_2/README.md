# Assignment 2 — ArUco & Lidar Obstacle Detection and Tracking

Implemented in [`perception.py`](perception.py) and [`control.py`](control.py).

## What Was Implemented

### `perception.py`
- **ArUco pose estimation (`read_aruco`, `aruco_offset`)**:
  - Converts the RGB camera image to grayscale and detects `DICT_4X4_50` markers with `CORNER_REFINE_SUBPIX`.
  - Estimates 3D marker translation via `cv2.solvePnP` using a pinhole camera matrix derived from `vision_fov`, `vision_resolution`, `vision_upscale`, and `aruco_tag_size`.
  - Deduplicates repeated detections of the same `tag_id` by keeping the widest marker in pixels, and converts `(right, forward)` offsets to `(bearing, cam_range)`.
- **Camera–Lidar fusion (`objects_lidar`, `footprint_centre`)**:
  - Matches each camera detection to the nearest lidar ray within `max(5 deg, 2*pi/n)` angular tolerance and a range gate (`1.5 + 0.4 * cam_range`).
  - When matched, `footprint_centre` walks adjacent lidar rays within `surface_range + OBSTACLE_RADIUS` to compute the circular mean bearing of the obstacle footprint (`LIDAR_POS_STD = 0.05`). Otherwise, falls back to the camera range with range-proportional uncertainty (`CAM_POS_STD_PER_M * cam_range`).
  - Adds `OBSTACLE_RADIUS` to the surface range and projects `(bearing, centre_range)` into world coordinates `(zx, zy)` using `robot_state`.
- **Kalman tracking (`KalmanTrack`, `detect_obstacles`)**:
  - Attaches a 4-state constant-velocity Kalman filter `[x, y, vx, vy]` (`ACCEL_STD = 0.5`, Joseph-form covariance update) to each `TrackedObstacle`.
  - Initializes a new `TrackedObstacle` + `KalmanTrack` on first sight, or predicts and updates on subsequent detections, computing `velocity_x`/`velocity_y` from position delta over `dt`.
- **Lidar-only cluster association (`lidar_clusters`)**:
  - Segments lidar returns (within `6.0 m`, jump threshold `0.4 m`, handling `0/2pi` wraparound) into clusters whose angular extent matches a sphere of `OBSTACLE_RADIUS`.
  - For tracked obstacles not updated by ArUco on the current step, predicts their state and associates the nearest cluster passing both a Euclidean gate (`0.8 m`) and a 2-DOF chi-squared Mahalanobis gate (`9.21`) to keep tracking when tags are out of view.

### `control.py`
- Reuses `gtg`, `avoid_obstacles`, and `differential_drive_ik` from Assignment 1, adding `pruned_obstacles(nearby, robot_state)` to filter `TrackedObstacle` entries to those within `2 m` of the robot before passing `(world_x, world_y)` pairs to `avoid_obstacles` and `navigation_state_machine`.
