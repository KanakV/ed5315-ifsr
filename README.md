# Differential-Drive Robot Simulation and State Estimation

Navigation, perception, odometry, and state-estimation exercises for a
differential-drive Pioneer P3-DX simulated in CoppeliaSim. Developed as part of
ED5315: Introduction to Field and Service Robotics at IIT Madras.

## Project highlights

- Go-to-goal navigation with reactive obstacle avoidance.
- ArUco-based obstacle detection, fusing camera and lidar observations and
  tracking obstacle positions and velocities with Kalman filters.
- Differential-drive wheel odometry and EKF localization that corrects drift
  against a known landmark map.
- A second EKF that tracks a moving robot from noisy, intermittent position
  measurements.

## Requirements and setup

- Python 3.10 or later
- CoppeliaSim EDU 4.10 or later

Install the shared package and its dependencies from the repository root:

```bash
python -m pip install -e .
```

Open `scenes/mobile_robot.ttt` in CoppeliaSim, then run an assignment or demo
from the repository root. Each folder's README describes its scenario and
entry point. The `Tutorial_1` README contains details for running the moving
target EKF exercise.

## Repository structure

- `Assignment_1`–`Assignment_4` — navigation, perception, odometry, and
  localization exercises
- `Assignment_2/presentation/` — presentation slides and demonstration videos
- `Tutorial_1` — EKF tracking of a moving robot
- `Demo` — simulator compatibility and sensor smoke test
- `ed5315/` — shared simulator interface, sensors, parameters, and plotting
- `scenes/` — CoppeliaSim scene used by the exercises

## Course context and attribution

This is coursework for ED5315 at IIT Madras. Existing author notices and the
repository license are retained; see [LICENSE](LICENSE) before redistributing
or reusing project materials. The original course repository is
[ED5315_Mobile_Robot_Sim_Setup](https://github.com/BijoSebastian/ED5315_Mobile_Robot_Sim_Setup).
