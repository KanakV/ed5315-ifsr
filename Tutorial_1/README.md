# Tutorial 1 — Moving-Target EKF Tracking

Implemented in [`EKF_class.py`](EKF_class.py).

## What Was Implemented

- **`EKF.__init__(state, covariance)`**: stores the 5-element state `[x, y, vx, vy, omega]` and 5×5 covariance, sets `Q = diag(0.15^2, 0.15^2, 0.30^2)` for noise inputs `[a_x, a_y, alpha]`, `R = diag(0.15^2, 0.15^2)`, and the 2×5 measurement matrix `H` observing `[x, y]`.
- **`state_prediction(dt)`**: propagates the state forward with zero noise inputs:
  - `x' = x + vx * dt`, `y' = y + vy * dt`
  - `vx' = vx - omega * vy * dt`, `vy' = vy + omega * vx * dt`
  - `omega' = omega`
- **`compute_Fp(dt)`**: returns the 5×5 Jacobian of the motion model with respect to `[x, y, vx, vy, omega]` evaluated at `self.state`.
- **`compute_Fdelta(dt)`**: returns the 5×3 Jacobian of the motion model with respect to `[a_x, a_y, alpha]` evaluated at `self.state`.
- **`covariance_prediction(dt)`**: updates `self.covariance = Fp @ P @ Fp.T + Fd @ Q @ Fd.T`.
- **`correction(measurement)`**: computes innovation `nu = z - H @ state`, innovation covariance `S = H @ P @ H.T + R`, and Kalman gain `K = P @ H.T @ inv(S)`, then updates `self.state` and `self.covariance` using the Joseph form `(I - K @ H) @ P @ (I - K @ H).T + K @ R @ K.T`.
