#This IS what you submit for Tutorial 1 - the only file that's graded. See
#README.md for the motion model, the measurement model and the Submission
#section.
"""
@author: Bijo Sebastian
"""

import numpy as np

class EKF:
    def __init__(self, state, covariance):
        #state: [x, y, vx, vy, omega] - the target's position [m], velocity
        #    [m/s] and turn rate [rad/s], as a numpy array of length 5
        #covariance: 5x5 numpy array
        self.state = np.array(state, dtype=float)
        self.covariance = np.array(covariance, dtype=float)
        self.Q = np.diag([0.15 ** 2, 0.15 ** 2, 0.30 ** 2]) #Variance of the noise inputs [a_x, a_y, alpha]
        self.R = np.diag([0.15 ** 2, 0.15 ** 2]) #Measurement covariance
        self.H = np.array([[1.0, 0.0, 0.0, 0.0, 0.0],
                   [0.0, 1.0, 0.0, 0.0, 0.0]])
                   

    def state_prediction(self, dt):
        #State prediction: move self.state forward by delta_t seconds using
        #the motion model with the noise inputs set to zero
        x, y, vx, vy, w = self.state
        self.state = np.array([
            x + vx * dt,
            y + vy * dt,
            vx - w * vy * dt,
            vy + w * vx * dt,
            w,
        ])

    def compute_Fp(self, dt):
        x, y, vx, vy, w = self.state
        return np.array([
            [1.0, 0.0, dt,       0.0,           0.0],
            [0.0, 1.0, 0.0,           dt,       0.0],
            [0.0, 0.0, 1.0,          -w * dt,  -vy * dt],
            [0.0, 0.0, w * dt,   1.0,           vx * dt],
            [0.0, 0.0, 0.0,           0.0,           1.0],
        ])

    def compute_Fdelta(self, dt):
        x, y, vx, vy, w = self.state
        return np.array([
            [0.5 * dt ** 2, 0.0,                 0.0],
            [0.0,                0.5 * dt ** 2,  0.0],
            [dt,            0.0,                -0.5 * vy * dt ** 2],
            [0.0,                dt,             0.5 * vx * dt ** 2],
            [0.0,                0.0,                 dt],
        ])

    def covariance_prediction(self, dt):
        Fp = self.compute_Fp(dt)
        Fd = self.compute_Fdelta(dt)
        self.covariance = Fp @ self.covariance @ Fp.T + Fd @ self.Q @ Fd.T

    def correction(self, measurement):
        z = np.array(measurement, dtype=float)
        nu = z - self.H @ self.state
        S = self.H @ self.covariance @ self.H.T + self.R
        K = self.covariance @ self.H.T @ np.linalg.inv(S)
        self.state = self.state + K @ nu
        IKH = np.eye(5) - K @ self.H
        self.covariance = IKH @ self.covariance @ IKH.T + K @ self.R @ K.T
