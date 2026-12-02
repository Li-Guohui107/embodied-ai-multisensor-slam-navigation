import math
import numpy as np
from .geometry import wrap_angle

class EKFLocalizer:
    """EKF pose estimator: wheel-odometry prediction + known visual landmark updates."""
    def __init__(self, initial_pose):
        self.x = np.asarray(initial_pose, dtype=float).copy()
        self.P = np.diag([0.12**2, 0.12**2, 0.08**2])
        self.Q = np.diag([0.025**2, 0.025**2, 0.018**2])
        self.R = np.diag([0.08**2, 0.025**2])

    def predict(self, odom):
        d, lateral, dtheta = odom
        th = self.x[2]
        c, s = math.cos(th), math.sin(th)
        F = np.array([[1,0,-s*d-c*lateral],
                      [0,1,c*d-s*lateral],
                      [0,0,1]], dtype=float)
        self.x[0] += c*d - s*lateral
        self.x[1] += s*d + c*lateral
        self.x[2] = wrap_angle(self.x[2] + dtheta)
        self.P = F @ self.P @ F.T + self.Q

    def update_landmarks(self, observations, landmark_map):
        I = np.eye(3)
        for idx, measured_r, measured_b in observations:
            lx, ly = landmark_map[idx]
            dx, dy = lx-self.x[0], ly-self.x[1]
            q = max(dx*dx + dy*dy, 1e-8)
            pred_r = math.sqrt(q)
            pred_b = wrap_angle(math.atan2(dy,dx)-self.x[2])
            H = np.array([[-dx/pred_r, -dy/pred_r, 0],
                          [dy/q, -dx/q, -1]], dtype=float)
            innovation = np.array([measured_r-pred_r, wrap_angle(measured_b-pred_b)])
            S = H @ self.P @ H.T + self.R
            K = self.P @ H.T @ np.linalg.inv(S)
            self.x += K @ innovation
            self.x[2] = wrap_angle(self.x[2])
            self.P = (I-K@H) @ self.P @ (I-K@H).T + K@self.R@K.T
