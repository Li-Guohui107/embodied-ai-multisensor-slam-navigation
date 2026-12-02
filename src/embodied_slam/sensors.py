import math
import numpy as np
from .geometry import wrap_angle

class SensorSuite:
    def __init__(self, world, rng, lidar_range=7.0, beams=90, landmark_range=8.0, fov_deg=150):
        self.world, self.rng = world, rng
        self.lidar_range, self.beams = lidar_range, beams
        self.landmark_range = landmark_range
        self.fov = math.radians(fov_deg)

    def odometry(self, true_pose, previous_true_pose):
        dx = true_pose[0] - previous_true_pose[0]
        dy = true_pose[1] - previous_true_pose[1]
        dtheta = wrap_angle(true_pose[2] - previous_true_pose[2])
        forward = math.cos(previous_true_pose[2])*dx + math.sin(previous_true_pose[2])*dy
        lateral = -math.sin(previous_true_pose[2])*dx + math.cos(previous_true_pose[2])*dy
        return np.array([forward + self.rng.normal(0,0.018),
                         lateral + self.rng.normal(0,0.012),
                         dtheta + self.rng.normal(0,0.012)])

    def lidar(self, pose):
        angles = np.linspace(-math.pi, math.pi, self.beams, endpoint=False)
        ranges = np.full(self.beams, self.lidar_range, dtype=float)
        for i, a in enumerate(angles):
            ang = pose[2] + a
            for r in np.arange(0.16, self.lidar_range, 0.16):
                x, y = pose[0] + r*math.cos(ang), pose[1] + r*math.sin(ang)
                if self.world.occupied(x, y, include_dynamic=True):
                    ranges[i] = r
                    break
        return angles, ranges

    def visual_landmarks(self, pose):
        obs = []
        for idx, lm in enumerate(self.world.landmarks):
            dx, dy = lm - pose[:2]
            rng = math.hypot(dx,dy)
            bearing = wrap_angle(math.atan2(dy,dx) - pose[2])
            if rng <= self.landmark_range and abs(bearing) <= self.fov/2:
                obs.append((idx, rng + self.rng.normal(0,0.06),
                            wrap_angle(bearing + self.rng.normal(0,0.018))))
        return obs
