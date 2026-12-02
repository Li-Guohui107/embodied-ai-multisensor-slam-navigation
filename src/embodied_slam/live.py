"""Step-by-step session for the local navigation console.

Autonomous steps follow the same order as ``run_simulation``: sense, map,
predict, landmark update, replan, DWA, then drive.
"""

import base64

import numpy as np

from .ekf import EKFLocalizer
from .geometry import distance
from .mapping import OccupancyGrid
from .planning import dwa_control, path_target, plan_path, should_replan
from .robot import DifferentialDrive
from .sensors import SensorSuite
from .world import World

START = (1.2, 1.2, 0.0)
DEFAULT_GOAL = (17.2, 15.8)


class LiveSimulation:
    def __init__(self, seed=7, use_ekf=True, goal=None, mode="auto"):
        self.reset(seed=seed, use_ekf=use_ekf, goal=goal, mode=mode)

    def reset(self, seed=7, use_ekf=True, goal=None, mode="auto"):
        self.seed = int(seed)
        self.use_ekf = bool(use_ekf)
        self.mode = mode if mode in ("auto", "manual") else "auto"
        self.rng = np.random.default_rng(self.seed)
        self.world = World()
        self.dt = 0.15
        self.robot = DifferentialDrive(list(START))
        self.estimator = EKFLocalizer(list(START))
        self.sensors = SensorSuite(self.world, self.rng, lidar_range=6.5, beams=48)
        self.grid = OccupancyGrid(self.world.width, self.world.height, 0.25)
        self.goal = np.asarray(DEFAULT_GOAL if goal is None else goal, dtype=float)
        self.path = np.empty((0, 2))
        self.v_prev = 0.0
        self.w_prev = 0.0
        self.v = 0.0
        self.w = 0.0
        self.step_idx = 0
        self.reached = False
        self._ranges = None

    def configure(self, use_ekf=None, mode=None):
        if use_ekf is not None:
            self.use_ekf = bool(use_ekf)
        if mode in ("auto", "manual"):
            self.mode = mode
            if mode == "manual":
                self.path = np.empty((0, 2))

    def set_goal(self, x, y):
        x = float(np.clip(x, 0.4, self.world.width - 0.4))
        y = float(np.clip(y, 0.4, self.world.height - 0.4))
        self.goal = np.array([x, y], dtype=float)
        self.path = np.empty((0, 2))
        self.reached = False

    def step(self, manual=None):
        if self.mode == "auto" and self.reached:
            return self.frame()
        world = self.world
        dt = self.dt
        world.update(dt)
        prev = self.robot.pose.copy()
        _angles, ranges = self.sensors.lidar(self.robot.pose)
        self._ranges = ranges
        self.grid.update_scan(self.estimator.x, _angles, ranges, self.sensors.lidar_range)
        odom = self.sensors.odometry(self.robot.pose, prev)
        self.estimator.predict(odom)
        observations = self.sensors.visual_landmarks(self.robot.pose)
        if self.use_ekf:
            self.estimator.update_landmarks(observations, world.landmarks)
        if self.mode == "manual":
            cmd = manual or {}
            v = float(np.clip(cmd.get("v", 0.0), -0.35, 0.75))
            w = float(np.clip(cmd.get("w", 0.0), -1.4, 1.4))
            self.path = np.empty((0, 2))
        else:
            bounds = (world.width, world.height)
            if should_replan(self.step_idx, self.path, self.robot.pose[:2]):
                self.path = plan_path(
                    self.grid.binary(0.7),
                    self.robot.pose[:2],
                    self.goal,
                    self.grid.resolution,
                    world.rectangles,
                    self.robot.radius,
                    world.width,
                    world.height,
                )
            target = path_target(
                self.path,
                self.robot.pose[:2],
                rectangles=world.rectangles,
                robot_radius=self.robot.radius,
                bounds=bounds,
            )
            if target is None:
                target = self.goal
            obs = [
                (float(ob["center"][0]), float(ob["center"][1]), float(ob["radius"]))
                for ob in world.dynamic_obstacles
            ]
            v, w, _ = dwa_control(
                self.robot.pose,
                target,
                obs,
                self.v_prev,
                self.w_prev,
                dt,
                self.robot.radius,
                world.rectangles,
                bounds=bounds,
            )
            v, w = float(v), float(w)
        self.robot.step(v, w, dt, world)
        self.v_prev, self.w_prev = v, w
        self.v, self.w = v, w
        self.step_idx += 1
        if distance(self.robot.pose, self.goal) < 0.55:
            self.reached = True
        return self.frame()

    def spec(self):
        return {
            "width": self.world.width,
            "height": self.world.height,
            "resolution": self.grid.resolution,
            "rows": int(self.grid.grid.shape[0]),
            "cols": int(self.grid.grid.shape[1]),
            "walls": [list(map(float, wall)) for wall in self.world.rectangles],
            "landmarks": np.round(self.world.landmarks, 3).tolist(),
            "dt": self.dt,
            "beams": int(self.sensors.beams),
            "lidar_range": float(self.sensors.lidar_range),
            "robot_radius": float(self.robot.radius),
            "goal_radius": 0.55,
            "start": list(START),
        }

    def frame(self):
        true = self.robot.pose
        est = self.estimator.x
        quant = np.clip(np.rint(self.grid.grid / 4.0 * 127.0), -127, 127).astype(np.int8)
        lidar = [] if self._ranges is None else np.round(self._ranges, 2).tolist()
        path = np.round(self.path, 2).tolist() if len(self.path) else []
        return {
            "step": int(self.step_idx),
            "t": round(self.step_idx * self.dt, 2),
            "true": [round(float(true[0]), 3), round(float(true[1]), 3), round(float(true[2]), 4)],
            "est": [round(float(est[0]), 3), round(float(est[1]), 3), round(float(est[2]), 4)],
            "v": round(float(self.v), 3),
            "w": round(float(self.w), 3),
            "error": round(distance(true, est), 3),
            "goal_distance": round(distance(true, self.goal), 3),
            "reached": bool(self.reached),
            "goal": [round(float(self.goal[0]), 3), round(float(self.goal[1]), 3)],
            "mode": self.mode,
            "use_ekf": bool(self.use_ekf),
            "seed": int(self.seed),
            "lidar": lidar,
            "obstacles": [
                [round(float(ob["center"][0]), 3), round(float(ob["center"][1]), 3), float(ob["radius"])]
                for ob in self.world.dynamic_obstacles
            ],
            "path": path,
            "grid": base64.b64encode(quant.tobytes()).decode("ascii"),
            "occupied": int(np.sum(self.grid.binary())),
            "coverage": round(float(np.mean(self.grid.grid != 0)), 4),
        }

    def payload(self):
        body = self.spec()
        body["frame"] = self.frame()
        return body
