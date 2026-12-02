import math
import numpy as np

class World:
    def __init__(self, width=20.0, height=18.0):
        self.width, self.height = width, height
        self.rectangles = [
            (4.0, 2.0, 5.0, 8.0), (8.0, 10.0, 9.0, 16.0),
            (12.0, 3.0, 13.0, 10.0), (15.0, 12.0, 18.0, 13.0),
            (2.0, 13.0, 5.0, 14.0)
        ]
        self.landmarks = np.array([
            [2.0, 3.0], [3.0, 16.0], [7.0, 8.8], [10.5, 2.0],
            [11.0, 16.5], [14.5, 8.0], [18.0, 5.0], [18.5, 16.0]
        ], dtype=float)
        self.dynamic_obstacles = [
            {"center": np.array([10.0, 7.0]), "velocity": np.array([0.0, 0.045]), "radius": 0.48},
            {"center": np.array([6.5, 11.0]), "velocity": np.array([0.035, 0.0]), "radius": 0.38}
        ]

    def inside_static(self, x, y):
        if x < 0 or y < 0 or x > self.width or y > self.height:
            return True
        return any(x1 <= x <= x2 and y1 <= y <= y2 for x1,y1,x2,y2 in self.rectangles)

    def occupied(self, x, y, include_dynamic=True):
        if self.inside_static(x, y):
            return True
        if include_dynamic:
            for ob in self.dynamic_obstacles:
                if np.linalg.norm(np.array([x,y]) - ob["center"]) <= ob["radius"]:
                    return True
        return False

    def surface_distance(self, x, y):
        """Distance from a point to the nearest wall face or map edge.

        Negative when the point is inside a wall or outside the map.
        """
        best = min(x, y, self.width - x, self.height - y)
        for x1, y1, x2, y2 in self.rectangles:
            if x1 <= x <= x2 and y1 <= y <= y2:
                best = min(best, -min(x - x1, x2 - x, y - y1, y2 - y))
            else:
                dx = max(x1 - x, 0.0, x - x2)
                dy = max(y1 - y, 0.0, y - y2)
                best = min(best, math.hypot(dx, dy))
        return best

    def body_blocked(self, x, y, radius, include_dynamic=True):
        """True when a disk of ``radius`` overlaps a wall, the map edge, or a moving obstacle."""
        if self.surface_distance(x, y) < radius:
            return True
        if include_dynamic:
            for ob in self.dynamic_obstacles:
                reach = ob["radius"] + radius
                if np.linalg.norm(np.array([x, y]) - ob["center"]) < reach:
                    return True
        return False

    def update(self, dt):
        for ob in self.dynamic_obstacles:
            ob["center"] += ob["velocity"] * dt
            x, y = ob["center"]
            if x < 5 or x > 11: ob["velocity"][0] *= -1
            if y < 5 or y > 9: ob["velocity"][1] *= -1
