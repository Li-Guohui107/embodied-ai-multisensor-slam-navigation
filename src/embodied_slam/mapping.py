import numpy as np

class OccupancyGrid:
    """Log-odds occupancy grid updated with simple LiDAR ray tracing."""
    def __init__(self, width, height, resolution=0.25):
        self.resolution = resolution
        self.width, self.height = width, height
        self.grid = np.zeros((int(height/resolution), int(width/resolution)), dtype=float)

    def world_to_grid(self, x, y):
        return int(y/self.resolution), int(x/self.resolution)

    def update_scan(self, pose, angles, ranges, max_range):
        for a, r in zip(angles, ranges):
            end_r = min(float(r), max_range)
            steps = max(2, int(end_r/(self.resolution*0.5)))
            xs = np.linspace(pose[0], pose[0]+end_r*np.cos(pose[2]+a), steps)
            ys = np.linspace(pose[1], pose[1]+end_r*np.sin(pose[2]+a), steps)
            for x,y in zip(xs[:-1], ys[:-1]):
                row,col = self.world_to_grid(x,y)
                if 0 <= row < self.grid.shape[0] and 0 <= col < self.grid.shape[1]:
                    self.grid[row,col] = max(-4.0, self.grid[row,col]-0.35)
            if r < max_range*0.995:
                row,col = self.world_to_grid(pose[0]+r*np.cos(pose[2]+a),
                                              pose[1]+r*np.sin(pose[2]+a))
                if 0 <= row < self.grid.shape[0] and 0 <= col < self.grid.shape[1]:
                    self.grid[row,col] = min(4.0, self.grid[row,col]+0.85)

    def binary(self, threshold=0.7):
        return self.grid > threshold
