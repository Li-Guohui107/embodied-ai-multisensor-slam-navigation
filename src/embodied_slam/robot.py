import math
import numpy as np
from .geometry import wrap_angle

class DifferentialDrive:
    def __init__(self, pose, radius=0.28):
        self.pose=np.asarray(pose,dtype=float).copy()
        self.radius=radius
    def step(self,v,omega,dt,world):
        new=self.pose.copy()
        new[0]+=v*math.cos(self.pose[2])*dt
        new[1]+=v*math.sin(self.pose[2])*dt
        new[2]=wrap_angle(self.pose[2]+omega*dt)
        # Stop 4 cm before the disk touches a wall, even if a command asks to go closer.
        if not world.body_blocked(float(new[0]), float(new[1]), self.radius + 0.04):
            self.pose=new
        else:
            # Keep the turn, drop the translation. The disk must not enter a wall.
            self.pose[2]=wrap_angle(self.pose[2]+omega*dt)
        return self.pose.copy()
