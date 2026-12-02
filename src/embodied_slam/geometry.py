import math
import numpy as np

def wrap_angle(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi

def rot2(theta):
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s], [s, c]], dtype=float)

def distance(a, b):
    return float(np.linalg.norm(np.asarray(a[:2]) - np.asarray(b[:2])))
