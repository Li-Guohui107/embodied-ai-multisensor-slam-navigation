import numpy as np
from embodied_slam.geometry import wrap_angle, rot2
def test_wrap_angle_range():
    assert -np.pi <= wrap_angle(9.0) <= np.pi
def test_rotation_matrix():
    r=rot2(np.pi/2)
    assert np.allclose(r @ np.array([1.,0.]),[0.,1.],atol=1e-7)
