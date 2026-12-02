import numpy as np
from embodied_slam.ekf import EKFLocalizer
def test_prediction_moves_forward():
    ekf=EKFLocalizer([0,0,0])
    ekf.predict(np.array([1.,0.,0.]))
    assert ekf.x[0] > 0.9
def test_landmark_update_keeps_covariance_symmetric():
    ekf=EKFLocalizer([0,0,0])
    ekf.update_landmarks([(0,2.1,0.02)],np.array([[2.,0.]]))
    assert np.allclose(ekf.P,ekf.P.T,atol=1e-8)
