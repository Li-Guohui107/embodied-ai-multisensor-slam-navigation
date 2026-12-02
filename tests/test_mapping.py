from embodied_slam.mapping import OccupancyGrid
import numpy as np
def test_scan_marks_endpoint():
    g=OccupancyGrid(5,5,0.25)
    g.update_scan([1,1,0],np.array([0.]),np.array([1.]),3.)
    row,col=g.world_to_grid(2,1)
    assert g.grid[row,col] > 0
