import numpy as np
from embodied_slam.planning import astar, dwa_control, inflate, plan_path
from embodied_slam.robot import DifferentialDrive
from embodied_slam.world import World

def test_astar_returns_path():
    occ=np.zeros((30,30),dtype=bool)
    occ[8:22,14]=True
    p=astar(occ,[1,1],[6,6],0.25,inflation=0)
    assert len(p)>0
    assert np.linalg.norm(p[0]-[1,1])<0.5

def test_inflation_does_not_wrap():
    occ=np.zeros((12,12),dtype=bool)
    occ[0,0]=True
    out=inflate(occ, 2)
    assert out[0,1] and out[1,0]
    assert not out[-1,-1]
    assert not out[0,-1]

def test_plan_path_stays_clear_of_walls():
    world=World()
    shape=(int(world.height/0.25), int(world.width/0.25))
    occ=np.zeros(shape, dtype=bool)
    path=plan_path(occ, [1.2,1.2], [17.2,15.8], 0.25, world.rectangles, 0.28, world.width, world.height)
    assert len(path)>2
    gaps=[world.surface_distance(x,y) for x,y in path]
    assert min(gaps) >= 0.28 - 1e-6
    assert np.linalg.norm(path[-1]-[17.2,15.8]) < 1.0

def test_dwa_does_not_drive_into_a_wall():
    wall=(4.0, 2.0, 5.0, 8.0)
    v,w,traj=dwa_control(
        np.array([3.72, 5.0, 0.0]),
        np.array([8.0, 5.0]),
        [],
        dt=0.15,
        robot_radius=0.28,
        rectangles=[wall],
        bounds=(20.0, 18.0),
    )
    assert v < 0.05
    x = 3.72 + v * 0.15
    assert wall[0] - x >= 0.28 - 1e-6

def test_chassis_stops_before_the_wall():
    world=World()
    robot=DifferentialDrive([3.5, 5.0, 0.0])
    for _ in range(40):
        robot.step(0.75, 0.0, 0.15, world)
    assert world.surface_distance(robot.pose[0], robot.pose[1]) >= robot.radius - 1e-9
