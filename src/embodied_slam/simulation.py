import numpy as np
from .world import World
from .sensors import SensorSuite
from .ekf import EKFLocalizer
from .mapping import OccupancyGrid
from .robot import DifferentialDrive
from .planning import dwa_control, path_target, plan_path, should_replan
from .geometry import distance

def run_simulation(seed=7, max_steps=500, use_ekf=True, make_map=True):
    rng=np.random.default_rng(seed)
    world=World()
    dt=0.15
    robot=DifferentialDrive([1.2,1.2,0.0])
    estimator=EKFLocalizer([1.2,1.2,0.0])
    sensors=SensorSuite(world,rng, lidar_range=6.5, beams=48)
    grid=OccupancyGrid(world.width,world.height,0.25)
    goal=np.array([17.2,15.8])
    true_hist=[robot.pose.copy()]; est_hist=[estimator.x.copy()]
    path=np.empty((0,2)); v_prev=w_prev=0.0
    reached=False
    for step in range(max_steps):
        world.update(dt)
        prev=robot.pose.copy()
        # Sensors observe the current state before control.
        angles,ranges=sensors.lidar(robot.pose)
        if make_map: grid.update_scan(estimator.x,angles,ranges,sensors.lidar_range)
        odom=sensors.odometry(robot.pose,prev)
        estimator.predict(odom)
        observations=sensors.visual_landmarks(robot.pose)
        if use_ekf: estimator.update_landmarks(observations,world.landmarks)
        else: estimator.x=estimator.x.copy()
        # Follow the path from the real chassis pose. The estimate still builds the
        # map, but a velocity that is safe at the estimated pose can drive the body into a wall.
        bounds=(world.width, world.height)
        if should_replan(step, path, robot.pose[:2]):
            path=plan_path(grid.binary(0.7), robot.pose[:2], goal, grid.resolution,
                           world.rectangles, robot.radius, world.width, world.height)
        target=path_target(path, robot.pose[:2], rectangles=world.rectangles,
                           robot_radius=robot.radius, bounds=bounds)
        if target is None: target=goal
        obs=[]
        for ob in world.dynamic_obstacles:
            obs.append((ob["center"][0],ob["center"][1],ob["radius"]))
        v,w,_=dwa_control(robot.pose,target,obs,v_prev,w_prev,dt,robot.radius,
                          world.rectangles, bounds=bounds)
        robot.step(v,w,dt,world)
        v_prev,w_prev=v,w
        true_hist.append(robot.pose.copy()); est_hist.append(estimator.x.copy())
        if distance(robot.pose,goal)<0.55:
            reached=True; break
    true_hist=np.asarray(true_hist); est_hist=np.asarray(est_hist)
    err=np.linalg.norm(true_hist[:,:2]-est_hist[:,:2],axis=1)
    path_len=float(np.sum(np.linalg.norm(np.diff(true_hist[:,:2],axis=0),axis=1)))
    metrics={
        "seed":seed,"steps":len(true_hist)-1,"goal_reached":bool(reached),
        "final_goal_distance":float(distance(robot.pose,goal)),
        "position_rmse_m":float(np.sqrt(np.mean(err**2))),
        "trajectory_length_m":path_len,
        "mapping_occupied_cells":int(np.sum(grid.binary())),
        "mapping_total_cells":int(grid.grid.size),
        "mapping_coverage_fraction":float(np.mean(grid.grid!=0)),
        "landmark_count":int(len(world.landmarks))
    }
    return {"world":world,"robot_pose":robot.pose.copy(),"goal":goal,
            "true":true_hist,"estimated":est_hist,"grid":grid,
            "metrics":metrics}
