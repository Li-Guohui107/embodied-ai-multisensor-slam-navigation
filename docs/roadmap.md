# 后续深化路线

## Level 1 — 当前项目
二维 LiDAR 占据栅格、视觉地标辅助 EKF 定位、A* + DWA 导航。

## Level 2 — 更接近真实 SLAM
- 未知地标在线初始化与数据关联
- EKF-SLAM 联合估计机器人与地标
- 回环检测与位姿图优化
- Scan matching（ICP / correlative scan matching）

## Level 3 — 工程化
- ROS 2 节点化：sensor driver、localization、mapping、planner、controller
- Nav2 行为树与 costmap
- RViz 可视化与 rosbag 回放
- URDF / TF 坐标树与传感器外参标定

## Level 4 — 仿真到现实
- 在 Gazebo / MuJoCo 中替换简化世界
- 传感器噪声标定与 domain randomization
- 真实底盘安全限速、急停和碰撞保护
- 先在封闭场地低速验证，不能直接将教学代码部署到真实机器人
