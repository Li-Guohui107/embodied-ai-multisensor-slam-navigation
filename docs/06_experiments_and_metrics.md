# 06. 实验设计与评价指标

运行 `python scripts/run_demo.py` 后，程序输出：
- `goal_reached`：是否到达目标容差范围
- `final_goal_distance`：终点到目标的距离
- `position_rmse_m`：估计轨迹相对真实轨迹的位置 RMSE
- `trajectory_length_m`：实际运动轨迹长度
- `mapping_coverage_fraction`：至少被一次 LiDAR 更新的地图栅格比例

运行 `python scripts/run_ablation.py` 对比 EKF 视觉地标融合与纯里程计估计。建议多随机种子重复实验，报告均值、标准差和成功率；不要只凭单次可视化判断算法优劣。

## 建议实验
1. 改变里程计噪声，观察定位误差。
2. 改变视觉地标观测频率，观察 EKF 修正效果。
3. 改变 LiDAR 最大量程和角分辨率，观察地图覆盖率。
4. 增加动态障碍物速度，观察 DWA 成功率与路径长度。
5. 改变栅格分辨率，比较规划耗时和路径质量。
