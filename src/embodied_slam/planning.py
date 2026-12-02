import heapq
import math
from collections import deque

import numpy as np

from .geometry import wrap_angle

# Extra space kept between the robot disk and a wall or the map edge.
SAFETY_MARGIN = 0.16
LOOKAHEAD = 1.0


def inflate(occupancy, radius_cells):
    """Circular dilation that does not wrap around the map border."""
    occ = np.asarray(occupancy, dtype=bool)
    if radius_cells <= 0:
        return occ.copy()
    height, width = occ.shape
    out = occ.copy()
    radius = int(radius_cells)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dy * dy + dx * dx > radius * radius:
                continue
            y0 = max(0, -dy)
            y1 = min(height, height - dy)
            x0 = max(0, -dx)
            x1 = min(width, width - dx)
            if y0 >= y1 or x0 >= x1:
                continue
            out[y0 + dy:y1 + dy, x0 + dx:x1 + dx] |= occ[y0:y1, x0:x1]
    return out


def raster_rectangles(shape, resolution, rectangles, padding=0.0):
    """Mark every cell touched by a rectangle expanded by ``padding`` metres."""
    rows, cols = shape
    mask = np.zeros(shape, dtype=bool)
    for x1, y1, x2, y2 in rectangles:
        c0 = max(0, int(math.floor((x1 - padding) / resolution)))
        c1 = min(cols, int(math.ceil((x2 + padding) / resolution)))
        r0 = max(0, int(math.floor((y1 - padding) / resolution)))
        r1 = min(rows, int(math.ceil((y2 + padding) / resolution)))
        if r0 < r1 and c0 < c1:
            mask[r0:r1, c0:c1] = True
    return mask


def _nearest_free(occ, cell):
    if not occ[cell]:
        return cell
    height, width = occ.shape
    seen = {cell}
    queue = deque([cell])
    while queue:
        row, col = queue.popleft()
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nxt = (row + dr, col + dc)
            if nxt in seen or not (0 <= nxt[0] < height and 0 <= nxt[1] < width):
                continue
            if not occ[nxt]:
                return nxt
            seen.add(nxt)
            queue.append(nxt)
    return cell


def astar(occupancy, start_xy, goal_xy, resolution, inflation=1):
    """8-connected A* over a boolean occupancy grid."""
    occ = inflate(occupancy, inflation)
    height, width = occ.shape

    def cell(point):
        return (int(point[1] / resolution), int(point[0] / resolution))

    def clamp(row, col):
        return (min(max(row, 0), height - 1), min(max(col, 0), width - 1))

    start = clamp(*cell(start_xy))
    goal = _nearest_free(occ, clamp(*cell(goal_xy)))
    occ = occ.copy()
    occ[start] = False
    queue = [(0.0, start)]
    came = {}
    cost = {start: 0.0}
    closed = set()
    moves = [
        (-1, 0, 1), (1, 0, 1), (0, -1, 1), (0, 1, 1),
        (-1, -1, math.sqrt(2)), (-1, 1, math.sqrt(2)),
        (1, -1, math.sqrt(2)), (1, 1, math.sqrt(2)),
    ]
    while queue:
        _, cur = heapq.heappop(queue)
        if cur in closed:
            continue
        if cur == goal:
            path = [cur]
            while cur in came:
                cur = came[cur]
                path.append(cur)
            path.reverse()
            return np.array([[(c + 0.5) * resolution, (r + 0.5) * resolution] for r, c in path])
        closed.add(cur)
        for dr, dc, step_cost in moves:
            nxt = (cur[0] + dr, cur[1] + dc)
            if not (0 <= nxt[0] < height and 0 <= nxt[1] < width) or occ[nxt] or nxt in closed:
                continue
            new_cost = cost[cur] + step_cost
            if new_cost < cost.get(nxt, float("inf")):
                cost[nxt] = new_cost
                came[nxt] = cur
                heuristic = math.hypot(goal[0] - nxt[0], goal[1] - nxt[1])
                heapq.heappush(queue, (new_cost + heuristic, nxt))
    return np.empty((0, 2))


def plan_path(occupancy, start_xy, goal_xy, resolution, rectangles, robot_radius, width, height):
    """Global path on the lidar grid plus the known walls.

    The lidar map is often still empty where a wall stands, so A* used to draw
    a path straight through it. Walls are rasterized with the robot radius and
    a safety margin, and the map border is closed the same way.
    """
    occ = np.asarray(occupancy, dtype=bool)
    padding = float(robot_radius) + SAFETY_MARGIN
    blocked = inflate(occ, 1)
    blocked |= raster_rectangles(occ.shape, resolution, rectangles, padding)
    cells = int(math.ceil(padding / resolution))
    if 0 < cells * 2 < min(occ.shape):
        blocked[:cells, :] = True
        blocked[-cells:, :] = True
        blocked[:, :cells] = True
        blocked[:, -cells:] = True
    return astar(blocked, start_xy, goal_xy, resolution, inflation=0)


def _segment_clear(a, b, rectangles, robot_radius, bounds, margin=SAFETY_MARGIN):
    dist = math.hypot(b[0] - a[0], b[1] - a[1])
    steps = max(1, int(dist / 0.1))
    for i in range(steps + 1):
        t = i / steps
        px = a[0] + (b[0] - a[0]) * t
        py = a[1] + (b[1] - a[1]) * t
        if _clearance_at(px, py, rectangles, (), robot_radius, bounds) < margin:
            return False
    return True


def path_target(path, pose_xy, lookahead=LOOKAHEAD, rectangles=(), robot_radius=0.28, bounds=None):
    """Look ahead along the path, but not through a wall.

    A straight line to a later waypoint cuts corners and puts the robot on the wall.
    """
    if path is None or len(path) == 0:
        return None
    pose = np.asarray(pose_xy, dtype=float)[:2]
    nearest = int(np.argmin(np.linalg.norm(path - pose, axis=1)))
    chosen = path[nearest]
    for point in path[nearest:]:
        if np.linalg.norm(point - pose) > lookahead + 0.35:
            break
        if rectangles and not _segment_clear(pose, point, rectangles, robot_radius, bounds):
            break
        chosen = point
        if np.linalg.norm(point - pose) >= lookahead:
            break
    return chosen


def should_replan(step, path, pose_xy, period=8, stray=1.2):
    if path is None or len(path) == 0 or step % period == 0:
        return True
    gap = np.linalg.norm(np.asarray(path) - np.asarray(pose_xy, dtype=float)[:2], axis=1)
    return float(np.min(gap)) > stray


def _gap_to_rects(px, py, rectangles):
    gap = 1e6
    for x1, y1, x2, y2 in rectangles:
        if x1 <= px <= x2 and y1 <= py <= y2:
            gap = min(gap, -min(px - x1, x2 - px, py - y1, y2 - py))
        else:
            dx = max(x1 - px, 0.0, px - x2)
            dy = max(y1 - py, 0.0, py - y2)
            gap = min(gap, math.hypot(dx, dy))
    return gap


def _gap_to_bounds(px, py, bounds):
    if not bounds:
        return 1e6
    width, height = bounds
    return min(px, py, width - px, height - py)


def _clearance_at(px, py, rectangles, obstacles, robot_radius, bounds):
    gap = min(_gap_to_rects(px, py, rectangles), _gap_to_bounds(px, py, bounds)) - robot_radius
    for ox, oy, rad in obstacles:
        gap = min(gap, math.hypot(px - ox, py - oy) - rad - robot_radius)
    return gap


def _escape_omega(pose, rectangles, obstacles, robot_radius, bounds, dt):
    """Turn toward the nearby heading with the most room, instead of grinding a wall."""
    x, y, th = float(pose[0]), float(pose[1]), float(pose[2])
    best_heading = th
    best_gap = -1e9
    for k in range(16):
        heading = wrap_angle(th + (k + 0.5 - 8) * (math.pi / 8))
        px = x + 0.7 * math.cos(heading)
        py = y + 0.7 * math.sin(heading)
        gap = _clearance_at(px, py, rectangles, obstacles, robot_radius, bounds)
        if gap > best_gap:
            best_gap = gap
            best_heading = heading
    delta = wrap_angle(best_heading - th)
    if abs(delta) < 0.35:
        delta = 0.8 if delta >= 0 else -0.8
    return float(max(-1.1, min(1.1, delta / max(dt, 1e-3))))


def dwa_control(pose, goal, obstacles, v_prev=0.0, w_prev=0.0, dt=0.15,
                robot_radius=0.28, rectangles=(), bounds=None, margin=SAFETY_MARGIN):
    """Sample short trajectories and pick one that stays clear of walls."""
    best = None
    best_score = float("inf")
    best_traj = None
    for v in np.linspace(0.0, 0.7, 8):
        for omega in np.linspace(-1.2, 1.2, 21):
            x, y, th = float(pose[0]), float(pose[1]), float(pose[2])
            traj = []
            clearance = 1e6
            blocked = False
            for _ in range(12):
                x += v * math.cos(th) * dt
                y += v * math.sin(th) * dt
                th = wrap_angle(th + omega * dt)
                traj.append((x, y))
                clearance = min(
                    clearance,
                    _clearance_at(x, y, rectangles, obstacles, robot_radius, bounds),
                )
                if clearance < margin:
                    blocked = True
                    break
            if blocked:
                continue
            end = np.asarray(traj[-1])
            goal_cost = float(np.linalg.norm(end - np.asarray(goal, dtype=float)[:2]))
            heading_cost = abs(wrap_angle(math.atan2(goal[1] - y, goal[0] - x) - th))
            smooth = 0.15 * abs(v - v_prev) + 0.08 * abs(omega - w_prev)
            # Hard rejection already enforces the margin. A 1/clearance term made
            # standing in open space beat driving toward a waypoint near a wall.
            clear_cost = 1.4 * max(0.0, 0.45 - clearance)
            score = goal_cost + 0.4 * heading_cost + clear_cost + smooth - 0.2 * v
            if score < best_score:
                best_score = score
                best = (float(v), float(omega))
                best_traj = np.asarray(traj)
    if best is None:
        omega = _escape_omega(pose, rectangles, obstacles, robot_radius, bounds, dt)
        return 0.0, omega, np.asarray([pose[:2]])
    return best[0], best[1], best_traj
