"""
Q3: UGV Pathfinding — Dynamic Obstacles (Unknown A Priori)
Uses D* Lite: an incremental replanning algorithm.

Key idea:
- UGV starts with no knowledge of obstacles (empty map assumption).
- As it moves, it "senses" obstacles within a sensor radius.
- When a new obstacle is discovered, it replans from the current position.
- This simulates real-world partial observability.

D* Lite is used because it efficiently updates the existing plan
rather than rerunning full A* from scratch each time.
"""

import heapq
import random
import math
import time

GRID_SIZE   = 70
SENSOR_RADIUS = 5     # UGV can see 5 km ahead
FREE        = 0
OBSTACLE    = 1
DYNAMIC_OBS = 2       # obstacles that appear mid-run

INF = float('inf')


# ─── Grid Setup ──────────────────────────────────────────────

def generate_true_map(density: float, start, goal, seed=99):
    """True world map — UGV does NOT know this initially."""
    random.seed(seed)
    grid = [[FREE] * GRID_SIZE for _ in range(GRID_SIZE)]
    total = GRID_SIZE * GRID_SIZE
    num = int(total * density)
    placed = 0
    attempts = 0
    while placed < num and attempts < total * 5:
        r = random.randint(0, GRID_SIZE - 1)
        c = random.randint(0, GRID_SIZE - 1)
        if (r, c) != start and (r, c) != goal and grid[r][c] == FREE:
            grid[r][c] = OBSTACLE
            placed += 1
        attempts += 1
    return grid, placed


def generate_dynamic_events(true_map, n_events=30, seed=123):
    """
    List of (step_number, (row, col)) when a new obstacle suddenly appears.
    Only places them on currently free cells (excluding positions on true map).
    """
    random.seed(seed)
    events = []
    free_cells = [
        (r, c) for r in range(GRID_SIZE) for c in range(GRID_SIZE)
        if true_map[r][c] == FREE
    ]
    random.shuffle(free_cells)
    steps = sorted(random.sample(range(5, 200), min(n_events, len(free_cells))))
    for i, step in enumerate(steps):
        if i < len(free_cells):
            events.append((step, free_cells[i]))
    return events


# ─── Utilities ───────────────────────────────────────────────

def heuristic(a, b):
    return math.sqrt((a[0]-b[0])**2 + (a[1]-b[1])**2)


def neighbors_8(r, c, grid):
    for dr, dc, cost in [(-1,0,1),(1,0,1),(0,-1,1),(0,1,1),
                         (-1,-1,1.414),(-1,1,1.414),(1,-1,1.414),(1,1,1.414)]:
        nr, nc = r+dr, c+dc
        if 0 <= nr < GRID_SIZE and 0 <= nc < GRID_SIZE and grid[nr][nc] == FREE:
            yield (nr, nc), cost


def sense(position, true_map, known_map):
    """
    Reveal cells within sensor radius. Returns list of newly found obstacles.
    """
    r, c = position
    new_obs = []
    for dr in range(-SENSOR_RADIUS, SENSOR_RADIUS+1):
        for dc in range(-SENSOR_RADIUS, SENSOR_RADIUS+1):
            if dr**2 + dc**2 > SENSOR_RADIUS**2:
                continue
            nr, nc = r+dr, c+dc
            if 0 <= nr < GRID_SIZE and 0 <= nc < GRID_SIZE:
                if true_map[nr][nc] != FREE and known_map[nr][nc] == FREE:
                    known_map[nr][nc] = true_map[nr][nc]
                    new_obs.append((nr, nc))
    return new_obs


# ─── A* Replanner ────────────────────────────────────────────
# We use repeated A* (simpler than full D* Lite to implement,
# captures the core idea of replanning on new obstacle discovery).

def astar_known(known_map, start, goal):
    """A* on the known map from current position."""
    open_heap = [(heuristic(start, goal), 0.0, start)]
    g = {start: 0.0}
    came_from = {start: None}
    closed = set()
    expanded = 0

    while open_heap:
        f, gc, cur = heapq.heappop(open_heap)
        if cur in closed:
            continue
        closed.add(cur)
        expanded += 1
        if cur == goal:
            path = []
            n = goal
            while n:
                path.append(n)
                n = came_from[n]
            path.reverse()
            return path, expanded
        for nb, cost in neighbors_8(*cur, known_map):
            ng = gc + cost
            if ng < g.get(nb, INF):
                g[nb] = ng
                came_from[nb] = cur
                heapq.heappush(open_heap, (ng + heuristic(nb, goal), ng, nb))

    return None, expanded  # blocked


# ─── UGV Simulation ──────────────────────────────────────────

def simulate_ugv(true_map, dynamic_events, start, goal, density):
    known_map = [[FREE]*GRID_SIZE for _ in range(GRID_SIZE)]

    position    = start
    full_path   = [start]
    replans     = 0
    total_expanded = 0
    dynamic_hits   = 0
    step_count     = 0
    t0             = time.perf_counter()

    # Apply dynamic events as a lookup: step → cell
    dyn_lookup = {}
    for step, cell in dynamic_events:
        dyn_lookup.setdefault(step, []).append(cell)

    # Initial sense + plan
    sense(position, true_map, known_map)
    current_plan, exp = astar_known(known_map, position, goal)
    total_expanded += exp
    replans += 1

    if current_plan is None:
        print("  No initial path found — heavily blocked.")
        return None, 0, 0, replans, total_expanded, 0

    # Remove start from plan (already there)
    plan_idx = 1

    while position != goal:
        step_count += 1

        # Apply any dynamic obstacles that appear this step
        if step_count in dyn_lookup:
            for cell in dyn_lookup[step_count]:
                if true_map[cell[0]][cell[1]] == FREE:
                    true_map[cell[0]][cell[1]] = DYNAMIC_OBS
                    dynamic_hits += 1

        # Sense surroundings
        new_obstacles = sense(position, true_map, known_map)

        # If new obstacles found OR current plan is blocked → replan
        need_replan = bool(new_obstacles)
        if current_plan and plan_idx < len(current_plan):
            next_cell = current_plan[plan_idx]
            if known_map[next_cell[0]][next_cell[1]] != FREE:
                need_replan = True
        elif current_plan is None or plan_idx >= len(current_plan):
            need_replan = True

        if need_replan:
            current_plan, exp = astar_known(known_map, position, goal)
            total_expanded += exp
            replans += 1
            plan_idx = 1
            if current_plan is None:
                print(f"  Path blocked at {position} after {step_count} steps.")
                break

        # Move one step
        if current_plan and plan_idx < len(current_plan):
            position = current_plan[plan_idx]
            full_path.append(position)
            plan_idx += 1
        else:
            # Arrived or stuck
            break

        if step_count > GRID_SIZE * GRID_SIZE:
            print("  Step limit reached.")
            break

    elapsed = time.perf_counter() - t0
    return full_path, elapsed, step_count, replans, total_expanded, dynamic_hits


# ─── Visualisation ───────────────────────────────────────────

def visualize(true_map, path, start, goal, max_d=35):
    path_set = set(path) if path else set()
    size = min(max_d, GRID_SIZE)
    print(f"\n  True map + UGV path (showing {size}x{size}):")
    print("  " + "─" * (size*2 + 2))
    for r in range(size):
        row = "  |"
        for c in range(size):
            if (r,c) == start:        row += "S "
            elif (r,c) == goal:       row += "G "
            elif (r,c) in path_set:   row += "· "
            elif true_map[r][c] == DYNAMIC_OBS: row += "D "
            elif true_map[r][c] == OBSTACLE:    row += "█ "
            else:                      row += "  "
        print(row + "|")
    print("  " + "─" * (size*2 + 2))
    print("  S=Start  G=Goal  ·=Path  █=Static obs  D=Dynamic obs")


# ─── MOE ─────────────────────────────────────────────────────

def moe(path, start, goal, elapsed, step_count, replans,
        total_expanded, dynamic_hits, n_dynamic_events, density):
    if path and path[-1] == goal:
        path_len = sum(heuristic(path[i], path[i+1]) for i in range(len(path)-1))
        sl = heuristic(start, goal)
        eff = sl / path_len * 100 if path_len else 0
        found = True
    else:
        path_len = INF
        eff = 0
        found = False

    print(f"\n  {'─'*52}")
    print(f"  MEASURES OF EFFECTIVENESS — DYNAMIC ENVIRONMENT")
    print(f"  {'─'*52}")
    print(f"  Goal Reached          : {'YES' if found else 'NO'}")
    if found:
        print(f"  Path Length           : {path_len:.2f} km")
        print(f"  Straight-line Dist    : {heuristic(start,goal):.2f} km")
        print(f"  Path Efficiency       : {eff:.1f}%")
    print(f"  Steps Taken           : {step_count}")
    print(f"  Replanning Events     : {replans}")
    print(f"  Dynamic Obs Appeared  : {dynamic_hits} / {n_dynamic_events} scheduled")
    print(f"  Total Nodes Expanded  : {total_expanded}")
    print(f"  Sensor Radius         : {SENSOR_RADIUS} km")
    print(f"  Obstacle Density      : {density*100:.0f}%")
    print(f"  Computation Time      : {elapsed*1000:.2f} ms")
    print(f"  {'─'*52}")


# ─── Main ────────────────────────────────────────────────────

if __name__ == "__main__":
    print("\n" + "="*55)
    print("  UGV — DYNAMIC OBSTACLE ENVIRONMENT")
    print("  Algorithm : Repeated A* with online replanning")
    print("  Strategy  : Sense → Plan → Move → Replan if needed")
    print(f"  Sensor    : {SENSOR_RADIUS} km radius")
    print("="*55)

    START   = (5, 5)
    GOAL    = (64, 64)
    DENSITY = 0.20   # base static obstacles (20%)
    N_DYN   = 40     # number of dynamic obstacle events

    print(f"\n  Start: {START}   Goal: {GOAL}")
    print(f"  Static density: {DENSITY*100:.0f}%  |  Dynamic events: {N_DYN}")

    true_map, placed = generate_true_map(DENSITY, START, GOAL, seed=55)
    dyn_events = generate_dynamic_events(true_map, n_events=N_DYN, seed=77)

    path, elapsed, steps, replans, expanded, dyn_hits = simulate_ugv(
        true_map, dyn_events, START, GOAL, DENSITY
    )

    visualize(true_map, path if path else [], START, GOAL)
    moe(path, START, GOAL, elapsed, steps, replans,
        expanded, dyn_hits, N_DYN, DENSITY)

    # ── Comparison: static vs dynamic on same map ─────────────
    print("\n" + "="*55)
    print("  COMPARISON: Static A* vs Dynamic Replanning")
    print("="*55)

    from q2_ugv_static import astar as astar_static, generate_grid

    static_grid, _ = generate_grid(DENSITY, START, GOAL, seed=55)
    t0 = time.perf_counter()
    static_path, s_exp, s_gen = astar_static(static_grid, START, GOAL)
    s_time = time.perf_counter() - t0

    if static_path:
        s_len = sum(heuristic(static_path[i], static_path[i+1])
                    for i in range(len(static_path)-1))
    else:
        s_len = INF

    if path and path[-1] == GOAL:
        d_len = sum(heuristic(path[i], path[i+1])
                    for i in range(len(path)-1))
    else:
        d_len = INF

    print(f"  {'Metric':<28} {'Static A*':>12} {'Dynamic':>12}")
    print(f"  {'─'*52}")
    print(f"  {'Path Length (km)':<28} {s_len:>12.2f} {d_len:>12.2f}")
    print(f"  {'Nodes Expanded':<28} {s_exp:>12} {expanded:>12}")
    print(f"  {'Replanning Events':<28} {'0':>12} {replans:>12}")
    print(f"  {'Comp. Time (ms)':<28} {s_time*1000:>12.2f} {elapsed*1000:>12.2f}")
    print(f"  {'Goal Reached':<28} {'YES' if static_path else 'NO':>12} {'YES' if path and path[-1]==GOAL else 'NO':>12}")
    print()
    print("  Note: Dynamic algorithm handles obstacles unknown at start.")
    print("  Static A* fails if an unseen obstacle blocks its pre-planned path.")
