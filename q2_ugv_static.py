"""
Q2: UGV Pathfinding — Static Obstacles on 70x70 km Battlefield Grid
Uses A* algorithm to find optimal path from start to goal.
Grid: 70x70 cells (each cell = 1 km²)
Three obstacle densities: LOW (10%), MEDIUM (25%), HIGH (40%)
Measures of Effectiveness (MOE) reported after each run.
"""

import heapq
import random
import time
import math

GRID_SIZE = 70  # 70x70 km

DENSITY_LEVELS = {
    "LOW":    0.10,
    "MEDIUM": 0.25,
    "HIGH":   0.40,
}

OBSTACLE = 1
FREE     = 0


# ─── Grid Generation ─────────────────────────────────────────

def generate_grid(density: float, start, goal, seed=42):
    """
    Randomly place obstacles. Start and goal cells are always kept free.
    """
    random.seed(seed)
    grid = [[FREE] * GRID_SIZE for _ in range(GRID_SIZE)]
    total_cells = GRID_SIZE * GRID_SIZE
    num_obstacles = int(total_cells * density)

    placed = 0
    attempts = 0
    while placed < num_obstacles and attempts < total_cells * 5:
        r = random.randint(0, GRID_SIZE - 1)
        c = random.randint(0, GRID_SIZE - 1)
        if (r, c) != start and (r, c) != goal and grid[r][c] == FREE:
            grid[r][c] = OBSTACLE
            placed += 1
        attempts += 1

    return grid, placed


# ─── A* Algorithm ────────────────────────────────────────────

def heuristic(a, b):
    """Euclidean distance heuristic (admissible for 8-directional movement)."""
    return math.sqrt((a[0] - b[0])**2 + (a[1] - b[1])**2)


def get_neighbors(r, c, grid):
    """8-directional movement. Returns (neighbor, move_cost)."""
    directions = [
        (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),   # cardinal
        (-1,-1, 1.414), (-1, 1, 1.414), (1,-1, 1.414), (1, 1, 1.414)  # diagonal
    ]
    neighbors = []
    for dr, dc, cost in directions:
        nr, nc = r + dr, c + dc
        if 0 <= nr < GRID_SIZE and 0 <= nc < GRID_SIZE and grid[nr][nc] == FREE:
            neighbors.append(((nr, nc), cost))
    return neighbors


def astar(grid, start, goal):
    """
    A* search on the grid.
    Returns (path, nodes_expanded, nodes_generated)
    """
    open_heap = []
    heapq.heappush(open_heap, (0 + heuristic(start, goal), 0, start))

    g_score = {start: 0}
    came_from = {start: None}
    nodes_expanded = 0
    nodes_generated = 1
    closed = set()

    while open_heap:
        f, g, current = heapq.heappop(open_heap)

        if current in closed:
            continue
        closed.add(current)
        nodes_expanded += 1

        if current == goal:
            # Reconstruct path
            path = []
            node = goal
            while node is not None:
                path.append(node)
                node = came_from[node]
            path.reverse()
            return path, nodes_expanded, nodes_generated

        for neighbor, move_cost in get_neighbors(*current, grid):
            if neighbor in closed:
                continue
            tentative_g = g + move_cost
            if tentative_g < g_score.get(neighbor, float('inf')):
                g_score[neighbor] = tentative_g
                f_score = tentative_g + heuristic(neighbor, goal)
                heapq.heappush(open_heap, (f_score, tentative_g, neighbor))
                came_from[neighbor] = current
                nodes_generated += 1

    return None, nodes_expanded, nodes_generated  # No path found


# ─── Visualisation ───────────────────────────────────────────

def visualize_grid(grid, path, start, goal, max_display=35):
    """
    Print a scaled-down ASCII map of the grid.
    Only shows top-left max_display x max_display region for readability.
    """
    path_set = set(path) if path else set()
    size = min(max_display, GRID_SIZE)
    print(f"\n  Map (showing {size}x{size} of {GRID_SIZE}x{GRID_SIZE}):")
    print("  " + "─" * (size * 2 + 2))

    for r in range(size):
        row_str = "  |"
        for c in range(size):
            if (r, c) == start:
                row_str += "S "
            elif (r, c) == goal:
                row_str += "G "
            elif (r, c) in path_set:
                row_str += "· "
            elif grid[r][c] == OBSTACLE:
                row_str += "█ "
            else:
                row_str += "  "
        row_str += "|"
        print(row_str)

    print("  " + "─" * (size * 2 + 2))
    print("  S=Start  G=Goal  ·=Path  █=Obstacle")


# ─── Measures of Effectiveness ───────────────────────────────

def compute_moe(path, grid, start, goal, nodes_expanded, nodes_generated,
                obstacles_placed, elapsed_time):
    total_cells = GRID_SIZE * GRID_SIZE
    free_cells = total_cells - obstacles_placed
    obstacle_density = obstacles_placed / total_cells * 100

    if path:
        path_length = sum(
            heuristic(path[i], path[i+1]) for i in range(len(path) - 1)
        )
        straight_line = heuristic(start, goal)
        path_efficiency = (straight_line / path_length * 100) if path_length > 0 else 0
        turns = sum(
            1 for i in range(1, len(path) - 1)
            if (path[i][0] - path[i-1][0], path[i][1] - path[i-1][1]) !=
               (path[i+1][0] - path[i][0], path[i+1][1] - path[i][1])
        )
        found = True
    else:
        path_length = float('inf')
        path_efficiency = 0
        turns = 0
        straight_line = heuristic(start, goal)
        found = False

    print(f"\n  {'─'*50}")
    print(f"  MEASURES OF EFFECTIVENESS (MOE)")
    print(f"  {'─'*50}")
    print(f"  Path Found          : {'YES' if found else 'NO — BLOCKED'}")
    if found:
        print(f"  Path Length         : {path_length:.2f} km")
        print(f"  Waypoints           : {len(path)} cells")
        print(f"  Direction Changes   : {turns}")
        print(f"  Straight-line Dist  : {straight_line:.2f} km")
        print(f"  Path Efficiency     : {path_efficiency:.1f}%  (100% = straight line)")
    print(f"  Nodes Expanded      : {nodes_expanded}")
    print(f"  Nodes Generated     : {nodes_generated}")
    print(f"  Search Efficiency   : {nodes_expanded/nodes_generated*100:.1f}%")
    print(f"  Obstacle Density    : {obstacle_density:.1f}%  ({obstacles_placed}/{total_cells} cells)")
    print(f"  Free Cells          : {free_cells}")
    print(f"  Computation Time    : {elapsed_time*1000:.2f} ms")
    print(f"  {'─'*50}")


# ─── Main ────────────────────────────────────────────────────

def run_scenario(density_name, density_val, start, goal, seed=42):
    print(f"\n{'='*55}")
    print(f"  SCENARIO: {density_name} OBSTACLE DENSITY ({density_val*100:.0f}%)")
    print(f"  Start: {start}  |  Goal: {goal}")
    print(f"{'='*55}")

    grid, obstacles_placed = generate_grid(density_val, start, goal, seed)

    t0 = time.perf_counter()
    path, nodes_expanded, nodes_generated = astar(grid, start, goal)
    elapsed = time.perf_counter() - t0

    visualize_grid(grid, path if path else [], start, goal)
    compute_moe(path, grid, start, goal, nodes_expanded, nodes_generated,
                obstacles_placed, elapsed)

    return path


if __name__ == "__main__":
    print("\n" + "="*55)
    print("  UGV PATHFINDING — 70x70 km BATTLEFIELD GRID")
    print("  Algorithm: A* with Euclidean heuristic")
    print("  Movement : 8-directional (cardinal + diagonal)")
    print("="*55)

    START = (5, 5)
    GOAL  = (64, 64)

    for level, density in DENSITY_LEVELS.items():
        run_scenario(level, density, START, GOAL, seed=7)

    # ── Interactive mode ──────────────────────────────────────
    print("\n" + "="*55)
    print("  CUSTOM RUN")
    print("="*55)
    try:
        sr = int(input("  Start row (0-69): "))
        sc = int(input("  Start col (0-69): "))
        gr = int(input("  Goal  row (0-69): "))
        gc = int(input("  Goal  col (0-69): "))
        dn = input("  Density (LOW / MEDIUM / HIGH): ").strip().upper()

        if dn not in DENSITY_LEVELS:
            print("  Invalid density. Using MEDIUM.")
            dn = "MEDIUM"

        start = (max(0, min(sr, 69)), max(0, min(sc, 69)))
        goal  = (max(0, min(gr, 69)), max(0, min(gc, 69)))
        run_scenario(dn, DENSITY_LEVELS[dn], start, goal, seed=random.randint(1, 999))
    except (ValueError, EOFError):
        print("  Skipping interactive mode.")
