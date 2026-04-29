# 🗺️ UGV Dijkstra Algorithm

Implementation of **Dijkstra's Shortest Path Algorithm** in Python, applied to real-world inspired scenarios — including an India city road network and an Unmanned Ground Vehicle (UGV) navigation system (static & dynamic).

## 📌 About

This project demonstrates how Dijkstra's algorithm finds the shortest path in weighted graphs, applied to two distinct contexts: routing between Indian cities, and navigating a UGV through a grid environment with both fixed and changing obstacles.

## 📂 Contents

| File | Description |
|------|-------------|
| `q1_dijkstra_india.py` | Finds the **shortest route between Indian cities** using a weighted road graph |
| `q2_ugv_static.py` | UGV navigation on a **static obstacle grid** using Dijkstra |
| `q3_ugv_dynamic.py` | UGV navigation with **dynamic obstacles** that change during traversal |

## 🧠 Concepts Covered

- **Dijkstra's Algorithm** — Priority queue-based shortest path
- **Graph representation** — Adjacency lists with edge weights
- **Grid-based pathfinding** — Mapping a 2D grid to a weighted graph
- **Dynamic re-planning** — Updating the path when obstacles change at runtime

## 🛠️ Tech Stack

| Tool | Purpose |
|------|---------|
| Python 3 | Core language |
| `heapq` | Priority queue for Dijkstra |
| Standard Library | Graph logic, I/O |

## 🚀 Getting Started

### Prerequisites
- Python 3.7+

### Run the programs

```bash
# Clone the repo
git clone https://github.com/cjprnv/ugv-dijikistra-algorithm.git
cd ugv-dijikistra-algorithm

# Shortest path between Indian cities
python q1_dijkstra_india.py

# UGV static navigation
python q2_ugv_static.py

# UGV dynamic navigation
python q3_ugv_dynamic.py
```

## 📊 Sample Output

```
Shortest path from Mumbai to Delhi:
Mumbai → Pune → Nagpur → Bhopal → Delhi
Total distance: 1462 km
```

## 🔍 Algorithm Overview

```
1. Initialize all distances to infinity except the source (0)
2. Use a min-heap priority queue
3. For each node, relax all neighboring edges
4. Repeat until destination is reached
5. Backtrack to reconstruct the shortest path
```

## 🙋 Author

**cjprnv** — [github.com/cjprnv](https://github.com/cjprnv)
