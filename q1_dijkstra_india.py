"""
Q1: Dijkstra's Algorithm - Indian Cities Road Distance Network
Finds shortest road path from a source city to all other cities.
Data sourced from approximate NH (National Highway) road distances.
"""

import heapq

# Road distances (km) between major Indian cities via highways
# Format: { city: [(neighbor, distance_km), ...] }
INDIA_ROAD_GRAPH = {
    "Delhi": [("Jaipur", 281), ("Agra", 233), ("Chandigarh", 274), ("Lucknow", 555), ("Amritsar", 452)],
    "Mumbai": [("Pune", 149), ("Surat", 284), ("Nashik", 167), ("Aurangabad", 339), ("Goa", 590)],
    "Kolkata": [("Bhubaneswar", 441), ("Patna", 597), ("Ranchi", 418), ("Siliguri", 569)],
    "Chennai": [("Bangalore", 346), ("Hyderabad", 626), ("Coimbatore", 497), ("Madurai", 459), ("Pondicherry", 162)],
    "Bangalore": [("Chennai", 346), ("Hyderabad", 569), ("Mysore", 143), ("Coimbatore", 365), ("Mangalore", 352)],
    "Hyderabad": [("Bangalore", 569), ("Chennai", 626), ("Pune", 560), ("Nagpur", 500), ("Vijayawada", 275)],
    "Jaipur": [("Delhi", 281), ("Agra", 238), ("Jodhpur", 335), ("Udaipur", 395), ("Ajmer", 135)],
    "Agra": [("Delhi", 233), ("Jaipur", 238), ("Lucknow", 363), ("Gwalior", 120)],
    "Lucknow": [("Delhi", 555), ("Agra", 363), ("Kanpur", 85), ("Varanasi", 286), ("Allahabad", 200)],
    "Pune": [("Mumbai", 149), ("Hyderabad", 560), ("Aurangabad", 235), ("Nashik", 210), ("Goa", 463)],
    "Ahmedabad": [("Surat", 265), ("Jaipur", 670), ("Mumbai", 524), ("Rajkot", 215), ("Vadodara", 111)],
    "Chandigarh": [("Delhi", 274), ("Amritsar", 229), ("Shimla", 115), ("Jammu", 310)],
    "Amritsar": [("Chandigarh", 229), ("Delhi", 452), ("Jammu", 212), ("Ludhiana", 141)],
    "Bhopal": [("Indore", 196), ("Nagpur", 354), ("Gwalior", 418), ("Jabalpur", 295)],
    "Indore": [("Bhopal", 196), ("Ahmedabad", 397), ("Nagpur", 497), ("Ujjain", 55)],
    "Nagpur": [("Hyderabad", 500), ("Bhopal", 354), ("Aurangabad", 340), ("Jabalpur", 312), ("Raipur", 295)],
    "Varanasi": [("Lucknow", 286), ("Patna", 233), ("Allahabad", 125), ("Gorakhpur", 260)],
    "Patna": [("Varanasi", 233), ("Kolkata", 597), ("Ranchi", 327), ("Gorakhpur", 259)],
    "Bhubaneswar": [("Kolkata", 441), ("Visakhapatnam", 444), ("Raipur", 440)],
    "Visakhapatnam": [("Bhubaneswar", 444), ("Vijayawada", 353), ("Hyderabad", 626)],
    "Vijayawada": [("Hyderabad", 275), ("Visakhapatnam", 353), ("Chennai", 435)],
    "Coimbatore": [("Chennai", 497), ("Bangalore", 365), ("Madurai", 213), ("Kochi", 185)],
    "Kochi": [("Coimbatore", 185), ("Thiruvananthapuram", 205), ("Madurai", 325), ("Mangalore", 359)],
    "Thiruvananthapuram": [("Kochi", 205), ("Madurai", 275)],
    "Madurai": [("Chennai", 459), ("Coimbatore", 213), ("Thiruvananthapuram", 275), ("Kochi", 325)],
    "Goa": [("Mumbai", 590), ("Pune", 463), ("Mangalore", 380)],
    "Mangalore": [("Bangalore", 352), ("Goa", 380), ("Kochi", 359)],
    "Aurangabad": [("Mumbai", 339), ("Pune", 235), ("Nagpur", 340)],
    "Nashik": [("Mumbai", 167), ("Pune", 210), ("Aurangabad", 100)],
    "Surat": [("Mumbai", 284), ("Ahmedabad", 265), ("Vadodara", 152)],
    "Vadodara": [("Ahmedabad", 111), ("Surat", 152), ("Indore", 295)],
    "Rajkot": [("Ahmedabad", 215), ("Surat", 255)],
    "Gwalior": [("Agra", 120), ("Bhopal", 418), ("Delhi", 351)],
    "Jabalpur": [("Bhopal", 295), ("Nagpur", 312), ("Raipur", 490)],
    "Raipur": [("Nagpur", 295), ("Bhubaneswar", 440), ("Jabalpur", 490), ("Ranchi", 530)],
    "Ranchi": [("Patna", 327), ("Kolkata", 418), ("Raipur", 530)],
    "Allahabad": [("Lucknow", 200), ("Varanasi", 125)],
    "Kanpur": [("Lucknow", 85), ("Delhi", 475)],
    "Jodhpur": [("Jaipur", 335), ("Ajmer", 200), ("Udaipur", 250)],
    "Udaipur": [("Jaipur", 395), ("Jodhpur", 250), ("Ahmedabad", 260)],
    "Ajmer": [("Jaipur", 135), ("Jodhpur", 200)],
    "Jammu": [("Amritsar", 212), ("Chandigarh", 310)],
    "Ludhiana": [("Amritsar", 141), ("Chandigarh", 95), ("Delhi", 310)],
    "Shimla": [("Chandigarh", 115), ("Delhi", 343)],
    "Gorakhpur": [("Lucknow", 260), ("Varanasi", 260), ("Patna", 259)],
    "Siliguri": [("Kolkata", 569)],
    "Ujjain": [("Indore", 55), ("Bhopal", 183)],
    "Pondicherry": [("Chennai", 162), ("Madurai", 340)],
}


def dijkstra(graph, source):
    """
    Dijkstra's algorithm: finds shortest path from source to all nodes.
    Returns (distances dict, predecessors dict)
    """
    dist = {city: float('inf') for city in graph}
    dist[source] = 0
    prev = {city: None for city in graph}

    # Min-heap: (distance, city)
    heap = [(0, source)]
    visited = set()

    while heap:
        d, u = heapq.heappop(heap)

        if u in visited:
            continue
        visited.add(u)

        for v, weight in graph.get(u, []):
            if v not in dist:
                dist[v] = float('inf')
                prev[v] = None
            new_dist = d + weight
            if new_dist < dist[v]:
                dist[v] = new_dist
                prev[v] = u
                heapq.heappush(heap, (new_dist, v))

    return dist, prev


def reconstruct_path(prev, source, destination):
    """Trace back the shortest path from destination to source."""
    path = []
    node = destination
    while node is not None:
        path.append(node)
        node = prev[node]
    path.reverse()
    if path[0] == source:
        return path
    return []  # No path found


def print_shortest_path(source, destination, graph):
    dist, prev = dijkstra(graph, source)

    print(f"\n{'='*55}")
    print(f"  Dijkstra's Shortest Path: {source} → {destination}")
    print(f"{'='*55}")

    if dist[destination] == float('inf'):
        print(f"  No road path found between {source} and {destination}.")
        return

    path = reconstruct_path(prev, source, destination)
    print(f"  Path   : {' → '.join(path)}")
    print(f"  Distance: {dist[destination]} km")
    print(f"  Hops   : {len(path) - 1} cities")


def print_all_distances(source, graph):
    dist, _ = dijkstra(graph, source)
    print(f"\n{'='*55}")
    print(f"  All shortest road distances from: {source}")
    print(f"{'='*55}")
    reachable = {k: v for k, v in dist.items() if v != float('inf') and k != source}
    for city, d in sorted(reachable.items(), key=lambda x: x[1]):
        print(f"  {city:<22} {d:>6} km")
    unreachable = [k for k, v in dist.items() if v == float('inf')]
    if unreachable:
        print(f"\n  Unreachable: {', '.join(unreachable)}")


# ─── Main ────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "="*55)
    print("   DIJKSTRA'S ALGORITHM — INDIA ROAD NETWORK")
    print("="*55)
    print(f"  Cities in graph: {len(INDIA_ROAD_GRAPH)}")

    # Demo 1: All distances from Delhi
    print_all_distances("Delhi", INDIA_ROAD_GRAPH)

    # Demo 2: Specific routes
    routes = [
        ("Mumbai", "Kolkata"),
        ("Chennai", "Amritsar"),
        ("Kochi", "Jammu"),
        ("Bangalore", "Patna"),
    ]
    for src, dst in routes:
        print_shortest_path(src, dst, INDIA_ROAD_GRAPH)

    # Demo 3: Interactive mode
    print("\n" + "="*55)
    print("  INTERACTIVE MODE")
    print("="*55)
    print("  Available cities:")
    cities = sorted(INDIA_ROAD_GRAPH.keys())
    for i, c in enumerate(cities):
        print(f"  {c:<20}", end="" if (i+1) % 3 else "\n")
    print("\n")

    while True:
        src = input("  Enter source city (or 'quit'): ").strip()
        if src.lower() == 'quit':
            break
        dst = input("  Enter destination city: ").strip()
        if src in INDIA_ROAD_GRAPH and dst in INDIA_ROAD_GRAPH:
            print_shortest_path(src, dst, INDIA_ROAD_GRAPH)
        else:
            not_found = [c for c in [src, dst] if c not in INDIA_ROAD_GRAPH]
            print(f"  City not found: {', '.join(not_found)}")
