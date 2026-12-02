import heapq
import math
from typing import List, Tuple

Coord = Tuple[float, float]


def _haversine_meters(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def point_in_restricted_zone(lat: float, lon: float, zones: List[dict], buffer_m: float = 0.0) -> dict | None:
    for z in zones:
        z_lat = float(z["lat"])
        z_lon = float(z["lon"])
        radius_m = float(z.get("radius_m", 450.0)) + buffer_m
        if _haversine_meters(lat, lon, z_lat, z_lon) <= radius_m:
            return z
    return None


def segment_intersects_restricted_zone(
    a: Coord, b: Coord, zones: List[dict], buffer_m: float = 35.0, samples: int = 12
) -> dict | None:
    for i in range(samples + 1):
        t = i / samples
        lat = a[0] + (b[0] - a[0]) * t
        lon = a[1] + (b[1] - a[1]) * t
        hit = point_in_restricted_zone(lat, lon, zones, buffer_m=buffer_m)
        if hit is not None:
            return hit
    return None


def compute_safe_corridor(
    origin: List[float],
    destination: List[float],
    restricted_zones: List[dict] | None = None,
    wind_speed_kt: float = 0.0,
    wind_from_deg: float = 0.0,
) -> dict:
    zones = restricted_zones or []
    o_lat, o_lon = float(origin[0]), float(origin[1])
    d_lat, d_lon = float(destination[0]), float(destination[1])

    origin_zone = point_in_restricted_zone(o_lat, o_lon, zones, buffer_m=0.0)
    dest_zone = point_in_restricted_zone(d_lat, d_lon, zones, buffer_m=0.0)

    if origin_zone is not None or dest_zone is not None:
        blocked_name = (origin_zone or dest_zone).get("name", "Restricted Zone")
        return {
            "waypoints": [],
            "corridor_feasible": False,
            "zone_violation": f"Endpoint inside restricted no-fly zone: {blocked_name}",
            "zones_avoided": [],
        }

    # Bounding box around origin and destination with margin for detours
    min_lat = min(o_lat, d_lat) - 0.025
    max_lat = max(o_lat, d_lat) + 0.025
    min_lon = min(o_lon, d_lon) - 0.025
    max_lon = max(o_lon, d_lon) + 0.025

    grid_n = 28
    d_lat_step = (max_lat - min_lat) / grid_n
    d_lon_step = (max_lon - min_lon) / grid_n

    def to_cell(lat: float, lon: float) -> Tuple[int, int]:
        r = max(0, min(grid_n, int(round((lat - min_lat) / max(1e-9, d_lat_step)))))
        c = max(0, min(grid_n, int(round((lon - min_lon) / max(1e-9, d_lon_step)))))
        return (r, c)

    def to_coord(cell: Tuple[int, int]) -> Coord:
        return (min_lat + cell[0] * d_lat_step, min_lon + cell[1] * d_lon_step)

    start_cell = to_cell(o_lat, o_lon)
    goal_cell = to_cell(d_lat, d_lon)

    def is_blocked(cell: Tuple[int, int]) -> bool:
        if cell in (start_cell, goal_cell):
            return False
        lat, lon = to_coord(cell)
        return point_in_restricted_zone(lat, lon, zones, buffer_m=25.0) is not None

    open_heap = [(0.0, start_cell)]
    came_from: dict[Tuple[int, int], Tuple[int, int] | None] = {start_cell: None}
    g_score: dict[Tuple[int, int], float] = {start_cell: 0.0}

    neighbors_8 = [
        (-1, 0), (1, 0), (0, -1), (0, 1),
        (-1, -1), (-1, 1), (1, -1), (1, 1),
    ]

    found = False
    while open_heap:
        _, curr = heapq.heappop(open_heap)
        if curr == goal_cell:
            found = True
            break

        c_lat, c_lon = to_coord(curr)
        for dr, dc in neighbors_8:
            nr, nc = curr[0] + dr, curr[1] + dc
            if not (0 <= nr <= grid_n and 0 <= nc <= grid_n):
                continue
            nxt = (nr, nc)
            if is_blocked(nxt):
                continue

            n_lat, n_lon = to_coord(nxt)
            step_m = _haversine_meters(c_lat, c_lon, n_lat, n_lon)
            wind_penalty = 1.0 + (max(0.0, wind_speed_kt) * 0.004)
            tentative_g = g_score[curr] + step_m * wind_penalty

            if tentative_g < g_score.get(nxt, float("inf")):
                came_from[nxt] = curr
                g_score[nxt] = tentative_g
                h_m = _haversine_meters(n_lat, n_lon, d_lat, d_lon)
                heapq.heappush(open_heap, (tentative_g + h_m, nxt))

    if not found:
        return {
            "waypoints": [],
            "corridor_feasible": False,
            "zone_violation": "No obstacle-free A* corridor around restricted zone(s).",
            "zones_avoided": [],
        }

    path_cells: List[Tuple[int, int]] = []
    node: Tuple[int, int] | None = goal_cell
    while node is not None:
        path_cells.append(node)
        node = came_from.get(node)
    path_cells.reverse()

    waypoints: List[List[float]] = [[round(o_lat, 6), round(o_lon, 6)]]
    for cell in path_cells[1:-1]:
        lat, lon = to_coord(cell)
        waypoints.append([round(lat, 6), round(lon, 6)])
    waypoints.append([round(d_lat, 6), round(d_lon, 6)])

    zones_avoided = []
    for z in zones:
        for i in range(len(waypoints) - 1):
            a = (waypoints[i][0], waypoints[i][1])
            b = (waypoints[i + 1][0], waypoints[i + 1][1])
            mid_lat = (a[0] + b[0]) / 2.0
            mid_lon = (a[1] + b[1]) / 2.0
            if _haversine_meters(mid_lat, mid_lon, z["lat"], z["lon"]) <= float(z.get("radius_m", 450.0)) + 250.0:
                if z["name"] not in zones_avoided:
                    zones_avoided.append(z["name"])
                break

    return {
        "waypoints": waypoints,
        "corridor_feasible": True,
        "zone_violation": None,
        "zones_avoided": zones_avoided,
    }