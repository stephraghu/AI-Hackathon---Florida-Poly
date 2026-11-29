import heapq
import math

# Bounding box around Florida Poly <-> SunTrax corridor
LAT_MIN, LAT_MAX = 28.1050, 28.1650
LON_MIN, LON_MAX = -81.8650, -81.8150
GRID_SIZE = 120


def latlon_to_grid(lat, lon):
    r = round((lat - LAT_MIN) / (LAT_MAX - LAT_MIN) * (GRID_SIZE - 1))
    c = round((lon - LON_MIN) / (LON_MAX - LON_MIN) * (GRID_SIZE - 1))
    return max(0, min(GRID_SIZE - 1, int(r))), max(0, min(GRID_SIZE - 1, int(c)))


def grid_to_latlon(r, c):
    lat = LAT_MIN + (r / (GRID_SIZE - 1)) * (LAT_MAX - LAT_MIN)
    lon = LON_MIN + (c / (GRID_SIZE - 1)) * (LON_MAX - LON_MIN)
    return [round(lat, 6), round(lon, 6)]


def _meters_per_deg_lat():
    return 111320.0


def _meters_per_deg_lon(lat):
    return 111320.0 * math.cos(math.radians(lat))


def _step_heading_deg(dr, dc):
    # North = 0 deg, East = 90 deg, South = 180 deg, West = 270 deg
    dx = dc
    dy = dr
    angle = math.degrees(math.atan2(dx, dy))
    return angle % 360.0


def _wind_penalty(dr, dc, wind_speed_kt: float, wind_from_deg: float) -> float:
    if wind_speed_kt <= 0:
        return 0.0
    # Wind blows TOWARD (wind_from_deg + 180)
    wind_to_rad = math.radians((wind_from_deg + 180.0) % 360.0)
    wx = math.sin(wind_to_rad)
    wy = math.cos(wind_to_rad)

    norm = math.hypot(dc, dr)
    if norm == 0:
        return 0.0
    ux = dc / norm
    uy = dr / norm

    # alignment > 0 means tailwind; alignment < 0 means headwind
    alignment = ux * wx + uy * wy
    headwind_factor = max(0.0, -alignment)
    crosswind_factor = abs(ux * wy - uy * wx)

    # Scale gently so wind nudges route without over-detouring unnecessarily
    speed_scale = min(wind_speed_kt / 15.0, 2.0)
    return speed_scale * (0.45 * headwind_factor + 0.12 * crosswind_factor)


def compute_safe_corridor(
    start_latlon,
    goal_latlon,
    storm_cells=None,
    wind_speed_kt: float = 0.0,
    wind_from_deg: float = 0.0,
    turn_penalty: float = 0.12,
):
    if storm_cells is None:
        storm_cells = []

    start = latlon_to_grid(*start_latlon)
    goal = latlon_to_grid(*goal_latlon)

    blocked = set()
    extra_cost = {}

    for storm in storm_cells:
        s_lat, s_lon = storm["lat"], storm["lon"]
        rad_m = float(storm.get("radius_meters", storm.get("radius_grid", 4) * 120.0))
        buffer_m = float(storm.get("buffer_meters", rad_m * 1.35))
        buffer_weight = float(storm.get("buffer_penalty", 1.5))

        m_lat = _meters_per_deg_lat()
        m_lon = _meters_per_deg_lon(s_lat)

        for r in range(GRID_SIZE):
            for c in range(GRID_SIZE):
                g_lat, g_lon = grid_to_latlon(r, c)
                dist_m = math.hypot((g_lon - s_lon) * m_lon, (g_lat - s_lat) * m_lat)
                if dist_m <= rad_m:
                    blocked.add((r, c))
                elif dist_m <= buffer_m:
                    proximity = 1.0 - ((dist_m - rad_m) / max(1.0, buffer_m - rad_m))
                    extra_cost[(r, c)] = max(
                        extra_cost.get((r, c), 0.0), proximity * buffer_weight
                    )

    blocked.discard(start)
    if goal in blocked:
        return []

    # State in priority queue: (f_score, r, c, prev_dir_index)
    dirs = [
        (-1, 0, 1.0),
        (1, 0, 1.0),
        (0, -1, 1.0),
        (0, 1, 1.0),
        (-1, -1, 1.4142),
        (-1, 1, 1.4142),
        (1, -1, 1.4142),
        (1, 1, 1.4142),
    ]

    start_state = (start[0], start[1], -1)
    pq = [(0.0, start_state)]
    came_from = {}
    cost = {start_state: 0.0}

    while pq:
        _, curr_state = heapq.heappop(pq)
        cr, cc, prev_dir = curr_state

        if (cr, cc) == goal:
            cells = []
            st = curr_state
            while st in came_from:
                cells.append((st[0], st[1]))
                st = came_from[st]
            cells.append(start)
            cells.reverse()

            coords = [[round(start_latlon[0], 6), round(start_latlon[1], 6)]]
            coords.extend(grid_to_latlon(r, c) for r, c in cells[1:-1])
            coords.append([round(goal_latlon[0], 6), round(goal_latlon[1], 6)])
            return coords

        for idx, (dr, dc, base_step) in enumerate(dirs):
            nr, nc = cr + dr, cc + dc
            if not (0 <= nr < GRID_SIZE and 0 <= nc < GRID_SIZE):
                continue
            if (nr, nc) in blocked:
                continue

            step_cost = (
                base_step
                + extra_cost.get((nr, nc), 0.0)
                + _wind_penalty(dr, dc, wind_speed_kt, wind_from_deg)
            )
            if prev_dir != -1 and prev_dir != idx:
                step_cost += turn_penalty

            nxt_state = (nr, nc, idx)
            new_cost = cost[curr_state] + step_cost
            if nxt_state not in cost or new_cost < cost[nxt_state]:
                cost[nxt_state] = new_cost
                h = math.hypot(goal[0] - nr, goal[1] - nc)
                heapq.heappush(pq, (new_cost + h, nxt_state))
                came_from[nxt_state] = curr_state

    return []