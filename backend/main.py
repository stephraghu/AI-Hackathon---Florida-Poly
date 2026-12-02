from datetime import datetime, timezone
import math
from pathlib import Path
from typing import Optional
from fastapi import FastAPI, Query, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
import httpx

from backend.copilot import generate_dispatcher_briefing
from backend.pathfinder import compute_safe_corridor
from backend.vision import VertipadVisionEngine

app = FastAPI(title="AeroGuard FL Local Dispatch Engine")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

ROOT_DIR = Path(__file__).resolve().parent.parent
ASSETS_DIR = ROOT_DIR / "assets"
UI_PATH = ROOT_DIR / "ui" / "console.html"

CANDIDATE_VIDEOS = [
    ASSETS_DIR / "IMG_6069.MOV",
    ASSETS_DIR / "IMG_6068.MOV",
    ASSETS_DIR / "img_6069.mov",
    ASSETS_DIR / "img_6068.mov",
]
vision_path = next((str(v) for v in CANDIDATE_VIDEOS if v.exists()), None)
vision_engine = VertipadVisionEngine(vision_path)

FALLBACK_RESTRICTED_ZONES = [
    {
        "id": "NFZ-LAL",
        "name": "Lakeland Linder Intl Airport (Airspace)",
        "category": "airport",
        "lat": 27.9889,
        "lon": -82.0186,
        "radius_m": 1600,
    },
    {
        "id": "NFZ-GOV-1",
        "name": "Polk County Government / Civic Zone",
        "category": "government",
        "lat": 28.0420,
        "lon": -81.9530,
        "radius_m": 600,
    },
    {
        "id": "NFZ-FPU-CORRIDOR",
        "name": "High-Voltage / Restricted Corridor",
        "category": "government",
        "lat": 28.1340,
        "lon": -81.8390,
        "radius_m": 650,
    },
]

FALLBACK_POLICE_INCIDENTS = [
    {
        "id": "INC-2026-401",
        "code": "TRAFFIC / ROADWAY CLOSURE",
        "title": "SR-33 & I-4 Interchange Slowdown / Patrol",
        "location_label": "Near SR-33 & I-4, Lakeland, FL",
        "lat": 28.1415,
        "lon": -81.8935,
        "status": "ACTIVE (PUBLIC LOG)",
        "how_to_get_there": "From FPU, head WSW along SR-559 / I-4 frontage toward SR-33 (~4.2 mi); maintain 300 ft AGL corridor clear of active low-altitude patrol.",
    },
    {
        "id": "INC-2026-408",
        "code": "UTILITY / HAZARD CHECK",
        "title": "Substation & Transmission Line Inspection",
        "location_label": "North Lakeland Corridor, FL",
        "lat": 28.1340,
        "lon": -81.8390,
        "status": "MONITORING",
        "how_to_get_there": "Approach from north/northeast outside the 650m exclusion radius; do not overfly restricted perimeter.",
    },
    {
        "id": "INC-2026-412",
        "code": "PUBLIC EVENT / CROWD",
        "title": "Downtown Lakeland Civic / Lake Mirror Activity",
        "location_label": "Downtown Lakeland, FL",
        "lat": 28.0425,
        "lon": -81.9510,
        "status": "ADVISORY",
        "how_to_get_there": "From FPU, fly SSW (~9.8 mi) staying clear of civic/restricted circles; land only at approved pad.",
    },
]

JETSON_MAX_PILOT_LBS = 210.0
JETSON_NOMINAL_RANGE_MI = 11.02
JETSON_DEFAULT_CRUISE_KTS = 32.2
JETSON_TOP_SPEED_KTS = 54.7
ASTRO_ALTITUDE_FT = 300.0


class FlightAssessmentRequest(BaseModel):
    pilot_weight_lbs: float = Field(default=185.0, ge=50.0, le=260.0)
    battery_charge_pct: float = Field(default=88.0, ge=1.0, le=100.0)
    emergency_getting_there: bool = Field(default=False)
    emergency_leeway_pct: Optional[float] = Field(default=None, ge=5.0, le=50.0)
    ambient_temp_f: Optional[float] = Field(default=None)
    distance_miles: Optional[float] = Field(default=None)
    origin_lat: float = Field(default=28.1510, ge=-90.0, le=90.0)
    origin_lon: float = Field(default=-81.8485, ge=-180.0, le=180.0)
    dest_lat: float = Field(default=28.1193, ge=-90.0, le=90.0)
    dest_lon: float = Field(default=-81.8299, ge=-180.0, le=180.0)
    cruise_speed_kts: float = Field(default=JETSON_DEFAULT_CRUISE_KTS, ge=10.0, le=JETSON_TOP_SPEED_KTS)
    trigger_box: str = Field(default="Box 2")
    pad_clear: bool = Field(default=True)
    active_zones: Optional[list[dict]] = Field(default=None)


def haversine_miles(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r_miles = 3958.8
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r_miles * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    y = math.sin(dl) * math.cos(p2)
    x = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return (math.degrees(math.atan2(y, x)) + 360.0) % 360.0


def weather_code_label(code: Optional[int]) -> str:
    mapping = {
        0: "Clear Sky", 1: "Mainly Clear", 2: "Partly Cloudy", 3: "Overcast",
        45: "Fog", 48: "Rime Fog", 51: "Light Drizzle", 53: "Moderate Drizzle",
        55: "Dense Drizzle", 61: "Slight Rain", 63: "Moderate Rain", 65: "Heavy Rain",
        80: "Rain Showers", 81: "Moderate Showers", 82: "Violent Showers", 95: "Thunderstorm",
    }
    return mapping.get(code if code is not None else -1, "Fair / Local Conditions")


def weather_emoji(condition: str) -> str:
    c = condition.lower()
    if "thunder" in c:
        return "⛈️"
    if "rain" in c or "shower" in c or "drizzle" in c:
        return "🌧️"
    if "fog" in c:
        return "🌫️"
    if "clear" in c:
        return "☀️"
    return "⛅"


def _reverse_city_name(lat: float, lon: float) -> str:
    try:
        with httpx.Client(timeout=3.0) as client:
            resp = client.get(
                "https://nominatim.openstreetmap.org/reverse",
                params={"lat": lat, "lon": lon, "format": "json"},
                headers={"User-Agent": "AeroGuard-FL-Dispatch-Prototype/1.0"},
            )
            resp.raise_for_status()
            addr = resp.json().get("address") or {}
        return addr.get("city") or addr.get("town") or addr.get("village") or addr.get("county") or "Lakeland"
    except Exception:
        return "Lakeland"


def fetch_live_weather(lat: float, lon: float) -> dict:
    city = _reverse_city_name(lat, lon)
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": lat,
        "longitude": lon,
        "current": "temperature_2m,apparent_temperature,relative_humidity_2m,wind_speed_10m,wind_direction_10m,weather_code,precipitation",
        "hourly": "temperature_2m,precipitation_probability,cloud_cover,weather_code",
        "forecast_hours": 8,
        "temperature_unit": "fahrenheit",
        "wind_speed_unit": "kn",
    }
    try:
        with httpx.Client(timeout=4.0) as client:
            resp = client.get(url, params=params)
            resp.raise_for_status()
            data = resp.json()

        current = data.get("current") or {}
        hourly = data.get("hourly") or {}
        h_times = hourly.get("time") or []
        h_temps = hourly.get("temperature_2m") or []
        h_rain = hourly.get("precipitation_probability") or []
        h_clouds = hourly.get("cloud_cover") or []
        h_codes = hourly.get("weather_code") or []

        temp_f = float(current.get("temperature_2m", 82.0))
        feels_f = float(current.get("apparent_temperature", temp_f))
        wind_kt = float(current.get("wind_speed_10m", 6.0))
        wind_deg = float(current.get("wind_direction_10m", 110.0))
        humidity = int(current.get("relative_humidity_2m", 65))
        precip_mm = float(current.get("precipitation", 0.0))
        code = current.get("weather_code", 1)
        cond_label = weather_code_label(code)

        same_hours = 1
        for hc in h_codes[1:8]:
            if hc == code:
                same_hours += 1
            else:
                break

        timeline = []
        for i in range(min(7, len(h_times))):
            t_str = str(h_times[i]).split("T")[-1][:5]
            t_val = float(h_temps[i]) if i < len(h_temps) and h_temps[i] is not None else temp_f
            r_val = int(h_rain[i]) if i < len(h_rain) and h_rain[i] is not None else 0
            c_val = int(h_clouds[i]) if i < len(h_clouds) and h_clouds[i] is not None else 35
            timeline.append({
                "hour": t_str,
                "temp_f": round(t_val, 1),
                "temp_c": round((t_val - 32.0) * 5.0 / 9.0, 1),
                "rain_pct": r_val,
                "cloud_pct": c_val,
            })

        lapse_drop_f = (ASTRO_ALTITUDE_FT / 1000.0) * 3.56
        altitude_actual_f = round(temp_f - lapse_drop_f, 1)
        altitude_feels_f = round(feels_f - lapse_drop_f - (wind_kt * 0.12), 1)

        return {
            "city": city,
            "source": "Open-Meteo Live API",
            "condition": cond_label,
            "emoji": weather_emoji(cond_label),
            "condition_duration_label": f"~{same_hours} hr in current state",
            "temperature_f": round(temp_f, 1),
            "temperature_c": round((temp_f - 32.0) * 5.0 / 9.0, 1),
            "feels_like_f": round(feels_f, 1),
            "astro_altitude_ft": ASTRO_ALTITUDE_FT,
            "altitude_actual_temp_f": altitude_actual_f,
            "altitude_actual_temp_c": round((altitude_actual_f - 32.0) * 5.0 / 9.0, 1),
            "altitude_feels_like_f": altitude_feels_f,
            "altitude_feels_like_c": round((altitude_feels_f - 32.0) * 5.0 / 9.0, 1),
            "wind_speed_kt": round(wind_kt, 1),
            "wind_from_deg": round(wind_deg, 0),
            "humidity_pct": humidity,
            "precip_mm": round(precip_mm, 2),
            "cloud_cover_pct": timeline[0]["cloud_pct"] if timeline else 35,
            "has_precipitation": precip_mm > 0 or (timeline[0]["rain_pct"] >= 30 if timeline else False),
            "rain_chance_this_hour_pct": timeline[0]["rain_pct"] if timeline else 10,
            "precip_prob_next_30m_pct": timeline[0]["rain_pct"] if timeline else 10,
            "hourly_timeline": timeline,
        }
    except Exception:
        base_f = 82.0
        alt_f = round(base_f - (ASTRO_ALTITUDE_FT / 1000.0) * 3.56, 1)
        alt_feels_f = round(alt_f - 1.2, 1)
        fallback_timeline = [
            {
                "hour": f"+{i}h",
                "temp_f": round(base_f - i * 0.5, 1),
                "temp_c": round(((base_f - i * 0.5) - 32) * 5 / 9, 1),
                "rain_pct": 10 + i * 3,
                "cloud_pct": 40,
            }
            for i in range(7)
        ]
        return {
            "city": city,
            "source": "Fallback Local Weather",
            "condition": "Partly Cloudy",
            "emoji": "⛅",
            "condition_duration_label": "~2 hr in current state",
            "temperature_f": base_f,
            "temperature_c": round((base_f - 32.0) * 5.0 / 9.0, 1),
            "feels_like_f": 84.0,
            "astro_altitude_ft": ASTRO_ALTITUDE_FT,
            "altitude_actual_temp_f": alt_f,
            "altitude_actual_temp_c": round((alt_f - 32.0) * 5.0 / 9.0, 1),
            "altitude_feels_like_f": alt_feels_f,
            "altitude_feels_like_c": round((alt_feels_f - 32.0) * 5.0 / 9.0, 1),
            "wind_speed_kt": 6.5,
            "wind_from_deg": 115.0,
            "humidity_pct": 66,
            "precip_mm": 0.0,
            "cloud_cover_pct": 40,
            "has_precipitation": False,
            "rain_chance_this_hour_pct": 12,
            "precip_prob_next_30m_pct": 12,
            "hourly_timeline": fallback_timeline,
        }


def fetch_fema_advisories(state: str = "FL") -> dict:
    url = "https://www.fema.gov/api/open/v2/DisasterDeclarationsSummaries"
    params = {
        "$filter": f"state eq '{state}'",
        "$orderby": "declarationDate desc",
        "$top": 5,
    }
    try:
        with httpx.Client(timeout=4.5) as client:
            resp = client.get(url, params=params)
            resp.raise_for_status()
            records = resp.json().get("DisasterDeclarationsSummaries") or []

        items = []
        for r in records:
            items.append({
                "disaster_number": r.get("disasterNumber"),
                "title": r.get("declarationTitle") or "FEMA Declaration",
                "incident_type": r.get("incidentType") or "General",
                "state": r.get("state") or state,
                "date": str(r.get("declarationDate") or "")[:10],
            })
        if items:
            return {"source": "OpenFEMA DisasterDeclarationsSummaries", "items": items}
    except Exception:
        pass

    return {
        "source": "Fallback FEMA Advisory Feed",
        "items": [
            {
                "disaster_number": "FL-SIM-01",
                "title": "Central Florida AAM Corridor Severe Weather & Flood Awareness",
                "incident_type": "Weather / Flood Advisory",
                "state": state,
                "date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
            }
        ],
    }


def fetch_restricted_zones_in_bbox(
    south: float, west: float, north: float, east: float
) -> list[dict]:
    lat_span = min(0.65, max(0.04, north - south))
    lon_span = min(0.65, max(0.04, east - west))
    c_lat = (south + north) / 2.0
    c_lon = (west + east) / 2.0
    s, n = c_lat - lat_span / 2.0, c_lat + lat_span / 2.0
    w, e = c_lon - lon_span / 2.0, c_lon + lon_span / 2.0

    query = f"""
    [out:json][timeout:6];
    (
      nwr["aeroway"~"aerodrome|helipad"]({s},{w},{n},{e});
      nwr["landuse"="military"]({s},{w},{n},{e});
      nwr["office"="government"]({s},{w},{n},{e});
      nwr["amenity"~"courthouse|police|fire_station|townhall"]({s},{w},{n},{e});
    );
    out center 45;
    """
    try:
        with httpx.Client(timeout=6.0) as client:
            resp = client.post("https://overpass-api.de/api/interpreter", data={"data": query})
            resp.raise_for_status()
            elements = resp.json().get("elements") or []

        zones: list[dict] = []
        seen = set()
        for idx, el in enumerate(elements):
            center = el.get("center") or el
            lat = center.get("lat")
            lon = center.get("lon")
            if lat is None or lon is None:
                continue
            tags = el.get("tags") or {}
            is_airport = "aeroway" in tags
            cat = "airport" if is_airport else "government"
            name = (
                tags.get("name")
                or tags.get("operator")
                or ("Airport / Helipad Restricted Zone" if is_airport else "Government / Restricted Facility")
            )
            key = (round(float(lat), 3), round(float(lon), 3), cat)
            if key in seen:
                continue
            seen.add(key)
            zones.append({
                "id": f"NFZ-{el.get('id', idx)}",
                "name": name,
                "category": cat,
                "lat": round(float(lat), 6),
                "lon": round(float(lon), 6),
                "radius_m": 1200 if is_airport else 500,
            })

        return zones if zones else FALLBACK_RESTRICTED_ZONES
    except Exception:
        return FALLBACK_RESTRICTED_ZONES


def search_addresses_query(query: str, limit: int = 5) -> list[dict]:
    url = "https://nominatim.openstreetmap.org/search"
    params = {"q": query, "format": "json", "limit": limit}
    headers = {"User-Agent": "AeroGuard-FL-Dispatch-Prototype/1.0"}
    try:
        with httpx.Client(timeout=5.0) as client:
            resp = client.get(url, params=params, headers=headers)
            resp.raise_for_status()
            results = resp.json()
        return [
            {
                "lat": round(float(item["lat"]), 6),
                "lon": round(float(item["lon"]), 6),
                "display_name": item.get("display_name", query),
            }
            for item in (results or [])
        ]
    except Exception:
        return []


def compute_flight_metrics(
    req: FlightAssessmentRequest, weather: dict, zone_violation: Optional[str] = None
) -> dict:
    direct_dist_mi = haversine_miles(req.origin_lat, req.origin_lon, req.dest_lat, req.dest_lon)
    effective_dist_mi = (
        float(req.distance_miles)
        if (req.distance_miles is not None and req.distance_miles > 0)
        else round(max(0.15, direct_dist_mi * 1.05), 2)
    )

    route_bearing = bearing_deg(req.origin_lat, req.origin_lon, req.dest_lat, req.dest_lon)
    wind_from = float(weather["wind_from_deg"])
    wind_kt = float(weather["wind_speed_kt"])

    wind_to = (wind_from + 180.0) % 360.0
    rel_angle = math.radians(wind_to - route_bearing)
    outbound_headwind_kt = -wind_kt * math.cos(rel_angle)
    return_headwind_kt = -outbound_headwind_kt

    outbound_gs_kts = max(14.0, req.cruise_speed_kts - outbound_headwind_kt)
    return_gs_kts = max(14.0, req.cruise_speed_kts - return_headwind_kt)
    avg_gs_kts = (outbound_gs_kts + return_gs_kts) / 2.0

    outbound_gs_mph = outbound_gs_kts * 1.15078
    flight_time_min = round((effective_dist_mi / outbound_gs_mph) * 60.0, 1)
    round_trip_time_min = round(
        flight_time_min + (effective_dist_mi / (return_gs_kts * 1.15078)) * 60.0, 1
    )

    temp_f = (
        float(req.ambient_temp_f)
        if req.ambient_temp_f is not None
        else float(weather["temperature_f"])
    )
    heat_penalty_pct = round(max(0.0, (temp_f - 75.0) * 0.35), 1)
    payload_overload = req.pilot_weight_lbs > JETSON_MAX_PILOT_LBS
    weight_factor = max(0.82, req.pilot_weight_lbs / 185.0)
    wind_factor = 1.0 + max(0.0, outbound_headwind_kt) * 0.016
    return_wind_factor = 1.0 + max(0.0, return_headwind_kt) * 0.016

    charge_ratio = req.battery_charge_pct / 100.0
    effective_total_range_mi = (
        JETSON_NOMINAL_RANGE_MI
        * charge_ratio
        / (weight_factor * (1.0 + heat_penalty_pct / 100.0) * wind_factor)
    )
    effective_return_range_mi = (
        JETSON_NOMINAL_RANGE_MI
        * charge_ratio
        / (weight_factor * (1.0 + heat_penalty_pct / 100.0) * return_wind_factor)
    )

    if req.emergency_leeway_pct is not None:
        reserve_pct = float(req.emergency_leeway_pct)
    else:
        reserve_pct = 5.0 if req.emergency_getting_there else 20.0

    usable_battery_pct = max(0.0, req.battery_charge_pct - reserve_pct)
    usable_one_way_range_mi = round(
        effective_total_range_mi * (usable_battery_pct / max(1.0, req.battery_charge_pct)), 2
    )
    max_range_miles = round(effective_total_range_mi, 2)

    battery_used_one_way_pct = round(
        (effective_dist_mi / max(0.2, effective_total_range_mi)) * req.battery_charge_pct, 1
    )
    battery_used_round_trip_pct = round(
        battery_used_one_way_pct
        + (effective_dist_mi / max(0.2, effective_return_range_mi)) * req.battery_charge_pct,
        1,
    )

    remaining_after_one_way_pct = round(req.battery_charge_pct - battery_used_one_way_pct, 1)
    remaining_after_round_trip_pct = round(req.battery_charge_pct - battery_used_round_trip_pct, 1)

    can_reach_one_way = (
        not payload_overload
        and zone_violation is None
        and effective_dist_mi <= usable_one_way_range_mi
        and remaining_after_one_way_pct >= reserve_pct
    )
    can_do_round_trip = (
        can_reach_one_way
        and (effective_dist_mi * 2.0) <= usable_one_way_range_mi
        and remaining_after_round_trip_pct >= reserve_pct
    )

    if zone_violation is not None:
        feasibility_tier = "IMPOSSIBLE"
        feasibility_label = "IMPOSSIBLE — Blocked by Restricted Zone"
        feasibility_detail = zone_violation
    elif payload_overload or effective_dist_mi > max_range_miles:
        feasibility_tier = "IMPOSSIBLE"
        feasibility_label = "IMPOSSIBLE — Battery/Range Cannot Reach Destination"
        feasibility_detail = (
            f"Body/pilot weight ({req.pilot_weight_lbs} lbs) exceeds 210 lb Jetson ONE max."
            if payload_overload
            else f"Trip needs ~{battery_used_one_way_pct}% battery ({effective_dist_mi} mi), over {max_range_miles} mi max range."
        )
    elif not can_reach_one_way:
        feasibility_tier = "IMPOSSIBLE"
        feasibility_label = f"IMPOSSIBLE — Not Enough Battery (Keeps {reserve_pct:.0f}% Reserve)"
        feasibility_detail = (
            f"Reaching destination leaves {remaining_after_one_way_pct}% battery, below the {reserve_pct:.0f}% reserve floor."
        )
    elif not can_do_round_trip:
        feasibility_tier = "ONE_WAY_ONLY"
        feasibility_label = f"ONE-WAY ONLY — Can Go There ({reserve_pct:.0f}% Reserve), Not Back"
        feasibility_detail = (
            f"One-way uses ~{battery_used_one_way_pct}% battery ({remaining_after_one_way_pct}% left), but round-trip needs {battery_used_round_trip_pct}%."
        )
    else:
        feasibility_tier = "ROUND_TRIP"
        feasibility_label = f"ROUND-TRIP CAPABLE — There & Back ({reserve_pct:.0f}% Reserve)"
        feasibility_detail = (
            f"Round-trip uses ~{battery_used_round_trip_pct}% battery and leaves {remaining_after_round_trip_pct}% (≥{reserve_pct:.0f}% reserve)."
        )

    is_cleared = bool(
        feasibility_tier in ("ROUND_TRIP", "ONE_WAY_ONLY")
        and not payload_overload
        and zone_violation is None
    )

    return {
        "is_cleared": is_cleared,
        "feasibility_tier": feasibility_tier,
        "feasibility_label": feasibility_label,
        "feasibility_detail": feasibility_detail,
        "payload_overload": payload_overload,
        "emergency_mode_active": bool(req.emergency_getting_there or reserve_pct <= 5.0),
        "emergency_leeway_pct": reserve_pct,
        "usable_one_way_range_miles": usable_one_way_range_mi,
        "direct_distance_miles": round(direct_dist_mi, 2),
        "distance_miles": effective_dist_mi,
        "flight_time_minutes": flight_time_min,
        "round_trip_time_minutes": round_trip_time_min,
        "ground_speed_kts": round(outbound_gs_kts, 1),
        "avg_ground_speed_kts": round(avg_gs_kts, 1),
        "headwind_kt": round(outbound_headwind_kt, 1),
        "battery_used_pct": battery_used_one_way_pct,
        "battery_used_round_trip_pct": battery_used_round_trip_pct,
        "remaining_battery_pct": remaining_after_one_way_pct,
        "remaining_round_trip_battery_pct": remaining_after_round_trip_pct,
        "max_range_miles": max_range_miles,
        "thermal_penalty_pct": heat_penalty_pct,
        "ambient_temp_f": round(temp_f, 1),
    }


@app.get("/")
def root():
    return {"service": "AeroGuard FL Local Dispatch Engine", "status": "ok", "ui": "/ui"}


@app.get("/ui")
def serve_ui():
    return FileResponse(UI_PATH)


@app.get("/api/v1/geocode")
def geocode_address(q: str = Query(..., min_length=2), limit: int = Query(default=1, ge=1, le=6)):
    matches = search_addresses_query(q, limit=limit)
    if not matches:
        return Response(status_code=404, content='{"detail":"Address not found"}', media_type="application/json")
    return matches[0] if limit == 1 else {"results": matches}


@app.get("/api/v1/restricted-zones")
def restricted_zones(
    south: float = Query(default=27.90),
    west: float = Query(default=-82.10),
    north: float = Query(default=28.25),
    east: float = Query(default=-81.70),
):
    zones = fetch_restricted_zones_in_bbox(south, west, north, east)
    return {"zones": zones}


@app.get("/api/v1/fema-advisories")
def fema_advisories(state: str = Query(default="FL", min_length=2, max_length=2)):
    return fetch_fema_advisories(state=state.upper())


@app.get("/api/v1/police-incidents")
def police_incidents():
    return {
        "source": "Public Incident & Police Dispatch Feed (Simulated Local Demo)",
        "incidents": FALLBACK_POLICE_INCIDENTS,
    }


@app.get("/api/v1/weather")
def get_weather(lat: float = Query(default=28.1510), lon: float = Query(default=-81.8485)):
    weather = fetch_live_weather(lat, lon)
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "coords": [round(lat, 4), round(lon, 4)],
        "weather": weather,
    }


@app.post("/api/v1/assess-flight")
def assess_flight(req: FlightAssessmentRequest):
    mid_lat = (req.origin_lat + req.dest_lat) / 2.0
    mid_lon = (req.origin_lon + req.dest_lon) / 2.0
    weather = fetch_live_weather(mid_lat, mid_lon)
    fema = fetch_fema_advisories("FL")

    zones_to_check = req.active_zones if req.active_zones is not None else FALLBACK_RESTRICTED_ZONES
    corridor = compute_safe_corridor(
        [req.origin_lat, req.origin_lon],
        [req.dest_lat, req.dest_lon],
        restricted_zones=zones_to_check,
        wind_speed_kt=weather["wind_speed_kt"],
        wind_from_deg=weather["wind_from_deg"],
    )

    metrics = compute_flight_metrics(req, weather, zone_violation=corridor.get("zone_violation"))
    vision_snapshot = {
        "pad_clear": req.pad_clear,
        "hazard_count": 0 if req.pad_clear else 1,
        "source_type": "VIDEO_STREAM" if vision_path else "PARKING_PAD_FEED",
    }
    aircraft_name = "Jetson ONE (Astro / N911FP)"

    briefing = generate_dispatcher_briefing(
        aircraft=aircraft_name,
        envelope=metrics,
        weather=weather,
        vision=vision_snapshot,
        corridor=corridor,
        trigger_box=req.trigger_box,
    )

    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "aircraft": aircraft_name,
        "origin": [round(req.origin_lat, 6), round(req.origin_lon, 6)],
        "destination": [round(req.dest_lat, 6), round(req.dest_lon, 6)],
        "corridor": corridor,
        "envelope": metrics,
        "weather": weather,
        "fema": fema,
        "police_incidents": FALLBACK_POLICE_INCIDENTS,
        "waypoints": corridor["waypoints"],
        "briefing": briefing,
        "hazard_active": corridor.get("zone_violation") is not None,
        "human_override_required": True,
        "is_simulated": True,
    }


@app.get("/api/v1/vertipad-status")
def vertipad_status():
    try:
        status = vision_engine.process_next_frame()
        return {
            "pad_clear": status["pad_clear"],
            "detected_hazards": status["detected_hazards"],
            "hazard_count": status["hazard_count"],
            "source_type": status["source_type"],
        }
    except Exception as exc:
        return {
            "pad_clear": False,
            "detected_hazards": [{"label": f"vision_error: {exc}", "confidence": 1.0}],
            "hazard_count": 1,
            "source_type": "SAFE_DEFAULT_HOLD",
        }


@app.get("/api/v1/vertipad-frame")
def vertipad_frame():
    try:
        status = vision_engine.process_next_frame()
        if not status["jpeg_bytes"]:
            return Response(status_code=500)
        return Response(content=status["jpeg_bytes"], media_type="image/jpeg")
    except Exception:
        return Response(status_code=503)