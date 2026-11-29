from datetime import datetime, timezone
import math
from pathlib import Path
from typing import Optional
from fastapi import FastAPI, Query, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
import httpx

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

vision_engine = None
vision_error = None

for vid in CANDIDATE_VIDEOS:
    if vid.exists():
        try:
            engine = VertipadVisionEngine(str(vid))
            if engine.is_ready():
                vision_engine = engine
                break
            else:
                vision_error = f"VideoCapture failed to open {vid.name}"
        except Exception as exc:
            vision_error = str(exc)

if vision_engine is None and vision_error is None:
    vision_error = "No IMG_6069.MOV or IMG_6068.MOV found in assets/"

WEATHER_ZONES = []

# Jetson ONE ("Astro") baseline constants
JETSON_MAX_PILOT_LBS = 210.0
JETSON_NOMINAL_RANGE_MI = 11.02
JETSON_NOMINAL_ENDURANCE_MIN = 20.0
JETSON_DEFAULT_CRUISE_KTS = 32.2  # ~37 mph (60 km/h) endurance cruise
JETSON_TOP_SPEED_KTS = 54.7      # ~63 mph (102 km/h) max speed


class FlightAssessmentRequest(BaseModel):
    pilot_weight_lbs: float = Field(default=185.0, ge=50.0, le=260.0)
    battery_charge_pct: float = Field(default=88.0, ge=1.0, le=100.0)
    emergency_leeway_pct: float = Field(default=20.0, ge=5.0, le=50.0)
    ambient_temp_f: Optional[float] = Field(default=None)
    distance_miles: Optional[float] = Field(default=None)
    origin_lat: float = Field(default=28.1510, ge=-90.0, le=90.0)
    origin_lon: float = Field(default=-81.8485, ge=-180.0, le=180.0)
    dest_lat: float = Field(default=28.1193, ge=-90.0, le=90.0)
    dest_lon: float = Field(default=-81.8299, ge=-180.0, le=180.0)
    cruise_speed_kts: float = Field(default=JETSON_DEFAULT_CRUISE_KTS, ge=10.0, le=JETSON_TOP_SPEED_KTS)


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
        0: "Clear Sky",
        1: "Mainly Clear",
        2: "Partly Cloudy",
        3: "Overcast",
        45: "Fog",
        48: "Rime Fog",
        51: "Light Drizzle",
        53: "Moderate Drizzle",
        55: "Dense Drizzle",
        61: "Slight Rain",
        63: "Moderate Rain",
        65: "Heavy Rain",
        80: "Rain Showers",
        81: "Moderate Showers",
        82: "Violent Showers",
        95: "Thunderstorm",
    }
    return mapping.get(code if code is not None else -1, "Fair / Local Conditions")


def fetch_live_weather(lat: float, lon: float) -> dict:
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": lat,
        "longitude": lon,
        "current": "temperature_2m,relative_humidity_2m,wind_speed_10m,wind_direction_10m,weather_code",
        "temperature_unit": "fahrenheit",
        "wind_speed_unit": "kn",
    }
    try:
        with httpx.Client(timeout=4.0) as client:
            resp = client.get(url, params=params)
            resp.raise_for_status()
            payload = resp.json().get("current", {})
        temp_f = float(payload.get("temperature_2m", 82.0))
        wind_kt = float(payload.get("wind_speed_10m", 6.0))
        wind_deg = float(payload.get("wind_direction_10m", 110.0))
        humidity = int(payload.get("relative_humidity_2m", 65))
        code = payload.get("weather_code", 1)
        return {
            "source": "Open-Meteo Live API",
            "condition": weather_code_label(code),
            "temperature_f": round(temp_f, 1),
            "wind_speed_kt": round(wind_kt, 1),
            "wind_from_deg": round(wind_deg, 0),
            "humidity_pct": humidity,
        }
    except Exception:
        return {
            "source": "Fallback Local Weather",
            "condition": "Partly Cloudy (Fallback)",
            "temperature_f": 84.0,
            "wind_speed_kt": 6.5,
            "wind_from_deg": 115.0,
            "humidity_pct": 68,
        }


def geocode_address_query(query: str) -> Optional[dict]:
    url = "https://nominatim.openstreetmap.org/search"
    params = {
        "q": query,
        "format": "json",
        "limit": 1,
    }
    headers = {
        "User-Agent": "AeroGuard-FL-Dispatch-Prototype/1.0"
    }
    try:
        with httpx.Client(timeout=5.0) as client:
            resp = client.get(url, params=params, headers=headers)
            resp.raise_for_status()
            results = resp.json()
        if not results:
            return None
        top = results[0]
        return {
            "lat": round(float(top["lat"]), 6),
            "lon": round(float(top["lon"]), 6),
            "display_name": top.get("display_name", query),
        }
    except Exception:
        return None


def compute_flight_metrics(req: FlightAssessmentRequest, weather: dict) -> dict:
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

    # Calibrated around Jetson ONE ~11.02 mi nominal range at 100% pack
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

    # Reserve battery kept for safe emergency landing / hover leeway at any time
    reserve_pct = float(req.emergency_leeway_pct)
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

    can_reach_one_way_with_leeway = (
        not payload_overload
        and effective_dist_mi <= usable_one_way_range_mi
        and remaining_after_one_way_pct >= reserve_pct
    )
    can_do_round_trip_with_leeway = (
        can_reach_one_way_with_leeway
        and (effective_dist_mi * 2.0) <= usable_one_way_range_mi
        and remaining_after_round_trip_pct >= reserve_pct
    )

    if payload_overload or effective_dist_mi > max_range_miles:
        feasibility_tier = "IMPOSSIBLE"
        feasibility_label = "IMPOSSIBLE — Battery/Range Insufficient for Destination"
        feasibility_detail = (
            f"Payload exceeds 210 lb Jetson ONE limit ({req.pilot_weight_lbs} lbs)."
            if payload_overload
            else f"Trip requires ~{battery_used_one_way_pct}% battery ({effective_dist_mi} mi), exceeding {max_range_miles} mi total range ({req.battery_charge_pct}% battery)."
        )
    elif not can_reach_one_way_with_leeway:
        feasibility_tier = "IMPOSSIBLE"
        feasibility_label = "IMPOSSIBLE — Insufficient Battery After Emergency Landing Leeway"
        feasibility_detail = (
            f"Reaching destination would leave {remaining_after_one_way_pct}% battery, below the {reserve_pct:.0f}% emergency landing reserve."
        )
    elif not can_do_round_trip_with_leeway:
        feasibility_tier = "ONE_WAY_ONLY"
        feasibility_label = "ONE-WAY ONLY — Can Reach Destination With Leeway, Not Return"
        feasibility_detail = (
            f"Can fly one-way ({battery_used_one_way_pct}% used, {remaining_after_one_way_pct}% left), but round trip needs {battery_used_round_trip_pct}% (keeps {reserve_pct:.0f}% emergency leeway)."
        )
    else:
        feasibility_tier = "ROUND_TRIP"
        feasibility_label = "ROUND-TRIP OK — Can Fly There & Back With Emergency Leeway"
        feasibility_detail = (
            f"Round trip uses ~{battery_used_round_trip_pct}% battery and leaves {remaining_after_round_trip_pct}% (≥{reserve_pct:.0f}% emergency landing reserve)."
        )

    is_cleared = bool(feasibility_tier in ("ROUND_TRIP", "ONE_WAY_ONLY") and not payload_overload)

    return {
        "is_cleared": is_cleared,
        "feasibility_tier": feasibility_tier,
        "feasibility_label": feasibility_label,
        "feasibility_detail": feasibility_detail,
        "payload_overload": payload_overload,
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
        "required_range_miles": round(effective_dist_mi * 1.25, 2),
        "thermal_penalty_pct": heat_penalty_pct,
        "ambient_temp_f": round(temp_f, 1),
    }


@app.get("/")
def root():
    return {"service": "AeroGuard FL Local Dispatch Engine", "status": "ok", "ui": "/ui"}


@app.get("/ui")
def serve_ui():
    return FileResponse(UI_PATH)


@app.get("/api/v1/health")
def health():
    return {
        "status": "ok",
        "aircraft_model": "Jetson ONE (Astro / N911FP)",
        "vision_video_loaded": vision_engine is not None,
        "capture_opened": bool(vision_engine and vision_engine.is_ready()),
        "vision_error": vision_error,
        "is_simulated": True,
    }


@app.get("/api/v1/geocode")
def geocode_address(q: str = Query(..., min_length=2)):
    result = geocode_address_query(q)
    if not result:
        return Response(status_code=404, content='{"detail":"Address not found"}', media_type="application/json")
    return result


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
    metrics = compute_flight_metrics(req, weather)

    waypoints = compute_safe_corridor(
        [req.origin_lat, req.origin_lon],
        [req.dest_lat, req.dest_lon],
        storm_cells=WEATHER_ZONES,
        wind_speed_kt=weather["wind_speed_kt"],
        wind_from_deg=weather["wind_from_deg"],
    )

    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "aircraft": "Jetson ONE (Astro / N911FP)",
        "origin": [round(req.origin_lat, 6), round(req.origin_lon, 6)],
        "destination": [round(req.dest_lat, 6), round(req.dest_lon, 6)],
        "envelope": metrics,
        "weather": weather,
        "waypoints": waypoints,
        "hazard_active": len(WEATHER_ZONES) > 0,
        "human_override_required": True,
        "is_simulated": True,
    }


@app.get("/api/v1/vertipad-status")
def vertipad_status(thermal: bool = Query(default=False)):
    if vision_engine is None:
        return {
            "pad_clear": False,
            "detected_hazards": [{"label": vision_error or "no_video", "confidence": 1.0}],
            "hazard_count": 1,
            "simulated_thermal": thermal,
            "source_type": "SAFE_DEFAULT_NO_VIDEO",
        }

    try:
        status = vision_engine.process_next_frame(simulated_thermal=thermal)
        return {
            "pad_clear": status["pad_clear"],
            "detected_hazards": status["detected_hazards"],
            "hazard_count": status["hazard_count"],
            "simulated_thermal": thermal,
            "source_type": "VIDEO_STREAM",
        }
    except Exception as exc:
        return {
            "pad_clear": False,
            "detected_hazards": [{"label": f"vision_error: {exc}", "confidence": 1.0}],
            "hazard_count": 1,
            "simulated_thermal": thermal,
            "source_type": "SAFE_DEFAULT_HOLD",
        }


@app.get("/api/v1/vertipad-frame")
def vertipad_frame(thermal: bool = Query(default=False)):
    if vision_engine is None:
        return Response(status_code=404)
    try:
        status = vision_engine.process_next_frame(simulated_thermal=thermal)
        if not status["jpeg_bytes"]:
            return Response(status_code=500)
        return Response(content=status["jpeg_bytes"], media_type="image/jpeg")
    except Exception:
        return Response(status_code=503)