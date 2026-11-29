import pytest
from pydantic import ValidationError
from backend.physics import FlightParams, calculate_flight_envelope
from backend.pathfinder import compute_safe_corridor


def test_hot_weather_reduces_range():
    cool = calculate_flight_envelope(FlightParams(ambient_temp_f=75.0))
    hot = calculate_flight_envelope(FlightParams(ambient_temp_f=102.0))
    assert hot["thermal_penalty_pct"] > 0.0
    assert hot["max_range_miles"] < cool["max_range_miles"]


def test_invalid_inputs_rejected():
    with pytest.raises(ValidationError):
        FlightParams(battery_charge_pct=150.0)


def test_pathfinder_routes_around_storm():
    start = [28.1510, -81.8485]
    goal = [28.1193, -81.8299]
    mid_storm = [{"lat": 28.1350, "lon": -81.8390, "radius_grid": 4}]

    path = compute_safe_corridor(start, goal, storm_cells=mid_storm)
    assert len(path) > 2
    assert path[0][0] == pytest.approx(start[0], abs=0.01)
    assert path[-1][0] == pytest.approx(goal[0], abs=0.01)


def test_pathfinder_returns_empty_when_goal_blocked():
    start = [28.1510, -81.8485]
    goal = [28.1193, -81.8299]
    blocking_storm = [{"lat": goal[0], "lon": goal[1], "radius_grid": 6}]

    path = compute_safe_corridor(start, goal, storm_cells=blocking_storm)
    assert path == []