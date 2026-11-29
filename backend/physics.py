from pydantic import BaseModel, Field


class FlightParams(BaseModel):
    pilot_weight_lbs: float = Field(default=185.0, ge=100.0, le=250.0)
    battery_charge_pct: float = Field(default=90.0, ge=10.0, le=100.0)
    ambient_temp_f: float = Field(default=88.0, ge=32.0, le=120.0)
    distance_miles: float = Field(default=4.5, gt=0.0)


def calculate_flight_envelope(params: FlightParams) -> dict:
    # Thermal penalty for Florida summer heat (>75F)
    thermal_deg = max(0.0, (params.ambient_temp_f - 75.0) * 0.004)
    usable_energy = max(0.05, (params.battery_charge_pct / 100.0) - thermal_deg)

    # eVTOL / Jetson ONE baseline endurance reference (~18 miles at 210 lbs max capacity)
    weight_ratio = 210.0 / params.pilot_weight_lbs
    max_range = usable_energy * 18.0 * weight_ratio

    # Apply safety reserve (30% buffer)
    required_range = params.distance_miles * 1.3
    is_cleared = max_range >= required_range

    return {
        "is_cleared": is_cleared,
        "max_range_miles": round(max_range, 2),
        "required_range_miles": round(required_range, 2),
        "thermal_penalty_pct": round(thermal_deg * 100, 1),
        "safety_margin_pct": round(((max_range - required_range) / required_range) * 100, 1) if is_cleared else 0.0,
    }