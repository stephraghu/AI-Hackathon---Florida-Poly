from typing import Literal
from ollama import chat
from pydantic import BaseModel, Field


class DispatcherBriefing(BaseModel):
    headline: str = Field(description="Short 6-10 word dispatch summary")
    plain_summary: str = Field(description="Simple, non-technical summary of route, weather/rain outlook, and feasibility")
    technical_briefing: str = Field(description="Technical summary referencing exact telemetry and battery/reserve values")
    watchouts: list[str] = Field(description="Up to 3 short operational risks or notes")
    recommended_action: Literal["CHECKLIST_PASS", "HOLD_OR_REPLAN", "ABORT_DISPATCH"]


SYSTEM_PROMPT = """You are the advisory dispatch briefing assistant for AeroGuard FL (Jetson ONE 'Astro' local prototype).
Rules:
1. Never invent or recalculate numbers; only reference values from the provided telemetry JSON.
2. Provide both a clear plain_summary (everyday non-technical language) and technical_briefing (technical terms).
3. Mention route A-to-B context, weather/rain outlook if present, ONE_WAY_ONLY or IMPOSSIBLE status, emergency battery reserve (5% emergency vs 20% default), and restricted zones.
4. Never approve a flight on your own; final authority belongs strictly to the human dispatcher.
5. Return valid JSON matching the requested schema."""


def generate_dispatcher_briefing(
    aircraft: str,
    envelope: dict,
    weather: dict,
    vision: dict,
    corridor: dict,
    trigger_box: str = "Box 2",
    model: str = "qwen3",
) -> dict:
    fallback = _fallback_briefing(aircraft, envelope, weather, vision, corridor, trigger_box)
    payload = {
        "trigger_box": trigger_box,
        "aircraft": aircraft,
        "envelope": envelope,
        "weather": weather,
        "vision": {
            "pad_clear": vision.get("pad_clear"),
            "hazard_count": vision.get("hazard_count"),
            "source_type": vision.get("source_type"),
        },
        "corridor": corridor,
        "simulated_demo": True,
    }

    try:
        resp = chat(
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": f"Generate an updated instruction briefing after {trigger_box} completed:\n{payload}",
                },
            ],
            format=DispatcherBriefing.model_json_schema(),
            options={"temperature": 0.1},
        )
        parsed = DispatcherBriefing.model_validate_json(resp.message.content)
        return {
            "available": True,
            "model": model,
            "trigger_box": trigger_box,
            "headline": parsed.headline,
            "plain_summary": parsed.plain_summary,
            "technical_briefing": parsed.technical_briefing,
            "briefing": parsed.technical_briefing,
            "watchouts": parsed.watchouts[:3],
            "recommended_action": parsed.recommended_action,
        }
    except Exception:
        return fallback


def _fallback_briefing(
    aircraft: str, envelope: dict, weather: dict, vision: dict, corridor: dict, trigger_box: str
) -> dict:
    tier = envelope.get("feasibility_tier", "IMPOSSIBLE")
    pad_clear = bool(vision.get("pad_clear", False))
    zone_violation = corridor.get("zone_violation")
    dist = envelope.get("distance_miles", "?")
    t_one = envelope.get("flight_time_minutes", "?")
    t_rt = envelope.get("round_trip_time_minutes", "?")
    batt_one = envelope.get("battery_used_pct", "?")
    batt_rt = envelope.get("battery_used_round_trip_pct", "?")
    reserve = envelope.get("emergency_leeway_pct", 20)
    emergency_mode = bool(envelope.get("emergency_mode_active", False))

    cond = str(weather.get("condition", "Fair"))
    rain_prob = weather.get("precip_prob_next_30m_pct")
    rain_note = (
        f" Rain chance in ~30 min is {rain_prob}%."
        if rain_prob is not None
        else ""
    )

    watchouts = []
    if zone_violation:
        watchouts.append(zone_violation)
    if tier == "IMPOSSIBLE":
        watchouts.append(f"Battery cannot reach destination while keeping {reserve:.0f}% emergency reserve.")
    elif tier == "ONE_WAY_ONLY":
        watchouts.append(f"One-way possible with {reserve:.0f}% reserve, but not enough battery for round trip.")
    if not pad_clear:
        watchouts.append("Live landing pad feed shows pad not clear.")
    if rain_prob is not None and rain_prob >= 50:
        watchouts.append(f"Elevated rain risk ({rain_prob}%) within ~30 minutes.")

    reserve_label = "5% emergency reserve" if emergency_mode else f"{reserve:.0f}% default reserve"

    if zone_violation or tier == "IMPOSSIBLE":
        plain = (
            f"[{trigger_box}] Going from A to B (~{dist} mi) is not possible right now with {reserve_label}. "
            f"Weather is {cond.lower()}.{rain_note}"
        )
        action = "ABORT_DISPATCH"
        headline = "Not Possible — Check Range or No-Fly Zone"
    elif tier == "ONE_WAY_ONLY":
        plain = (
            f"[{trigger_box}] Going from A to B (~{dist} mi, ~{t_one} min) works one-way with {reserve_label}, "
            f"but there isn't enough battery for the return trip. Weather is {cond.lower()}.{rain_note}"
        )
        action = "HOLD_OR_REPLAN"
        headline = "One-Way Only — Return Battery Short"
    else:
        plain = (
            f"[{trigger_box}] Going from A to B and back (~{dist} mi each way, ~{t_one} min one-way / ~{t_rt} min round-trip) "
            f"is possible with {reserve_label}. Weather is {cond.lower()}.{rain_note}"
        )
        action = "CHECKLIST_PASS"
        headline = "Round-Trip Capable — Ready for Final Check"

    tech = (
        f"[{trigger_box} | {aircraft}] dist={dist} mi, t_1way={t_one} min, t_rt={t_rt} min, "
        f"batt_1way={batt_one}%, batt_rt={batt_rt}%, reserve={reserve:.0f}% "
        f"({'EMERGENCY_5PCT' if emergency_mode else 'DEFAULT_20PCT'}), tier={tier}, "
        f"wx={cond} ({weather.get('temperature_f')}°F, {weather.get('wind_speed_kt')} kt @ {weather.get('wind_from_deg')}°), "
        f"pad_clear={pad_clear}."
    )

    return {
        "available": False,
        "model": "deterministic-fallback",
        "trigger_box": trigger_box,
        "headline": headline,
        "plain_summary": plain,
        "technical_briefing": tech,
        "briefing": tech,
        "watchouts": watchouts[:3],
        "recommended_action": action,
    }