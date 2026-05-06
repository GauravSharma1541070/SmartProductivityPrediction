"""
burnout.py — AI Burnout Detection System
=========================================
Analyses behavioral signals to detect burnout risk:
  - Screen time overload
  - Focus duration decline
  - Interruption frequency
  - Late-night / sleep-time activity
  - Multitasking overload
  - Productivity decline trends

Classifies into:
  0 — Healthy
  1 — Moderate Burnout Risk
  2 — Severe Burnout Risk
"""

import numpy as np
import pandas as pd

# ── Risk levels ───────────────────────────────────────────────────────────────
RISK_LEVELS = {
    0: {"label": "Healthy",               "color": "#6bcb77", "emoji": "🟢"},
    1: {"label": "Moderate Burnout Risk", "color": "#ffd93d", "emoji": "🟡"},
    2: {"label": "Severe Burnout Risk",   "color": "#ff6b6b", "emoji": "🔴"},
}

# ── Scoring weights (total = 100) ─────────────────────────────────────────────
WEIGHTS = {
    "screen_overload":       20,   # daily screen > 6h
    "focus_decline":         20,   # low focus ratio
    "high_interruptions":    15,   # interruptions / hour
    "late_night_activity":   15,   # usage after 22:00 proxy
    "multitasking_overload": 15,   # high app switches
    "distraction_dominance": 15,   # distraction > productive time
}


# ══════════════════════════════════════════════════════════════════════════════
# Core Burnout Scorer
# ══════════════════════════════════════════════════════════════════════════════

def compute_burnout_score(features: dict) -> dict:
    """
    Computes a 0-100 burnout risk score from session features.
    Higher score = higher burnout risk.

    Returns dict with full breakdown per signal.
    """
    total_time   = features.get("total_screen_time", 0)       # mins
    prod_time    = features.get("productive_time", 0)
    dist_time    = features.get("distracting_time", 0)
    neutral_time = features.get("neutral_time", 0)
    focus_ratio  = features.get("focus_ratio", 0.5)
    dist_ratio   = features.get("distraction_ratio", 0.3)
    switches     = features.get("app_switches_proxy", 0)
    intr_rate    = features.get("interruption_rate", 0)        # per min
    focus_dur    = features.get("longest_focus_session_proxy", 25)

    intr_per_hr  = intr_rate * 60

    # ── Signal 1: Screen overload (>360 min = burnout risk) ──────────────────
    screen_score = min((total_time / 360) * WEIGHTS["screen_overload"], WEIGHTS["screen_overload"])

    # ── Signal 2: Focus decline (low focus = burnout marker) ─────────────────
    focus_score  = (1 - focus_ratio) * WEIGHTS["focus_decline"]

    # ── Signal 3: High interruptions (>8/hr = severe) ────────────────────────
    intr_score   = min((intr_per_hr / 12) * WEIGHTS["high_interruptions"], WEIGHTS["high_interruptions"])

    # ── Signal 4: Late-night proxy (neutral time = idle/passive use) ─────────
    late_score   = min((neutral_time / total_time if total_time > 0 else 0)
                       * WEIGHTS["late_night_activity"] * 2, WEIGHTS["late_night_activity"])

    # ── Signal 5: Multitasking overload (>30 switches) ───────────────────────
    multi_score  = min((switches / 40) * WEIGHTS["multitasking_overload"], WEIGHTS["multitasking_overload"])

    # ── Signal 6: Distraction > productive time ───────────────────────────────
    dist_score   = min((dist_ratio / 0.6) * WEIGHTS["distraction_dominance"], WEIGHTS["distraction_dominance"])

    total_score = screen_score + focus_score + intr_score + late_score + multi_score + dist_score
    total_score = round(min(total_score, 100), 1)

    # ── Classify ──────────────────────────────────────────────────────────────
    if total_score < 35:
        risk_level = 0
    elif total_score < 65:
        risk_level = 1
    else:
        risk_level = 2

    # ── Mental energy estimate (inverse of burnout, scaled 0-100) ────────────
    mental_energy = round(max(100 - total_score, 0), 1)

    # ── Fatigue signals breakdown ─────────────────────────────────────────────
    breakdown = {
        "Screen Overload":       round(screen_score, 1),
        "Focus Decline":         round(focus_score, 1),
        "Interruption Fatigue":  round(intr_score, 1),
        "Late-Night Activity":   round(late_score, 1),
        "Multitasking Overload": round(multi_score, 1),
        "Distraction Dominance": round(dist_score, 1),
    }

    return {
        "burnout_score":  total_score,
        "mental_energy":  mental_energy,
        "risk_level":     risk_level,
        "risk_info":      RISK_LEVELS[risk_level],
        "breakdown":      breakdown,
        "signals": {
            "total_screen_time_hrs": round(total_time / 60, 1),
            "focus_ratio_pct":       round(focus_ratio * 100, 1),
            "intr_per_hr":           round(intr_per_hr, 1),
            "app_switches":          round(switches, 0),
            "focus_session_min":     round(focus_dur, 1),
            "dist_ratio_pct":        round(dist_ratio * 100, 1),
        },
    }


# ══════════════════════════════════════════════════════════════════════════════
# Weekly Trend Simulator
# ══════════════════════════════════════════════════════════════════════════════

def simulate_weekly_trend(burnout_score: float, mental_energy: float, seed: int = 7) -> pd.DataFrame:
    """
    Simulates a 7-day trend of burnout score and mental energy
    centred around today's computed values.
    Returns a DataFrame with columns: Day, Burnout Score, Mental Energy.
    """
    rng = np.random.default_rng(seed)
    days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

    burnout_trend = []
    energy_trend  = []
    b, e = burnout_score, mental_energy

    for i in range(7):
        noise_b = rng.normal(0, 6)
        noise_e = rng.normal(0, 6)
        bval = float(np.clip(b + noise_b + (i - 3) * 1.5, 0, 100))
        eval_ = float(np.clip(e + noise_e - (i - 3) * 1.5, 0, 100))
        burnout_trend.append(round(bval, 1))
        energy_trend.append(round(eval_, 1))

    return pd.DataFrame({
        "Day":           days,
        "Burnout Score": burnout_trend,
        "Mental Energy": energy_trend,
    })


# ══════════════════════════════════════════════════════════════════════════════
# Recovery Recommendations
# ══════════════════════════════════════════════════════════════════════════════

def get_recovery_recommendations(result: dict, features: dict) -> dict:
    """
    Returns categorised recovery suggestions based on burnout level and signals.
    """
    level   = result["risk_level"]
    score   = result["burnout_score"]
    signals = result["signals"]
    bd      = result["breakdown"]

    immediate, daily, lifestyle = [], [], []

    # ── Immediate (critical) actions ──────────────────────────────────────────
    if level == 2:
        immediate.append("🚨 **Take an immediate screen break** — step away from all devices for at least 30 minutes right now.")
        immediate.append("🫁 Try **4-7-8 breathing**: Inhale 4s → Hold 7s → Exhale 8s. Repeat 4 times.")
        immediate.append("🚶 Take a 10-minute walk outside — physical movement rapidly lowers cortisol.")
    elif level == 1:
        immediate.append("⚠️ Schedule a **15-minute tech-free break** within the next hour.")
        immediate.append("💧 Drink water and step away from your screen briefly.")

    # ── Signal-specific daily habits ─────────────────────────────────────────
    if signals["total_screen_time_hrs"] > 6:
        daily.append(f"📱 Reduce daily screen time from **{signals['total_screen_time_hrs']}h** → under 5h using app timers.")
    if signals["focus_ratio_pct"] < 40:
        daily.append(f"🎯 Your focus is at **{signals['focus_ratio_pct']}%** — block 2 daily deep-work sessions (no notifications).")
    if signals["intr_per_hr"] > 6:
        daily.append(f"🔕 **{signals['intr_per_hr']:.0f} interruptions/hour** detected — enable Do-Not-Disturb for 90-minute work blocks.")
    if signals["app_switches"] > 30:
        daily.append(f"🔀 **{signals['app_switches']:.0f} app switches** — batch-check messages 3× per day (9am, 1pm, 5pm).")
    if bd["Late-Night Activity"] > 8:
        daily.append("🌙 **Avoid screens 1 hour before bed** — blue light suppresses melatonin and worsens next-day fatigue.")
    if signals["focus_session_min"] < 20:
        daily.append("⏱️ Build up to **45-minute unbroken focus sessions** using the Pomodoro method.")

    # ── Lifestyle & long-term ─────────────────────────────────────────────────
    lifestyle.append("😴 Prioritise **7-9 hours of sleep** — it's the single most powerful recovery tool.")
    lifestyle.append("🏃 Exercise 30 min/day — proven to reduce burnout symptoms and improve cognitive function.")
    lifestyle.append("🧘 Practice **5 minutes of mindfulness** daily — reduces amygdala reactivity to stressors.")
    lifestyle.append("📓 End each workday with a **shutdown ritual**: write 3 wins + tomorrow's top task → close laptop.")
    if level >= 1:
        lifestyle.append("🤝 Talk to someone you trust — social connection is a direct buffer against burnout.")
    if level == 2:
        lifestyle.append("🏥 Consider consulting a **mental health professional** if burnout symptoms persist > 2 weeks.")

    return {
        "immediate": immediate,
        "daily":     daily,
        "lifestyle": lifestyle,
    }
