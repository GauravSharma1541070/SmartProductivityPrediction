"""
chatbot.py — AI Productivity Assistant Engine
==============================================
Context-aware, rule-based NLP chatbot that answers questions about:
  - Productivity scores & trends
  - LSTM sequence predictions
  - SHAP feature importance
  - Focus/distraction patterns
  - Personalized daily recommendations
No external API required — fully self-contained.
"""

import re
from datetime import datetime

# ── Intent patterns ──────────────────────────────────────────────────────────
INTENTS = [
    ("score",        r"score|predict|result|how (am|did) i do|rating"),
    ("lstm",         r"lstm|sequence|temporal|trend|pattern|time.series"),
    ("shap",         r"shap|explain|feature|importan|why|reason|factor"),
    ("focus",        r"focus|deep.work|concentrat|attention|session"),
    ("distraction",  r"distract|social.media|youtube|instagram|waste|scroll"),
    ("recommend",    r"recommend|suggest|tip|improve|advice|how (can|should) i|help me"),
    ("comparison",   r"compar|vs|versus|differ|model|random.forest|xgboost|svm"),
    ("greeting",     r"^(hi|hello|hey|good (morning|evening|afternoon)|what.?s up)"),
    ("thanks",       r"thank|great|awesome|good|nice|perfect|excellent"),
    ("ensemble",     r"ensemble|average|combined|overall|final"),
    ("interruption", r"interrupt|switch|multitask|notif"),
    ("idle",         r"idle|neutral|break|rest"),
    ("productivity", r"productiv|efficienc|output|performance"),
    ("reset",        r"reset|clear|start over|new session"),
]

def _match_intent(text: str) -> str:
    text = text.lower().strip()
    for intent, pattern in INTENTS:
        if re.search(pattern, text):
            return intent
    return "general"


def _fmt(val, unit=""):
    if isinstance(val, float):
        return f"{val:.1f}{unit}"
    return f"{val}{unit}"


# ══════════════════════════════════════════════════════════════════════════════
# Main Response Generator
# ══════════════════════════════════════════════════════════════════════════════
def get_response(
    user_msg: str,
    context: dict,          # populated once user uploads data
    chat_history: list,     # list of {"role", "content"} dicts
) -> str:
    """
    Generate a context-aware response based on intent and available analytics.

    context keys (all optional — chatbot degrades gracefully):
        predictions, lstm_result, features, shap_values,
        df_features, shap_feature_names
    """
    intent   = _match_intent(user_msg)
    has_data = bool(context)
    preds    = context.get("predictions", {})
    lstm     = context.get("lstm_result", {})
    feats    = context.get("features", {})
    shap_v   = context.get("shap_values")
    feat_names = context.get("shap_feature_names", [])

    # ── Greeting ─────────────────────────────────────────────────────────────
    if intent == "greeting":
        hour = datetime.now().hour
        greet = "Good morning" if hour < 12 else "Good evening" if hour >= 18 else "Good afternoon"
        if has_data:
            label = lstm.get("label", "Unknown")
            return (
                f"{greet}! 👋 Your data is loaded and analysed.\n\n"
                f"Your current productivity level is classified as **{label}** by the LSTM model "
                f"with an ensemble score of **{preds.get('Ensemble (Avg)', 0):.1f}/100**.\n\n"
                "Ask me anything — scores, LSTM trends, focus tips, or SHAP explanations!"
            )
        return (
            f"{greet}! 👋 I'm your **AI Productivity Coach**.\n\n"
            "Upload your StayFree Excel file to get started, then ask me:\n"
            "- 📊 *What is my productivity score?*\n"
            "- 🧠 *Explain the LSTM prediction*\n"
            "- 💡 *How can I improve my focus?*\n"
            "- 🔍 *What does SHAP say about my score?*"
        )

    # ── Thanks ────────────────────────────────────────────────────────────────
    if intent == "thanks":
        return "You're welcome! 😊 Keep pushing — consistent small improvements compound into big results. Ask me anything else!"

    # ── Reset ─────────────────────────────────────────────────────────────────
    if intent == "reset":
        return "Upload a new StayFree file using the uploader above to analyse a new session. I'll update all my context automatically! 🔄"

    # ── No data uploaded yet ──────────────────────────────────────────────────
    if not has_data:
        return (
            "📂 I don't have your session data yet.\n\n"
            "Please upload your **StayFree Excel export** using the file uploader above. "
            "Once processed, I can answer detailed questions about your productivity patterns, "
            "LSTM predictions, and give personalised recommendations!"
        )

    # ═══════════════════════════════════════════════════════════════════════
    # Data-aware responses
    # ═══════════════════════════════════════════════════════════════════════
    ensemble   = preds.get("Ensemble (Avg)", 0)
    rf_s       = preds.get("Random Forest", 0)
    xgb_s      = preds.get("XGBoost", 0)
    svm_s      = preds.get("SVM", 0)
    lstm_s     = preds.get("LSTM", 0)
    label      = lstm.get("label", "Unknown")
    trend      = lstm.get("trend", "➡️ Stable")
    conf       = lstm.get("confidence", 0) * 100
    probs      = lstm.get("probabilities", [0, 0, 0])
    focus_r    = feats.get("focus_ratio", 0) * 100
    dist_r     = feats.get("distraction_ratio", 0) * 100
    screen_t   = feats.get("total_screen_time", 0)
    prod_t     = feats.get("productive_time", 0)
    dist_t     = feats.get("distracting_time", 0)
    switches   = feats.get("app_switches_proxy", 0)
    focus_dur  = feats.get("longest_focus_session_proxy", 0)
    intr_rate  = feats.get("interruption_rate", 0) * 60

    # ── Score ─────────────────────────────────────────────────────────────────
    if intent == "score":
        emoji = "🟢" if ensemble > 75 else "🟡" if ensemble > 50 else "🔴"
        tier  = "Excellent" if ensemble > 75 else "Moderate" if ensemble > 50 else "Needs Improvement"
        return (
            f"{emoji} **Your Productivity Score: {ensemble:.1f}/100** — *{tier}*\n\n"
            f"| Model | Score |\n|-------|-------|\n"
            f"| 🌲 Random Forest | {rf_s:.1f}/100 |\n"
            f"| ⚡ XGBoost | {xgb_s:.1f}/100 |\n"
            f"| 🔷 SVM | {svm_s:.1f}/100 |\n"
            f"| 🧠 LSTM | {lstm_s:.1f}/100 |\n"
            f"| 🏆 **Ensemble** | **{ensemble:.1f}/100** |\n\n"
            f"The ensemble averages all four models for the most reliable estimate."
        )

    # ── LSTM ──────────────────────────────────────────────────────────────────
    if intent == "lstm":
        return (
            f"🧠 **LSTM Temporal Analysis**\n\n"
            f"The LSTM model analyses your **last 10 behavioural sessions** as a time sequence "
            f"to detect focus/distraction trends — something static models cannot do.\n\n"
            f"**Result:** {label} Productivity ({conf:.0f}% confidence)\n"
            f"**Trend:** {trend}\n\n"
            f"**Class Probabilities:**\n"
            f"- 🔴 Low: {probs[0]*100:.1f}%\n"
            f"- 🟡 Medium: {probs[1]*100:.1f}%\n"
            f"- 🟢 High: {probs[2]*100:.1f}%\n\n"
            f"The model uses a **Bidirectional LSTM + Attention** architecture with input shape "
            f"`(1, 10, 8)` — 10 time steps × 8 behavioural features."
        )

    # ── SHAP ─────────────────────────────────────────────────────────────────
    if intent == "shap":
        if shap_v is not None and len(feat_names) > 0:
            import numpy as np
            abs_vals = abs(shap_v[0]) if hasattr(shap_v, '__len__') else []
            if len(abs_vals) > 0:
                ranked = sorted(zip(feat_names, abs_vals), key=lambda x: x[1], reverse=True)
                top3 = ranked[:3]
                lines = "\n".join([f"  {i+1}. **{n}** (impact: {v:.3f})" for i,(n,v) in enumerate(top3)])
                return (
                    f"🔍 **SHAP Feature Importance (XGBoost)**\n\n"
                    f"SHAP explains *why* the model gave you this score.\n\n"
                    f"**Top 3 most impactful features:**\n{lines}\n\n"
                    f"Higher SHAP value = stronger influence on your productivity score. "
                    f"Focus on improving the top features for the biggest gain!"
                )
        return (
            "🔍 **SHAP Explainability**\n\n"
            "SHAP (SHapley Additive exPlanations) shows which behavioural features "
            "most influenced your XGBoost score.\n\n"
            "Key features tracked: `focus_ratio`, `distraction_ratio`, `app_switches_proxy`, "
            "`interruption_rate`, and `longest_focus_session_proxy`.\n\n"
            "Check the **SHAP chart** in the dashboard for the full visual breakdown."
        )

    # ── Focus ─────────────────────────────────────────────────────────────────
    if intent == "focus":
        status = "strong" if focus_r > 60 else "moderate" if focus_r > 40 else "low"
        tips = []
        if focus_dur < 30:
            tips.append(f"⏱️ Your longest focus block is only **{focus_dur:.0f} min** — try the **Pomodoro technique** (25 min focus + 5 min break)")
        if intr_rate > 5:
            tips.append(f"🔕 You're interrupted **{intr_rate:.0f}×/hour** — turn on Do-Not-Disturb during work blocks")
        tips.append("🎯 Schedule your hardest task in your first 90 minutes of the day (peak cognitive window)")
        tips.append("📵 Keep your phone face-down and use app blockers during focus sessions")
        return (
            f"🎯 **Focus Analysis**\n\n"
            f"Your focus ratio is **{focus_r:.0f}%** ({status}).\n"
            f"You spent **{prod_t:.0f} min** on productive apps out of **{screen_t:.0f} min** total.\n\n"
            f"**Improvement Tips:**\n" + "\n".join(f"- {t}" for t in tips)
        )

    # ── Distraction ───────────────────────────────────────────────────────────
    if intent == "distraction":
        severity = "high" if dist_r > 40 else "moderate" if dist_r > 20 else "low"
        return (
            f"📵 **Distraction Analysis**\n\n"
            f"You spent **{dist_t:.0f} min ({dist_r:.0f}%)** on distracting apps — {severity} distraction level.\n\n"
            f"**Strategies to reduce distractions:**\n"
            f"- 📱 Set **daily time limits** on social media apps (15–20 min max)\n"
            f"- 🔇 Use your phone's **Focus/DND mode** during work hours\n"
            f"- 🗑️ Delete or hide distracting apps from your home screen\n"
            f"- ⏰ Batch social media into **2 scheduled slots** per day (e.g., lunch & evening)\n"
            f"- 🎯 Replace scroll time with a **micro-productive habit** (reading, notes, planning)"
        )

    # ── Interruptions / App switching ─────────────────────────────────────────
    if intent == "interruption":
        return (
            f"🔀 **Multitasking & Interruption Analysis**\n\n"
            f"Estimated app switches: **{switches:.0f}**\n"
            f"Interruption rate: **{intr_rate:.1f}/hour**\n\n"
            f"Research shows each context switch costs **23 minutes** of recovery time.\n\n"
            f"**Reduce switching with:**\n"
            f"- 🗂️ Group similar tasks into time blocks (email → meetings → deep work)\n"
            f"- 📋 Use a single task list — work top-to-bottom without jumping\n"
            f"- 🚫 Close browser tabs unrelated to your current task\n"
            f"- ⏱️ Set a timer before switching apps — honour the commitment"
        )

    # ── Recommendations ───────────────────────────────────────────────────────
    if intent == "recommend":
        recs = []
        if focus_r < 50:
            recs.append(f"📈 Boost focus ratio from {focus_r:.0f}% → 60%+ by blocking distracting apps for 2 hrs/day")
        if dist_r > 30:
            recs.append(f"📵 Cut distracting app time ({dist_t:.0f} min) by 50% using screen time limits")
        if focus_dur < 30:
            recs.append(f"⏱️ Extend focus sessions from {focus_dur:.0f} min → 45 min using the Pomodoro method")
        if switches > 25:
            recs.append(f"🔀 Reduce {switches:.0f} app switches by batching tasks and single-tasking")
        if intr_rate > 4:
            recs.append(f"🔕 Lower {intr_rate:.0f} interruptions/hour with scheduled check-in times")
        recs.append("🌙 Maintain a consistent sleep schedule — it directly impacts next-day focus")
        recs.append("💧 Stay hydrated and take short movement breaks every 60 minutes")
        return (
            f"💡 **Personalised Recommendations** (based on your {screen_t:.0f}-min session)\n\n"
            + "\n".join(f"- {r}" for r in recs)
        )

    # ── Model comparison ──────────────────────────────────────────────────────
    if intent == "comparison":
        agreement = abs(rf_s - xgb_s) < 5 and abs(xgb_s - svm_s) < 5
        return (
            f"⚖️ **Model Comparison**\n\n"
            f"| Model | Score | Approach |\n|-------|-------|----------|\n"
            f"| Random Forest | {rf_s:.1f} | Ensemble of decision trees |\n"
            f"| XGBoost | {xgb_s:.1f} | Gradient boosting + regularisation |\n"
            f"| SVM | {svm_s:.1f} | Kernel-based hyperplane separation |\n"
            f"| LSTM | {lstm_s:.1f} | Temporal sequence learning (10 sessions) |\n\n"
            f"{'✅ All models broadly agree — high confidence result!' if agreement else '⚠️ Models diverge slightly — the ensemble average is most reliable.'}\n\n"
            f"**Key difference:** LSTM is the only model that uses *time-ordered* data to detect trends."
        )

    # ── Ensemble ──────────────────────────────────────────────────────────────
    if intent == "ensemble":
        return (
            f"🏆 **Ensemble Score: {ensemble:.1f}/100**\n\n"
            f"The ensemble averages all four model outputs:\n"
            f"({rf_s:.1f} + {xgb_s:.1f} + {svm_s:.1f} + {lstm_s:.1f}) ÷ 4 = **{ensemble:.1f}**\n\n"
            f"This reduces bias from any single model and provides the most robust estimate of your productivity."
        )

    # ── Idle / neutral time ───────────────────────────────────────────────────
    if intent == "idle":
        idle_t = feats.get("neutral_time", 0)
        return (
            f"😴 **Idle & Neutral Time: {idle_t:.0f} min**\n\n"
            f"Neutral time includes breaks, system apps, and unclassified usage.\n\n"
            f"Some idle time is healthy — 10–15 min breaks per 90 min of work improve cognition.\n"
            f"**If idle time is high:** Use it for micro-tasks like reviewing notes or planning your next task block."
        )

    # ── General productivity question ─────────────────────────────────────────
    if intent == "productivity":
        emoji = "🟢" if ensemble > 75 else "🟡" if ensemble > 50 else "🔴"
        return (
            f"{emoji} **Productivity Overview**\n\n"
            f"- **Ensemble Score:** {ensemble:.1f}/100\n"
            f"- **LSTM Classification:** {label} ({conf:.0f}% confidence)\n"
            f"- **Trend:** {trend}\n"
            f"- **Focus Ratio:** {focus_r:.0f}%\n"
            f"- **Distraction Ratio:** {dist_r:.0f}%\n"
            f"- **Session Length:** {screen_t:.0f} min\n\n"
            f"Ask me about any specific aspect — focus, distractions, LSTM, SHAP, or recommendations!"
        )

    # ── Fallback ──────────────────────────────────────────────────────────────
    suggestions = [
        "📊 *What is my productivity score?*",
        "🧠 *Explain the LSTM prediction*",
        "🔍 *What does SHAP tell me?*",
        "💡 *Give me recommendations*",
        "📵 *Analyse my distractions*",
        "🎯 *How can I improve focus?*",
        "⚖️ *Compare all four models*",
    ]
    return (
        f"I'm not sure I understood that — let me help with something specific! Try asking:\n\n"
        + "\n".join(f"- {s}" for s in suggestions)
    )
