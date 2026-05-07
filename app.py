"""
app.py — Smart Personal Productivity Coach (Streamlit UI)
=========================================================
Tabs:
  1. 📊 Dashboard   — session metrics, model predictions, pie chart, SHAP
  2. 🧠 LSTM        — sequence classification, probs, training history, pipeline
  3. 🔥 Burnout     — risk meter, fatigue signals, weekly trend, recovery recs
  4. 💡 Recommendations — LSTM insights + ensemble verdict
Sidebar: 🤖 AI Productivity Chatbot (always visible)
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap

from data_parser import process_stayfree_excel
from model_utils import train_models, predict_productivity
from lstm_model  import CLASS_NAMES, CLASS_COLORS, generate_lstm_recommendations
import io

@st.cache_data(show_spinner=False)
def cached_process_excel(file_bytes):
    return process_stayfree_excel(io.BytesIO(file_bytes))
from chatbot     import get_response
from burnout     import (compute_burnout_score, simulate_weekly_trend,
                         get_recovery_recommendations, RISK_LEVELS)
from calendar_heatmap import render_calendar_tab

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Smart Personal Productivity Coach",
    layout="wide",
    page_icon="📈",
)

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .lstm-card {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
        border: 1px solid #e94560; border-radius: 12px;
        padding: 1.4rem 1.8rem; margin-bottom: 1rem; color: #eaeaea;
    }
    .lstm-card h3 { color: #e94560; margin: 0 0 .5rem 0; }
    .lstm-badge {
        display: inline-block; padding: .35rem .85rem; border-radius: 20px;
        font-weight: 700; font-size: 1.05rem; letter-spacing: .5px;
    }
    .badge-Low    { background:#ff6b6b22; color:#ff6b6b; border:1px solid #ff6b6b; }
    .badge-Medium { background:#ffd93d22; color:#ffd93d; border:1px solid #ffd93d; }
    .badge-High   { background:#6bcb7722; color:#6bcb77; border:1px solid #6bcb77; }
    .metric-row { display:flex; gap:1.5rem; flex-wrap:wrap; margin-top:.7rem; }
    .metric-box { background:#ffffff0d; border-radius:8px; padding:.6rem 1rem; min-width:130px; }
    .metric-box .label { font-size:.75rem; color:#aaa; margin-bottom:.2rem; }
    .metric-box .value { font-size:1.25rem; font-weight:700; color:#fff; }
    /* Burnout */
    .burnout-meter-wrap { background:#111; border-radius:10px; height:18px; overflow:hidden; margin:.5rem 0 .3rem 0; }
    .burnout-meter-fill { height:18px; border-radius:10px; }
    .signal-chip { display:inline-block; padding:.25rem .7rem; border-radius:20px;
                   font-size:.78rem; margin:.2rem .15rem; font-weight:600; }
    .chip-ok   { background:#6bcb7722; color:#6bcb77; border:1px solid #6bcb77; }
    .chip-warn { background:#ffd93d22; color:#ffd93d; border:1px solid #ffd93d; }
    .chip-bad  { background:#ff6b6b22; color:#ff6b6b; border:1px solid #ff6b6b; }
    /* Chatbot */
    .chat-header {
        background: linear-gradient(90deg, #e94560, #0f3460);
        border-radius: 10px; padding: .7rem 1rem; color: #fff;
        font-weight: 700; font-size: 1rem; margin-bottom: .8rem;
        text-align: center; letter-spacing: .5px;
    }
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# Model Loading
# ══════════════════════════════════════════════════════════════════════════════
@st.cache_resource
def load_models():
    return train_models()


# ══════════════════════════════════════════════════════════════════════════════
# Sidebar Chatbot
# ══════════════════════════════════════════════════════════════════════════════
def _handle_chat(user_msg: str, context: dict):
    st.session_state.chat_history.append({"role": "user", "content": user_msg})
    reply = get_response(user_msg, context, st.session_state.chat_history)
    st.session_state.chat_history.append({"role": "assistant", "content": reply})


def render_chatbot(chat_context: dict):
    with st.sidebar:
        st.markdown('<div class="chat-header">🤖 AI Productivity Coach</div>',
                    unsafe_allow_html=True)
        st.caption("Ask me about scores, LSTM trends, SHAP, or focus tips.")

        if "chat_history" not in st.session_state:
            st.session_state.chat_history = [{"role": "assistant", "content": (
                "👋 Hi! I'm your **AI Productivity Coach**. "
                + ("Your data is loaded — ask me anything!"
                   if chat_context else "Upload your StayFree file to get started!")
            )}]

        chat_container = st.container(height=400)
        with chat_container:
            for msg in st.session_state.chat_history:
                with st.chat_message(msg["role"],
                                     avatar="🤖" if msg["role"] == "assistant" else "🧑"):
                    st.markdown(msg["content"])

        st.markdown("**Quick questions:**")
        quick_qs = [
            "What is my productivity score?",
            "Explain the LSTM prediction",
            "Give me focus recommendations",
            "What does SHAP tell me?",
            "Compare all four models",
        ]
        cols = st.columns(2)
        for i, q in enumerate(quick_qs):
            if cols[i % 2].button(q, key=f"quick_{i}", use_container_width=True):
                _handle_chat(q, chat_context)
                st.rerun()

        user_input = st.chat_input("Ask your productivity coach…")
        if user_input:
            _handle_chat(user_input, chat_context)
            st.rerun()

        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state.chat_history = []
            st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
# Header
# ══════════════════════════════════════════════════════════════════════════════
st.title("📈 Smart Personal Productivity Coach")
st.markdown("""
Welcome to the **Smart Personal Productivity Coach** based on ML & Behavior Analytics!
Upload your **StayFree** export file (Excel format) below to get your productivity score,
deep temporal analysis, burnout risk assessment, and personalised recommendations.
""")

with st.spinner("🧠 Training ML + LSTM models on behavioural data…"):
    models = load_models()

st.success("✅ All models ready (Random Forest · XGBoost · SVM · LSTM)")

# ── File Upload ───────────────────────────────────────────────────────────────
uploaded_file = st.file_uploader(
    "Upload Smartphone Usage Log (Excel / CSV)",
    type=['xlsx', 'xls', 'csv'],
)

# ══════════════════════════════════════════════════════════════════════════════
# Main Analysis Flow
# ══════════════════════════════════════════════════════════════════════════════
if uploaded_file is not None:
    try:
        if uploaded_file.name.endswith('.csv'):
            st.error("Please upload the Excel file (.xlsx) as generated by StayFree.")
        else:
            with st.spinner("🔍 Analysing your behavioural patterns…"):
                df_clean, features = cached_process_excel(uploaded_file.getvalue())

            st.success("✅ File processed successfully!")

            # ── Run all models ────────────────────────────────────────────────
            with st.spinner("🤖 Running all models…"):
                predictions, lstm_result, shap_values, df_features, explainer = \
                    predict_productivity(models, features)

            # ── Burnout computation ───────────────────────────────────────────
            burnout_result = compute_burnout_score(features)
            weekly_df      = simulate_weekly_trend(
                burnout_result["burnout_score"], burnout_result["mental_energy"]
            )
            recovery_recs  = get_recovery_recommendations(burnout_result, features)

            ensemble_score  = predictions['Ensemble (Avg)']
            lstm_history    = models[7]
            lstm_prep_info  = models[8]

            # ── TABS ──────────────────────────────────────────────────────────
            tab1, tab2, tab3, tab4, tab5 = st.tabs([
                "📊 Dashboard",
                "🧠 LSTM Analysis",
                "🔥 Burnout Detection",
                "💡 Recommendations",
                "📅 Calendar Heatmap",
            ])

            # ─────────────────────────────────────────────────────────────────
            # TAB 1 — DASHBOARD
            # ─────────────────────────────────────────────────────────────────
            with tab1:
                st.subheader("📊 Session Overview")
                c1, c2, c3 = st.columns(3)
                c1.metric("Total Screen Time",  f"{features['total_screen_time']:.0f} mins")
                c2.metric("Productive Time",    f"{features['productive_time']:.0f} mins",
                          f"{features['focus_ratio']*100:.1f}% Focus")
                c3.metric("Distracting Time",   f"{features['distracting_time']:.0f} mins",
                          f"-{features['distraction_ratio']*100:.1f}%")

                st.markdown("<br>", unsafe_allow_html=True)
                c4, c5, c6 = st.columns(3)
                c4.metric("Avg Focus Session",  f"{features['longest_focus_session_proxy']:.0f} mins")
                c5.metric("Interruption Rate",  f"{features['interruption_rate']*60:.1f} / hr")
                c6.metric("Apps (Prod / Dist)", f"{features['productive_app_count']} / {features['distracting_app_count']}")

                st.divider()
                st.subheader("📊 Model Predictions")
                p1, p2, p3, p4, p5 = st.columns(5)
                p1.metric("🌲 Random Forest", f"{predictions['Random Forest']:.1f} / 100")
                p2.metric("⚡ XGBoost",       f"{predictions['XGBoost']:.1f} / 100")
                p3.metric("🔷 SVM",           f"{predictions['SVM']:.1f} / 100")
                p4.metric("🧠 LSTM",          f"{predictions['LSTM']:.1f} / 100")
                p5.metric("🏆 Ensemble",      f"{ensemble_score:.1f} / 100")
                st.progress(min(int(max(ensemble_score, 0)), 100))

                st.divider()
                r1, r2 = st.columns(2)
                with r1:
                    st.subheader("📱 App Categorisation")
                    cat_sums = df_clean.groupby('Category')['Duration_Minutes'].sum()
                    fig_pie, ax_pie = plt.subplots(figsize=(6, 4))
                    ax_pie.pie(cat_sums, labels=cat_sums.index, autopct='%1.1f%%',
                               startangle=90, colors=['#ff9999', '#66b3ff', '#99ff99'])
                    ax_pie.axis('equal')
                    st.pyplot(fig_pie)
                    with st.expander("View Detailed App Usage"):
                        st.dataframe(df_clean[['App', 'Category', 'Duration_Minutes']]
                                     .sort_values('Duration_Minutes', ascending=False))
                with r2:
                    st.subheader("🔍 Explainable AI (SHAP)")
                    st.markdown("*Why* XGBoost gave you this score:")
                    fig_shap, _ = plt.subplots(figsize=(6, 4))
                    shap.summary_plot(shap_values, df_features, plot_type="bar", show=False)
                    st.pyplot(fig_shap)

            # ─────────────────────────────────────────────────────────────────
            # TAB 2 — LSTM ANALYSIS
            # ─────────────────────────────────────────────────────────────────
            with tab2:
                st.subheader("🧠 LSTM Deep Temporal Analysis")
                st.markdown("Analyses sequences of **10 sessions** — captures temporal patterns static ML cannot.")

                label     = lstm_result["label"]
                badge_cls = f"badge-{label}"
                st.markdown(f"""
<div class="lstm-card">
  <h3>Sequence Classification Result</h3>
  <span class="lstm-badge {badge_cls}">{label} Productivity</span>
  <div class="metric-row">
    <div class="metric-box"><div class="label">LSTM Score</div>
      <div class="value">{lstm_result['score']:.1f} / 100</div></div>
    <div class="metric-box"><div class="label">Confidence</div>
      <div class="value">{lstm_result['confidence']*100:.1f}%</div></div>
    <div class="metric-box"><div class="label">Trend</div>
      <div class="value">{lstm_result['trend']}</div></div>
    <div class="metric-box"><div class="label">Window</div>
      <div class="value">10 Sessions</div></div>
  </div>
</div>
""", unsafe_allow_html=True)

                probs = lstm_result["probabilities"]
                with st.expander("📊 Class Probability Breakdown"):
                    fig_l, ax_l = plt.subplots(figsize=(6, 2.5))
                    bars = ax_l.barh(CLASS_NAMES, probs,
                                     color=[CLASS_COLORS[c] for c in CLASS_NAMES], height=0.5)
                    ax_l.set_xlim(0, 1); ax_l.set_xlabel("Probability")
                    ax_l.set_title("LSTM Softmax — Class Probabilities")
                    for bar, val in zip(bars, probs):
                        ax_l.text(val + 0.01, bar.get_y() + bar.get_height() / 2,
                                  f"{val*100:.1f}%", va='center', fontsize=10, fontweight='bold', color='white')
                    ax_l.set_facecolor("#0e1117"); fig_l.patch.set_facecolor("#0e1117")
                    ax_l.tick_params(colors='white'); ax_l.xaxis.label.set_color('white')
                    ax_l.title.set_color('white'); ax_l.spines[:].set_color('#444')
                    st.pyplot(fig_l)

                with st.expander("📈 Training History"):
                    fig_h, (ax_h1, ax_h2) = plt.subplots(1, 2, figsize=(10, 3))
                    ax_h1.plot(lstm_history["train_loss"], label="Train Loss", color="#e94560")
                    ax_h1.plot(lstm_history["val_loss"],   label="Val Loss",   color="#f5a623")
                    ax_h1.set_title("Loss Curves"); ax_h1.legend(facecolor='#0e1117', edgecolor='#444', labelcolor='white'); ax_h1.set_xlabel("Epoch")
                    ax_h2.plot([v * 100 for v in lstm_history["val_acc"]],
                               label="Val Accuracy (%)", color="#6bcb77")
                    ax_h2.set_title("Validation Accuracy"); ax_h2.legend(facecolor='#0e1117', edgecolor='#444', labelcolor='white'); ax_h2.set_xlabel("Epoch")
                    for ax in (ax_h1, ax_h2):
                        ax.set_facecolor("#0e1117"); ax.tick_params(colors='white')
                        ax.xaxis.label.set_color('white'); ax.title.set_color('white')
                        ax.spines[:].set_color('#444')
                    fig_h.patch.set_facecolor("#0e1117"); st.pyplot(fig_h)

                with st.expander("🔧 Data Preprocessing Pipeline"):
                    st.markdown("""
| Step | Operation | Detail |
|------|-----------|--------|
| 1 | **Clean Missing Values** | Forward-fill + median imputation |
| 2 | **Normalize Features** | MinMaxScaler → [0, 1] |
| 3 | **Encode Categories** | One-hot: Productive / Distracting / Neutral |
| 4 | **Temporal Features** | hour_sin, hour_cos, day_of_week, is_weekend |
| 5 | **Rolling Windows** | Sliding window size=10, stride=1 |
| 6 | **3D Tensor** | Shape: (samples, time_steps=10, features=8) |
""")
                    t1, t2, t3, t4 = st.columns(4)
                    t1.metric("Tensor Shape", lstm_prep_info["tensor_shape"])
                    t2.metric("Sessions",  f"{lstm_prep_info['total_sessions']:,}")
                    t3.metric("Sequences", f"{lstm_prep_info['sequence_count']:,}")
                    t4.metric("Features",  lstm_prep_info["num_features"])
                    dl = lstm_prep_info["label_dist"]
                    d1, d2, d3 = st.columns(3)
                    d1.metric("🔴 Low",    dl.get("Low",    0))
                    d2.metric("🟡 Medium", dl.get("Medium", 0))
                    d3.metric("🟢 High",   dl.get("High",   0))

            # ─────────────────────────────────────────────────────────────────
            # TAB 3 — BURNOUT DETECTION
            # ─────────────────────────────────────────────────────────────────
            with tab3:
                st.subheader("🔥 AI Burnout Detection System")
                st.markdown("Analyses **6 behavioural signals** to classify mental fatigue and generate recovery guidance.")

                risk    = burnout_result["risk_info"]
                bscore  = burnout_result["burnout_score"]
                menergy = burnout_result["mental_energy"]
                bd      = burnout_result["breakdown"]

                # Alert banner
                if burnout_result["risk_level"] == 2:
                    st.error("🚨 **SEVERE BURNOUT RISK DETECTED** — Immediate action recommended!")
                elif burnout_result["risk_level"] == 1:
                    st.warning("⚠️ **Moderate Burnout Risk** — Implement recovery habits now.")
                else:
                    st.success("✅ **Healthy Mental State** — Keep maintaining your balanced routine!")

                # Key metrics
                bm1, bm2, bm3 = st.columns(3)
                bm1.metric("🔥 Burnout Score", f"{bscore:.0f} / 100")
                bm2.metric("⚡ Mental Energy", f"{menergy:.0f} / 100")
                bm3.metric("🏷️ Risk Level",    risk["label"])

                # Risk meter
                st.markdown(f"""
<div class="burnout-meter-wrap">
  <div class="burnout-meter-fill" style="width:{bscore}%;background:{risk['color']};"></div>
</div>
<p style="color:#aaa;font-size:.8rem;text-align:right;margin-top:-4px;">
  Burnout Risk Meter — {bscore:.0f}%
</p>
""", unsafe_allow_html=True)

                # Fatigue signal chips
                st.markdown("**🧠 Fatigue Signal Breakdown:**")
                chips = ""
                for signal, val in bd.items():
                    max_w = 20 if "Screen" in signal or "Focus" in signal else 15
                    pct   = (val / max_w) * 100
                    cls   = "chip-ok" if pct < 40 else "chip-warn" if pct < 75 else "chip-bad"
                    chips += f'<span class="signal-chip {cls}">{signal}: {val:.1f}</span>'
                st.markdown(chips, unsafe_allow_html=True)

                st.divider()

                # Weekly trend chart
                st.subheader("📈 Weekly Mental Energy Trend")
                fig_w, ax_w = plt.subplots(figsize=(9, 3.5))
                ax_w.fill_between(weekly_df["Day"], weekly_df["Mental Energy"],
                                  alpha=0.25, color="#6bcb77")
                ax_w.plot(weekly_df["Day"], weekly_df["Mental Energy"],
                          color="#6bcb77", linewidth=2.5, marker="o", label="Mental Energy")
                ax_w.fill_between(weekly_df["Day"], weekly_df["Burnout Score"],
                                  alpha=0.2, color="#ff6b6b")
                ax_w.plot(weekly_df["Day"], weekly_df["Burnout Score"],
                          color="#ff6b6b", linewidth=2.5, marker="s",
                          linestyle="--", label="Burnout Score")
                ax_w.axhline(65, color="#ffd93d", linestyle=":", linewidth=1.2,
                             label="Risk Threshold (65)")
                ax_w.set_ylim(0, 100); ax_w.set_ylabel("Score (0-100)")
                ax_w.set_title("7-Day Burnout vs Mental Energy Trend")
                ax_w.legend(loc="upper right", facecolor='#0e1117', edgecolor='#444', labelcolor='white')
                ax_w.set_facecolor("#0e1117"); fig_w.patch.set_facecolor("#0e1117")
                ax_w.tick_params(colors="white"); ax_w.yaxis.label.set_color("white")
                ax_w.title.set_color("white"); ax_w.spines[:].set_color("#444")
                for lt in ax_w.get_xticklabels(): lt.set_color("white")
                st.pyplot(fig_w)

                st.divider()

                # Recovery recommendations
                st.subheader("🌿 Recovery Recommendations")
                if recovery_recs["immediate"]:
                    st.markdown("##### 🚨 Immediate Actions")
                    for r in recovery_recs["immediate"]:
                        st.markdown(f"- {r}")
                if recovery_recs["daily"]:
                    st.markdown("##### 📅 Daily Habits to Build")
                    for r in recovery_recs["daily"]:
                        st.markdown(f"- {r}")
                st.markdown("##### 🌱 Long-Term Lifestyle Changes")
                for r in recovery_recs["lifestyle"]:
                    st.markdown(f"- {r}")

            # ─────────────────────────────────────────────────────────────────
            # TAB 5 — CALENDAR HEATMAP
            # ─────────────────────────────────────────────────────────────────
            with tab5:
                render_calendar_tab()

            # ─────────────────────────────────────────────────────────────────
            # TAB 4 — RECOMMENDATIONS
            # ─────────────────────────────────────────────────────────────────
            with tab4:
                st.subheader("💡 Personalised Recommendations")

                lstm_recs = generate_lstm_recommendations(lstm_result, features)
                st.markdown("#### 🧠 LSTM Temporal Insights")
                for rec in lstm_recs:
                    st.markdown(f"- {rec}")

                st.markdown("#### 📊 Overall Ensemble Verdict")
                score = predictions['Ensemble (Avg)']
                if score > 75:
                    st.success("Excellent productivity trend! Maintain your focused sessions and minimal app switching.")
                elif score > 50:
                    st.info("Stable productivity — reduce distracting apps and build longer focus streaks.")
                else:
                    st.warning("Declining trend detected. Set daily app limits and schedule deep-work blocks.")

            # ── Chatbot context ───────────────────────────────────────────────
            chat_context = {
                "predictions":        predictions,
                "lstm_result":        lstm_result,
                "features":           features,
                "shap_values":        shap_values,
                "df_features":        df_features,
                "shap_feature_names": list(df_features.columns),
            }
            render_chatbot(chat_context)

    except Exception as e:
        st.error(
            f"Error processing the file. Please ensure it matches StayFree format.\n\n"
            f"**Error:** {str(e)}"
        )
        import traceback
        with st.expander("🔧 Debug Traceback"):
            st.code(traceback.format_exc())
        render_chatbot({})

else:
    render_chatbot({})
    st.info("Awaiting file upload. Please upload an Excel export from your digital wellbeing app.")
    st.markdown("""
    ### About This Tool
    Based on the research **"Smart Personal Productivity Coach using ML & Behavior Analytics"**:

    | Model | Type | Key Capability |
    |-------|------|----------------|
    | **Random Forest** | Ensemble / Trees | Classifies productivity from structured features |
    | **XGBoost** | Gradient Boosting | High-accuracy scoring with feature importance |
    | **SVM** | Kernel Method | Optimal hyperplane for productivity scoring |
    | **LSTM** ⭐ | Deep Learning / RNN | **Temporal sequence analysis** — 10-session patterns |
    | **Ensemble** | Combined | Averages all four models for robust prediction |

    > **LSTM is the only model that learns from time-ordered behavioural sequences.**

    ---
    🤖 *The AI Productivity Coach in the sidebar is ready — ask it anything!*
    """)
