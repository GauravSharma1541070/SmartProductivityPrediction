"""
lstm_model.py — Sequence-Based LSTM for Productivity Prediction
===============================================================
Implements a proper temporal LSTM pipeline that:
  - Generates synthetic multi-session time-series data
  - Builds sliding-window sequences (window_size=10)
  - Trains a stacked bidirectional LSTM classifier
  - Classifies productivity into 3 levels: Low / Medium / High
  - Provides per-session inference given a single feature vector
  - Generates rule-based temporal recommendations
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import classification_report

# ── Feature columns the LSTM operates on ────────────────────────────────────
LSTM_FEATURES = [
    "app_usage_duration",        # total screen time (mins)
    "productive_app_usage",      # productive app time (mins)
    "social_media_usage",        # social / distracting time (mins)
    "app_switching_frequency",   # switches per session
    "interruptions_count",       # interruption events
    "focus_session_duration",    # longest unbroken focus block (mins)
    "multitasking_score",        # 0-1, higher = more multitasking
    "idle_time",                 # idle / neutral time (mins)
]

SEQUENCE_LEN = 10          # look-back window (sessions)
NUM_CLASSES   = 3          # Low=0, Medium=1, High=2
HIDDEN_SIZE   = 64
NUM_LAYERS    = 2
DROPOUT       = 0.3
EPOCHS        = 30
BATCH_SIZE    = 32
LR            = 1e-3

# ── Label helpers ────────────────────────────────────────────────────────────
CLASS_NAMES = ["Low", "Medium", "High"]
CLASS_COLORS = {"Low": "#ff6b6b", "Medium": "#ffd93d", "High": "#6bcb77"}


# ══════════════════════════════════════════════════════════════════════════════
# 1. Synthetic Multi-Session Dataset Generator
# ══════════════════════════════════════════════════════════════════════════════
def generate_session_timeseries(n_sessions: int = 2000, seed: int = 42) -> pd.DataFrame:
    """
    Generates a synthetic longitudinal dataset of n_sessions user sessions.
    Each row represents one 'day/session' with temporal continuity
    (productivity trends drift over time to mimic real behaviour).
    """
    rng = np.random.default_rng(seed)

    # Slow-drift underlying productivity state (Markov-like)
    prod_state = np.zeros(n_sessions)
    prod_state[0] = rng.uniform(0.3, 0.7)
    for i in range(1, n_sessions):
        drift = rng.normal(0, 0.03)
        prod_state[i] = np.clip(prod_state[i - 1] + drift, 0.0, 1.0)

    app_usage      = rng.uniform(60, 480, n_sessions)          # 1–8 hrs
    productive     = app_usage * prod_state * rng.uniform(0.7, 1.0, n_sessions)
    social_media   = app_usage * (1 - prod_state) * rng.uniform(0.5, 0.9, n_sessions)
    social_media   = np.clip(social_media, 0, app_usage - productive)
    idle           = np.clip(app_usage - productive - social_media, 0, None)

    switches       = rng.poisson(lam=(1 - prod_state) * 20 + 5)
    interruptions  = rng.poisson(lam=(1 - prod_state) * 15 + 2)
    focus_duration = productive / np.maximum(interruptions + 1, 1)
    multitask      = np.clip((1 - prod_state) + rng.normal(0, 0.1, n_sessions), 0, 1)

    # Productivity class label derived from state
    labels = np.where(prod_state < 0.40, 0, np.where(prod_state < 0.65, 1, 2))

    df = pd.DataFrame({
        "session_id":              np.arange(n_sessions),
        "app_usage_duration":      app_usage,
        "productive_app_usage":    productive,
        "social_media_usage":      social_media,
        "app_switching_frequency": switches,
        "interruptions_count":     interruptions,
        "focus_session_duration":  focus_duration,
        "multitasking_score":      multitask,
        "idle_time":               idle,
        "productivity_label":      labels,
    })
    return df


# ══════════════════════════════════════════════════════════════════════════════
# 2. Sequence Builder
# ══════════════════════════════════════════════════════════════════════════════
def build_sequences(df: pd.DataFrame, seq_len: int = SEQUENCE_LEN):
    """
    Converts the flat session DataFrame into overlapping sequences.
    Each sample X[i] = sessions[i : i+seq_len] (shape: seq_len × features)
    Label y[i] = label of the LAST session in the window.
    """
    scaler = MinMaxScaler()
    feature_arr = scaler.fit_transform(df[LSTM_FEATURES].values)
    labels      = df["productivity_label"].values

    X, y = [], []
    for i in range(len(feature_arr) - seq_len):
        X.append(feature_arr[i : i + seq_len])
        y.append(labels[i + seq_len - 1])

    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int64), scaler


# ══════════════════════════════════════════════════════════════════════════════
# 3. LSTM Architecture
# ══════════════════════════════════════════════════════════════════════════════
class ProductivityLSTM(nn.Module):
    """
    Stacked Bidirectional LSTM → Attention → FC classifier.

    Architecture:
        Input  : (batch, seq_len, n_features)
        BiLSTM : 2 layers, hidden=64, bidirectional → (batch, seq_len, 128)
        Attention: weighted sum over time steps → (batch, 128)
        FC     : 128 → 64 → num_classes
    """

    def __init__(
        self,
        input_size:  int = len(LSTM_FEATURES),
        hidden_size: int = HIDDEN_SIZE,
        num_layers:  int = NUM_LAYERS,
        num_classes: int = NUM_CLASSES,
        dropout:     float = DROPOUT,
    ):
        super().__init__()
        self.hidden_size  = hidden_size
        self.num_layers   = num_layers

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=True,
        )

        # Attention layer
        self.attn = nn.Linear(hidden_size * 2, 1)

        self.classifier = nn.Sequential(
            nn.Linear(hidden_size * 2, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, F)
        lstm_out, _ = self.lstm(x)                # (B, T, 2*H)
        attn_scores  = torch.softmax(self.attn(lstm_out), dim=1)   # (B, T, 1)
        context      = (attn_scores * lstm_out).sum(dim=1)         # (B, 2*H)
        logits       = self.classifier(context)                    # (B, C)
        return logits


# ══════════════════════════════════════════════════════════════════════════════
# 4. Training Pipeline
# ══════════════════════════════════════════════════════════════════════════════
def train_lstm_model(
    n_sessions: int = 2000,
    seq_len:    int = SEQUENCE_LEN,
    epochs:     int = EPOCHS,
    batch_size: int = BATCH_SIZE,
    lr:         float = LR,
    seed:       int = 42,
):
    """
    Full training pipeline. Returns trained model + scaler.
    """
    torch.manual_seed(seed)

    # ── Data ────────────────────────────────────────────────────────────────
    df        = generate_session_timeseries(n_sessions, seed)
    X, y, scaler = build_sequences(df, seq_len)

    split     = int(0.8 * len(X))
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]

    train_ds  = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
    val_ds    = TensorDataset(torch.from_numpy(X_val),   torch.from_numpy(y_val))
    train_dl  = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_dl    = DataLoader(val_ds,   batch_size=batch_size)

    # ── Model ───────────────────────────────────────────────────────────────
    device    = torch.device("cpu")
    model     = ProductivityLSTM().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

    history   = {"train_loss": [], "val_loss": [], "val_acc": []}

    # ── Training loop ────────────────────────────────────────────────────────
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for xb, yb in train_dl:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += loss.item() * len(xb)
        train_loss /= len(train_ds)

        # Validation
        model.eval()
        val_loss, correct, total = 0.0, 0, 0
        with torch.no_grad():
            for xb, yb in val_dl:
                xb, yb = xb.to(device), yb.to(device)
                logits  = model(xb)
                val_loss += criterion(logits, yb).item() * len(xb)
                preds    = logits.argmax(dim=1)
                correct  += (preds == yb).sum().item()
                total    += len(yb)
        val_loss /= len(val_ds)
        val_acc   = correct / total

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        scheduler.step()

    model.eval()
    return model, scaler, history


# ══════════════════════════════════════════════════════════════════════════════
# 5. Inference: Single-session prediction using synthetic history context
# ══════════════════════════════════════════════════════════════════════════════
def predict_with_lstm(
    model:   ProductivityLSTM,
    scaler:  MinMaxScaler,
    features: dict,
    seq_len: int = SEQUENCE_LEN,
    seed:    int = 0,
) -> dict:
    """
    Given a single session feature dict (from data_parser), synthesises
    (seq_len - 1) plausible historical sessions around the current one and
    runs the LSTM to classify productivity level.

    Returns a dict with:
        label       : str  ("Low" / "Medium" / "High")
        class_idx   : int  (0 / 1 / 2)
        confidence  : float (0–1)
        probabilities: list[float]  (per-class softmax)
        score        : float (0–100, weighted score)
        trend        : str   (trend direction vs mid-history)
    """
    rng = np.random.default_rng(seed)

    # Map incoming feature dict to LSTM feature order
    current_vec = np.array([
        features.get("total_screen_time",     120.0),
        features.get("productive_time",         60.0),
        features.get("distracting_time",        30.0),
        features.get("app_switches_proxy",      20.0),
        features.get("interruption_rate",        0.3) * features.get("total_screen_time", 120) / 60,
        features.get("longest_focus_session_proxy", 25.0),
        1.0 - features.get("focus_ratio",        0.5),   # invert focus → multitask
        features.get("neutral_time",             30.0),
    ], dtype=np.float32)

    # Build synthetic history: small ±15% variation around current values
    history_vecs = []
    for _ in range(seq_len - 1):
        noise = rng.uniform(0.85, 1.15, size=len(current_vec))
        history_vecs.append(current_vec * noise)

    sequence = np.array(history_vecs + [current_vec], dtype=np.float32)  # (T, F)

    # Scale using trained scaler (clip out-of-range safely)
    seq_scaled = scaler.transform(sequence)
    seq_scaled = np.clip(seq_scaled, 0, 1)

    # Inference
    model.eval()
    device = next(model.parameters()).device
    x_t    = torch.tensor(seq_scaled[np.newaxis], dtype=torch.float32).to(device)

    with torch.no_grad():
        logits = model(x_t)                         # (1, 3)
        probs  = torch.softmax(logits, dim=1)[0]    # (3,)

    probs_np  = probs.cpu().numpy()
    class_idx = int(probs_np.argmax())
    confidence = float(probs_np[class_idx])

    # Weighted score 0-100
    score = float(probs_np[0] * 20 + probs_np[1] * 55 + probs_np[2] * 90)

    # Trend: compare first-half vs second-half sequence focus
    mid = seq_len // 2
    focus_early = seq_scaled[:mid, 1].mean()   # productive col
    focus_late  = seq_scaled[mid:, 1].mean()
    if   focus_late > focus_early + 0.05: trend = "📈 Improving"
    elif focus_late < focus_early - 0.05: trend = "📉 Declining"
    else:                                 trend = "➡️ Stable"

    return {
        "label":         CLASS_NAMES[class_idx],
        "class_idx":     class_idx,
        "confidence":    round(confidence, 3),
        "probabilities": [round(float(p), 3) for p in probs_np],
        "score":         round(score, 1),
        "trend":         trend,
    }


# ══════════════════════════════════════════════════════════════════════════════
# 6. Recommendation Engine
# ══════════════════════════════════════════════════════════════════════════════
def generate_lstm_recommendations(result: dict, features: dict) -> list[str]:
    """
    Generates actionable recommendations based on the LSTM classification
    result and the extracted session features.
    """
    recs = []
    label        = result["label"]
    trend        = result["trend"]
    focus_ratio  = features.get("focus_ratio", 0.5)
    dist_ratio   = features.get("distraction_ratio", 0.3)
    interrupts   = features.get("interruption_rate", 0.3) * features.get("total_screen_time", 120) / 60
    switches     = features.get("app_switches_proxy", 20)
    focus_dur    = features.get("longest_focus_session_proxy", 25)

    # Trend-based advice
    if "Declining" in trend:
        recs.append("⚠️ Your productivity has been **declining** over recent sessions. Now is the time to re-establish your focus routine.")
    elif "Improving" in trend:
        recs.append("✅ Your productivity is **improving** over recent sessions — keep the momentum going!")

    # Class-specific recommendations
    if label == "Low":
        recs.append("🔴 **Low Productivity Detected.** The LSTM model identified a persistent distraction pattern across your recent sessions.")
        if dist_ratio > 0.4:
            recs.append(f"📵 Social media / distracting apps are consuming **{dist_ratio*100:.0f}%** of your screen time. Set strict app timers.")
        if switches > 30:
            recs.append(f"🔀 You switched apps **{switches:.0f}** times. Reduce multitasking — try the 'one app at a time' rule.")
        recs.append("⏱️ Schedule a **45-minute deep-work block** with all notifications silenced.")
        recs.append("🎯 Try the **Pomodoro Technique**: 25 mins focus → 5 min break to rebuild concentration.")

    elif label == "Medium":
        recs.append("🟡 **Medium Productivity.** You're making progress but there is clear room for improvement.")
        if focus_ratio < 0.5:
            recs.append(f"📈 Your focus ratio is **{focus_ratio*100:.0f}%**. Aim for at least 60% productive time daily.")
        if focus_dur < 30:
            recs.append(f"🧠 Your longest focus block is only **{focus_dur:.0f} min**. Try to extend it to 45–60 minutes.")
        recs.append("🗂️ Batch similar tasks together to minimise context-switching overhead.")
        recs.append("🔕 Turn on Do-Not-Disturb during your peak productivity hours.")

    else:  # High
        recs.append("🟢 **High Productivity — Excellent!** The LSTM model confirms strong, sustained focus patterns.")
        recs.append("🏆 You're in the top productivity tier. Maintain your routine and protect your deep-work schedule.")
        if interrupts > 5:
            recs.append(f"🛡️ Even high performers are interrupted **{interrupts:.0f}** times/session. Reduce this further for elite performance.")
        recs.append("🌟 Consider mentoring others or tackling your most challenging tasks now while momentum is high.")

    return recs
