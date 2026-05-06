import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
import shap
import torch
import torch.nn as nn
import torch.optim as optim

# Generate synthetic training data matching the report's characteristics
def generate_synthetic_data(n_samples=1000):
    np.random.seed(42)
    # Features: total_screen_time, productive_time, distracting_time, neutral_time, app_switches_proxy, focus_ratio, distraction_ratio, productive_app_count, distracting_app_count, longest_focus_session_proxy, interruption_rate
    total_screen_time = np.random.uniform(60, 600, n_samples)
    focus_ratio = np.random.beta(2, 5, n_samples) # skewed towards lower focus
    distraction_ratio = np.random.uniform(0, 1 - focus_ratio)
    neutral_ratio = 1 - focus_ratio - distraction_ratio
    
    productive_time = total_screen_time * focus_ratio
    distracting_time = total_screen_time * distraction_ratio
    neutral_time = total_screen_time * neutral_ratio
    
    app_switches_proxy = np.random.poisson(lam=distracting_time / 10 + 5)
    
    productive_app_count = np.random.poisson(lam=3, size=n_samples) + 1
    distracting_app_count = np.random.poisson(lam=5, size=n_samples) + 1
    
    longest_focus_session_proxy = np.where(productive_app_count > 0, productive_time / productive_app_count, 0)
    interruption_rate = np.where(total_screen_time > 0, app_switches_proxy / total_screen_time, 0)
    
    X = pd.DataFrame({
        'total_screen_time': total_screen_time,
        'productive_time': productive_time,
        'distracting_time': distracting_time,
        'neutral_time': neutral_time,
        'app_switches_proxy': app_switches_proxy,
        'focus_ratio': focus_ratio,
        'distraction_ratio': distraction_ratio,
        'productive_app_count': productive_app_count,
        'distracting_app_count': distracting_app_count,
        'longest_focus_session_proxy': longest_focus_session_proxy,
        'interruption_rate': interruption_rate
    })
    
    # Target: Productivity Score (0 to 100)
    # High focus, low distraction, low switches, longer focus sessions -> High Score
    score = (focus_ratio * 100) - (distraction_ratio * 50) - (app_switches_proxy * 0.5) + (longest_focus_session_proxy * 0.2) + np.random.normal(0, 5, n_samples)
    score = np.clip(score + 30, 0, 100) # shift and clip to 0-100 range
    
    return X, score

def train_models():
    X, y = generate_synthetic_data()
    
    # Scale features for SVM and LSTM
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_scaled_df = pd.DataFrame(X_scaled, columns=X.columns)
    
    # 1. Random Forest
    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(X, y)
    
    # 2. XGBoost
    xgb = XGBRegressor(n_estimators=100, learning_rate=0.1, random_state=42)
    xgb.fit(X, y)
    
    # 3. SVM
    svm = SVR(kernel='rbf', C=100, gamma=0.1, epsilon=0.1)
    svm.fit(X_scaled_df, y)
    
    # 4. LSTM (using PyTorch)
    class SimpleLSTM(nn.Module):
        def __init__(self, input_size, hidden_size=32):
            super(SimpleLSTM, self).__init__()
            self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
            self.fc1 = nn.Linear(hidden_size, 16)
            self.relu = nn.ReLU()
            self.fc2 = nn.Linear(16, 1)
            
        def forward(self, x):
            out, _ = self.lstm(x)
            out = out[:, -1, :] # Take last time step
            out = self.relu(self.fc1(out))
            out = self.fc2(out)
            return out
            
    torch.manual_seed(42)
    lstm = SimpleLSTM(input_size=X_scaled_df.shape[1])
    criterion = nn.MSELoss()
    optimizer = optim.Adam(lstm.parameters(), lr=0.01)
    
    # Convert data to tensors: (batch, seq_len, features)
    X_tensor = torch.tensor(X_scaled_df.values, dtype=torch.float32).unsqueeze(1)
    y_tensor = torch.tensor(y.values if isinstance(y, pd.Series) else y, dtype=torch.float32).unsqueeze(1)
    
    # Train silently
    lstm.train()
    for epoch in range(10):
        optimizer.zero_grad()
        outputs = lstm(X_tensor)
        loss = criterion(outputs, y_tensor)
        loss.backward()
        optimizer.step()
    
    lstm.eval()
    
    return rf, xgb, svm, lstm, scaler, X

def predict_productivity(models, features):
    rf, xgb, svm, lstm, scaler, X_train = models
    
    # Convert features dict to DataFrame
    df_features = pd.DataFrame([features])
    
    # Ensure column order matches
    df_features = df_features[X_train.columns]
    
    rf_pred = rf.predict(df_features)[0]
    xgb_pred = xgb.predict(df_features)[0]
    
    df_features_scaled = scaler.transform(df_features)
    svm_pred = svm.predict(df_features_scaled)[0]
    
    # Predict LSTM
    with torch.no_grad():
        X_pred_lstm = torch.tensor(df_features_scaled, dtype=torch.float32).unsqueeze(1)
        lstm_pred = lstm(X_pred_lstm).item()
    
    # Generate SHAP values for XGBoost
    explainer = shap.TreeExplainer(xgb)
    shap_values = explainer.shap_values(df_features)
    
    return {
        'Random Forest': rf_pred,
        'XGBoost': xgb_pred,
        'SVM': svm_pred,
        'LSTM': lstm_pred,
        'Ensemble (Avg)': (rf_pred + xgb_pred + svm_pred + lstm_pred) / 4
    }, shap_values, df_features, explainer
