import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.neural_network import MLPRegressor
import shap

# Generate synthetic training data matching the report's characteristics
def generate_synthetic_data(n_samples=1000):
    np.random.seed(42)
    # Features: total_screen_time, productive_time, distracting_time, app_switches_proxy, focus_ratio, distraction_ratio
    total_screen_time = np.random.uniform(60, 600, n_samples)
    focus_ratio = np.random.beta(2, 5, n_samples) # skewed towards lower focus
    distraction_ratio = np.random.uniform(0, 1 - focus_ratio)
    
    productive_time = total_screen_time * focus_ratio
    distracting_time = total_screen_time * distraction_ratio
    app_switches_proxy = np.random.poisson(lam=distracting_time / 10 + 5)
    
    X = pd.DataFrame({
        'total_screen_time': total_screen_time,
        'productive_time': productive_time,
        'distracting_time': distracting_time,
        'app_switches_proxy': app_switches_proxy,
        'focus_ratio': focus_ratio,
        'distraction_ratio': distraction_ratio
    })
    
    # Target: Productivity Score (0 to 100)
    # High focus, low distraction, low switches -> High Score
    score = (focus_ratio * 100) - (distraction_ratio * 50) - (app_switches_proxy * 0.5) + np.random.normal(0, 5, n_samples)
    score = np.clip(score + 30, 0, 100) # shift and clip to 0-100 range
    
    return X, score

def train_models():
    X, y = generate_synthetic_data()
    
    # 1. Random Forest
    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(X, y)
    
    # 2. XGBoost
    xgb = XGBRegressor(n_estimators=100, learning_rate=0.1, random_state=42)
    xgb.fit(X, y)
    
    # 3. Deep Learning (MLP)
    mlp = MLPRegressor(hidden_layer_sizes=(32, 16), max_iter=500, random_state=42)
    mlp.fit(X, y)
    
    return rf, xgb, mlp, X

def predict_productivity(models, features):
    rf, xgb, mlp, X_train = models
    
    # Convert features dict to DataFrame
    df_features = pd.DataFrame([features])
    
    # Ensure column order matches
    df_features = df_features[X_train.columns]
    
    rf_pred = rf.predict(df_features)[0]
    xgb_pred = xgb.predict(df_features)[0]
    
    mlp_pred = mlp.predict(df_features)[0]
    
    # Generate SHAP values for XGBoost
    explainer = shap.TreeExplainer(xgb)
    shap_values = explainer.shap_values(df_features)
    
    return {
        'Random Forest': rf_pred,
        'XGBoost': xgb_pred,
        'Deep Learning (MLP)': mlp_pred,
        'Ensemble (Avg)': (rf_pred + xgb_pred + mlp_pred) / 3
    }, shap_values, df_features, explainer
