import streamlit as st
import pandas as pd
import numpy as np
# pyrefly: ignore [missing-import]
import plotly.graph_objects as go
# pyrefly: ignore [missing-import]
import plotly.express as px
from datetime import datetime, timedelta

@st.cache_data(show_spinner=False)
def generate_yearly_data():
    """Generates synthetic 365-day history based on typical distributions."""
    np.random.seed(42)
    end_date = datetime.now().date()
    start_date = end_date - timedelta(days=364)
    dates = pd.date_range(start=start_date, end=end_date)
    
    n_days = len(dates)
    
    # Generate some realistic trends (drifting random walk + weekly seasonality)
    base_prod = 65
    trend = np.cumsum(np.random.normal(0, 1.2, n_days))
    weekly_seasonality = np.where(dates.weekday < 5, 10, -25) # Lower on weekends
    
    prod_scores = np.clip(base_prod + trend + weekly_seasonality + np.random.normal(0, 8, n_days), 0, 100)
    
    # Derived metrics
    focus_ratio = np.clip(prod_scores / 100 * 0.85 + np.random.normal(0, 0.1, n_days), 0.1, 0.95)
    distraction_ratio = np.clip(1 - focus_ratio - np.random.uniform(0.05, 0.2, n_days), 0, 0.8)
    burnout_risk = np.clip((100 - prod_scores) * 0.5 + (distraction_ratio * 100 * 0.3) + np.random.normal(0, 10, n_days), 0, 100)
    
    df = pd.DataFrame({
        'Date': dates,
        'Productivity': prod_scores,
        'Focus_Consistency': focus_ratio * 100,
        'Distraction': distraction_ratio * 100,
        'Burnout_Risk': burnout_risk,
        'Weekday': dates.weekday,
        'Week_Number': dates.isocalendar().week
    })
    
    # Fix week numbers crossing years
    df['Week_Offset'] = (df['Date'] - df['Date'].min()).dt.days // 7
    return df

def plot_github_heatmap(df, metric='Productivity', title='Productivity Intensity'):
    """Plots a GitHub-style activity heatmap."""
    # Prepare data for GitHub-style heatmap (7 days x 53 weeks)
    heatmap_data = np.full((7, 53), np.nan)
    hover_text = np.full((7, 53), "", dtype=object)
    
    for _, row in df.iterrows():
        day_idx = row['Weekday']
        week_idx = row['Week_Offset']
        if week_idx < 53:
            heatmap_data[day_idx, week_idx] = row[metric]
            
            # Build hover template
            prod = f"{row['Productivity']:.1f}"
            focus = f"{row['Focus_Consistency']:.1f}%"
            dist = f"{row['Distraction']:.1f}%"
            burn = f"{row['Burnout_Risk']:.1f}"
            
            hover_text[day_idx, week_idx] = (
                f"<b>{row['Date'].strftime('%Y-%m-%d')}</b><br>"
                f"Productivity: {prod}<br>"
                f"Focus: {focus}<br>"
                f"Distraction: {dist}<br>"
                f"Burnout Risk: {burn}"
            )
            
    # Choose a color scale based on the metric
    if metric == 'Productivity' or metric == 'Focus_Consistency':
        colorscale = [[0, '#161b22'], [0.2, '#0e4429'], [0.4, '#006d32'], [0.6, '#26a641'], [1.0, '#39d353']]
    elif metric == 'Distraction':
        colorscale = [[0, '#161b22'], [0.5, '#792222'], [1.0, '#ff6b6b']]
    else: # Burnout_Risk
        colorscale = [[0, '#161b22'], [0.5, '#9a6b16'], [1.0, '#ffd93d']]
        
    fig = go.Figure(data=go.Heatmap(
        z=heatmap_data,
        text=hover_text,
        hoverinfo="text",
        colorscale=colorscale,
        xgap=3,
        ygap=3,
        showscale=False,
        zmin=0, zmax=100
    ))
    
    fig.update_layout(
        title=title,
        height=200,
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(
            showgrid=False, zeroline=False, 
            tickmode="array",
            tickvals=[0, 1, 2, 3, 4, 5, 6],
            ticktext=["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"],
            autorange="reversed"
        ),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="white"),
        margin=dict(t=30, b=10, l=40, r=10)
    )
    
    return fig

@st.cache_data(show_spinner=False)
def generate_hourly_data():
    """Generates synthetic 24-hour data for today."""
    np.random.seed(int(datetime.now().timestamp()) % 10000)
    hours = list(range(24))
    
    # Simulate a typical daily cycle (low at night, peak at 10am and 3pm)
    base_prod = np.array([
        # 12am - 5am (sleep)
        10, 5, 0, 0, 5, 10,
        # 6am - 11am (morning)
        20, 40, 60, 80, 95, 90,
        # 12pm - 5pm (afternoon)
        65, 75, 85, 90, 85, 60,
        # 6pm - 11pm (evening)
        40, 30, 45, 50, 30, 15
    ])
    
    # Add some noise
    prod_scores = np.clip(base_prod + np.random.normal(0, 10, 24), 0, 100)
    
    df = pd.DataFrame({
        'Hour': hours,
        'Hour_Label': [f"{h:02d}:00" for h in hours],
        'Productivity': prod_scores,
    })
    return df

def plot_hourly_heatmap(df):
    """Plots a 1x24 heatmap representing the hours of a single day."""
    heatmap_data = df['Productivity'].values.reshape(1, 24)
    hover_text = np.array([
        f"<b>{row['Hour_Label']}</b><br>Productivity: {row['Productivity']:.1f}" 
        for _, row in df.iterrows()
    ]).reshape(1, 24)
    
    fig = go.Figure(data=go.Heatmap(
        z=heatmap_data,
        text=hover_text,
        hoverinfo="text",
        colorscale=[[0, '#161b22'], [0.2, '#0e4429'], [0.4, '#006d32'], [0.6, '#26a641'], [1.0, '#39d353']],
        xgap=2,
        ygap=2,
        showscale=False,
        zmin=0, zmax=100
    ))
    
    fig.update_layout(
        title="Today's Hourly Productivity",
        height=150,
        xaxis=dict(
            showgrid=False, zeroline=False,
            tickmode="array",
            tickvals=list(range(24)),
            ticktext=df['Hour_Label'].tolist(),
            tickangle=-45
        ),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="white"),
        margin=dict(t=30, b=40, l=10, r=10)
    )
    
    return fig

def render_calendar_tab():
    st.markdown("""
        <div style="background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
                    padding: 1.5rem; border-radius: 12px; border: 1px solid #444; margin-bottom: 1.5rem;">
            <h3 style="margin:0; color:#fff;">📅 Productivity Heatmap Calendar System</h3>
            <p style="color:#aaa; font-size:0.9rem; margin-top:5px;">
                Visualise daily and hourly productivity intensity, focus consistency, and burnout risk.
            </p>
        </div>
    """, unsafe_allow_html=True)
    
    # === HOURLY HEATMAP ===
    st.markdown("**⏳ Single-Day Hourly View**")
    df_hourly = generate_hourly_data()
    fig_hourly = plot_hourly_heatmap(df_hourly)
    st.plotly_chart(fig_hourly, use_container_width=True, config={'displayModeBar': False})
    
    st.divider()
    
    df = generate_yearly_data()
    
    metrics = {
        "Productivity": "Overall Productivity Score",
        "Focus_Consistency": "Focus Consistency (%)",
        "Distraction": "Distraction Level (%)",
        "Burnout_Risk": "Burnout Risk Level"
    }
    
    col1, col2 = st.columns([1, 3.5])
    with col1:
        st.markdown("**View Settings**")
        selected_metric = st.selectbox("Select Metric", list(metrics.keys()), format_func=lambda x: metrics[x])
        
        st.divider()
        st.markdown("**Yearly Summary**")
        st.metric("Avg Productivity", f"{df['Productivity'].mean():.1f}")
        
        prod_trend = df['Productivity'].iloc[-30:].mean() - df['Productivity'].iloc[-60:-30].mean()
        st.metric("30-Day Trend", f"{df['Productivity'].iloc[-30:].mean():.1f}", f"{prod_trend:.1f} pts")
        
        st.metric("High Burnout Days", len(df[df['Burnout_Risk'] > 75]))
        
    with col2:
        # Heatmap
        fig_heat = plot_github_heatmap(df, metric=selected_metric, title=f"Daily Heatmap: {metrics[selected_metric]}")
        st.plotly_chart(fig_heat, use_container_width=True, config={'displayModeBar': False})
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        # Interactive line chart for trend
        st.markdown("**📈 Long-Term Trend Analysis**")
        fig_line = px.line(df, x='Date', y=['Productivity', 'Focus_Consistency', 'Distraction'],
                           color_discrete_sequence=["#6bcb77", "#66b3ff", "#ff6b6b"])
        
        # Add moving average for Burnout Risk
        fig_line.add_scatter(x=df['Date'], y=df['Burnout_Risk'].rolling(7).mean(), 
                             mode='lines', name='Burnout Risk (7d avg)', line=dict(color='#ffd93d', dash='dot'))
                             
        fig_line.update_layout(
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color="white"),
            xaxis_title="",
            yaxis_title="Score / %",
            legend_title="Metrics",
            hovermode="x unified",
            margin=dict(t=10, b=10),
            height=300
        )
        
        # Add Range Slider for Time Views (Weekly/Monthly/Yearly)
        fig_line.update_xaxes(
            rangeslider_visible=True,
            rangeselector=dict(
                buttons=list([
                    dict(count=7, label="1w", step="day", stepmode="backward"),
                    dict(count=1, label="1m", step="month", stepmode="backward"),
                    dict(count=3, label="3m", step="month", stepmode="backward"),
                    dict(count=6, label="6m", step="month", stepmode="backward"),
                    dict(step="all", label="1y")
                ]),
                bgcolor="#16213e",
                activecolor="#e94560"
            )
        )
        
        st.plotly_chart(fig_line, use_container_width=True)
