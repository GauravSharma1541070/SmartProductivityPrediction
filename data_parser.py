
import pandas as pd
import re

def parse_time_string(time_str):
    if pd.isna(time_str):
        return 0
    time_str = str(time_str).lower()
    
    hours = 0
    minutes = 0
    seconds = 0
    
    h_match = re.search(r'(\d+)h', time_str)
    m_match = re.search(r'(\d+)m', time_str)
    s_match = re.search(r'(\d+)s', time_str)
    
    if h_match: hours = int(h_match.group(1))
    if m_match: minutes = int(m_match.group(1))
    if s_match: seconds = int(s_match.group(1))
        
    return hours * 60 + minutes + seconds / 60.0

def process_stayfree_excel(file):
    # Read the excel file
    df = pd.read_excel(file, header=0)
    
    # The first column is usually unnamed or named differently. Let's rename it to 'App'
    df.rename(columns={df.columns[0]: 'App'}, inplace=True)
    
    # Find the time column. In the image it's the 3rd column (index 2), formatted as "May 5, 2026"
    time_col = df.columns[2]
    
    # Filter out metadata rows (like "Created by StayFree")
    df = df.dropna(subset=['App', time_col])
    
    # Process time
    df['Duration_Minutes'] = df[time_col].apply(parse_time_string)
    
    # Categorize apps (simple rule-based for the demo)
    productive_apps = ['chatgpt', 'chrome', 'outlook', 'docs', 'sheets', 'zoom', 'teams', 'drive', 'gmail', 'slack', 'camera', 'calendar', 'clock', 'maps', 'file viewer']
    distracting_apps = ['youtube', 'whatsapp', 'instagram', 'facebook', 'reddit', 'spotify', 'burger king', 'netflix', 'tiktok', 'ai gallery', 'basic daydreams']
    
    def categorize(app_name):
        app_name = str(app_name).lower()
        if any(prod in app_name for prod in productive_apps):
            return 'Productive'
        elif any(dist in app_name for dist in distracting_apps):
            return 'Distracting'
        else:
            return 'Neutral'
            
    df['Category'] = df['App'].apply(categorize)
    
    # Extract features for ML
    total_time = df['Duration_Minutes'].sum()
    productive_time = df[df['Category'] == 'Productive']['Duration_Minutes'].sum()
    distracting_time = df[df['Category'] == 'Distracting']['Duration_Minutes'].sum()
    neutral_time = df[df['Category'] == 'Neutral']['Duration_Minutes'].sum()
    
    # Generate some mock "Session" features since the aggregate file doesn't have them
    app_count = len(df)
    productive_app_count = len(df[df['Category'] == 'Productive'])
    distracting_app_count = len(df[df['Category'] == 'Distracting'])
    
    app_switches_proxy = app_count * 2.5
    
    # We create a feature dictionary to pass to our models
    features = {
        'total_screen_time': total_time,
        'productive_time': productive_time,
        'distracting_time': distracting_time,
        'neutral_time': neutral_time,
        'app_switches_proxy': app_switches_proxy, # Mocking interruptions based on number of unique apps
        'focus_ratio': productive_time / total_time if total_time > 0 else 0,
        'distraction_ratio': distracting_time / total_time if total_time > 0 else 0,
        'productive_app_count': productive_app_count,
        'distracting_app_count': distracting_app_count,
        'longest_focus_session_proxy': productive_time / productive_app_count if productive_app_count > 0 else 0,
        'interruption_rate': app_switches_proxy / total_time if total_time > 0 else 0
    }
    
    return df, features
