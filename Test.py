from urllib.request import urlopen
import pandas as pd
import numpy as np
import requests
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures

class OpenF1API:
    """Helper class for interacting with OpenF1 API"""
    
    def __init__(self):
        self.base_url = "https://api.openf1.org/v1"
    
    def get_data(self, endpoint, params=None):
        """Fetch data from OpenF1 API"""
        url = f"{self.base_url}/{endpoint}"
        try:
            response = requests.get(url, params=params)
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            print(f"Error fetching data: {e}")
            return None
    
    def get_dataframe(self, endpoint, params=None):
        """Fetch data and return as pandas DataFrame"""
        data = self.get_data(endpoint, params)
        if data:
            return pd.DataFrame(data)
        return pd.DataFrame()


api = OpenF1API()
sessions_df = api.get_dataframe('sessions', {
    'year': 2026,
    'session_type': 'Race'
})

# Display last 5 races
if not sessions_df.empty:
    sessions_df = sessions_df.sort_values('date_start')
    recent_sessions = sessions_df.tail(26)
    print("🏁 Recent F1 Races (2025):")
    print("=" * 60)
    for _, session in recent_sessions.iterrows():
        print(f"📍 {session['country_name']} GP - {session['location']}")
        print(f"   Session Key: {session['session_key']}")
        print(f"   Date: {session['date_start'][:10]}")
        print()