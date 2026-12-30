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

def apply_weights(x_poly, w):

    return np.dot(x_poly,w)
def polynomial_linear_regression(x_poly, ys):
    model = LinearRegression(fit_intercept=False)

    model.fit(x_poly, ys)

    return model.coef_
def polynomial_features(x):

    polynomial_features= PolynomialFeatures(degree=3)
    x_poly = polynomial_features.fit_transform(x[:, np.newaxis])
    return x_poly


api = OpenF1API()
print("✅ API client initialized!")

driver_numbers = [63, 12, 16, 44, 3, 6, 1, 81, 30, 41, 10, 43, 87, 51, 27, 5, 55, 23, 14, 18, 11, 77, 31]

race_df = api.get_dataframe('laps', {
    'session_key': '11326'
})

stint_df = api.get_dataframe('stints',{
    'session_key': '11326'
})