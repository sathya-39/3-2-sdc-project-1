import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import joblib

class Preprocessor:
    def __init__(self):
        self.gender_encoder = LabelEncoder()
        self.condition_encoder = LabelEncoder()
        self.scaler = StandardScaler()
    
    def preprocess(self, df):
        """Preprocess the data"""
        df_clean = df.copy()
        
        # Encode categorical variables
        df_clean['Gender_encoded'] = self.gender_encoder.fit_transform(df_clean['Gender'])
        df_clean['Condition_encoded'] = self.condition_encoder.fit_transform(df_clean['Condition'])
        
        # Select features
        X = df_clean[['Age', 'Gender_encoded', 'Cost', 'Length_of_Stay']].values
        y = df_clean['Condition_encoded'].values
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        return X_scaled, y
    
    def split_data(self, X, y, test_size=0.2, random_state=42):
        """Split data into train and test sets"""
        return train_test_split(X, y, test_size=test_size, random_state=random_state)
    
    def save_encoders(self, path):
        """Save encoders and scaler"""
        joblib.dump({
            'gender_encoder': self.gender_encoder,
            'condition_encoder': self.condition_encoder,
            'scaler': self.scaler
        }, path)
    
    def load_encoders(self, path):
        """Load encoders and scaler"""
        encoders = joblib.load(path)
        self.gender_encoder = encoders['gender_encoder']
        self.condition_encoder = encoders['condition_encoder']
        self.scaler = encoders['scaler']