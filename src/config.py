import os

# Get current directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# File paths
DATASET_PATH = os.path.join(os.path.dirname(BASE_DIR), 'data', 'patient_data.csv')
MODEL_PATH = os.path.join(os.path.dirname(BASE_DIR), 'models', 'disease_model.joblib')
SCALER_PATH = os.path.join(os.path.dirname(BASE_DIR), 'models', 'scaler.joblib')
ENCODER_PATH = os.path.join(os.path.dirname(BASE_DIR), 'models', 'encoder.joblib')

# Create models directory
MODELS_DIR = os.path.join(os.path.dirname(BASE_DIR), 'models')
os.makedirs(MODELS_DIR, exist_ok=True)

# Features
FEATURES = ['Age', 'Gender', 'Cost', 'Length_of_Stay']
TARGET = 'Condition'
TEST_SIZE = 0.2
RANDOM_STATE = 42