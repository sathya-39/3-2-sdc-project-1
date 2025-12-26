import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
import joblib
from .data_loader import DataLoader
from .preprocess import Preprocessor
from .config import DATASET_PATH, MODEL_PATH, TEST_SIZE, RANDOM_STATE

def train_model():
    """Train and save the disease prediction model"""
    print("=" * 50)
    print("TRAINING DISEASE PREDICTION MODEL")
    print("=" * 50)
    
    # Load data
    print("\n1. Loading data...")
    loader = DataLoader(DATASET_PATH)
    df = loader.load_data()
    print(f"   Loaded {len(df)} records")
    
    # Preprocess data
    print("\n2. Preprocessing data...")
    preprocessor = Preprocessor()
    X, y = preprocessor.preprocess(df)
    X_train, X_test, y_train, y_test = preprocessor.split_data(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    print(f"   Training samples: {len(X_train)}")
    print(f"   Testing samples: {len(X_test)}")
    
    # Train model
    print("\n3. Training Random Forest model...")
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        random_state=RANDOM_STATE
    )
    model.fit(X_train, y_train)
    
    # Evaluate
    train_score = model.score(X_train, y_train)
    test_score = model.score(X_test, y_test)
    print(f"\n4. Model Performance:")
    print(f"   Training Accuracy: {train_score:.2%}")
    print(f"   Testing Accuracy: {test_score:.2%}")
    
    # Save model and encoders
    print("\n5. Saving model and encoders...")
    joblib.dump(model, MODEL_PATH)
    preprocessor.save_encoders('./models/encoders.joblib')
    print(f"   Model saved to: {MODEL_PATH}")
    print(f"   Encoders saved to: ./models/encoders.joblib")
    
    print("\n" + "=" * 50)
    print("TRAINING COMPLETED SUCCESSFULLY!")
    print("=" * 50)
    
    return model, preprocessor

if __name__ == "__main__":
    train_model()