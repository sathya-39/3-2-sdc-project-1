import numpy as np
import joblib
from .config import MODEL_PATH
from .preprocess import Preprocessor

class DiseasePredictor:
    def __init__(self):
        """Initialize predictor with trained model and preprocessors"""
        try:
            # Load model
            self.model = joblib.load(MODEL_PATH)
            
            # Load preprocessors
            self.preprocessor = Preprocessor()
            self.preprocessor.load_encoders('./models/encoders.joblib')
            
            print("✅ Predictor initialized successfully!")
            
        except FileNotFoundError as e:
            print(f"❌ Error: {e}")
            print("Please train the model first by running: python src/train.py")
            self.model = None
            self.preprocessor = None
    
    def predict(self, age, gender, cost, length_of_stay):
        """Predict disease for a single patient"""
        if self.model is None or self.preprocessor is None:
            return "Model not loaded. Please train the model first."
        
        try:
            # Encode gender
            gender_encoded = self.preprocessor.gender_encoder.transform([gender])[0]
            
            # Prepare input
            input_data = np.array([[age, gender_encoded, cost, length_of_stay]])
            
            # Scale input
            input_scaled = self.preprocessor.scaler.transform(input_data)
            
            # Make prediction
            prediction_encoded = self.model.predict(input_scaled)[0]
            confidence = self.model.predict_proba(input_scaled)[0][prediction_encoded]
            
            # Decode prediction
            disease = self.preprocessor.condition_encoder.inverse_transform([prediction_encoded])[0]
            
            return {
                'disease': disease,
                'confidence': float(confidence * 100),  # Convert to percentage
                'gender': gender,
                'age': age,
                'cost': cost,
                'stay': length_of_stay
            }
            
        except Exception as e:
            return f"Prediction error: {str(e)}"
    
    def predict_batch(self, patients):
        """Predict diseases for multiple patients"""
        results = []
        for patient in patients:
            result = self.predict(**patient)
            results.append(result)
        return results