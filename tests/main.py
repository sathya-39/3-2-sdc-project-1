import sys
import os

# Add src directory to Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

def main():
    """Main function to run the disease prediction system"""
    print("=" * 60)
    print("DISEASE PREDICTION SYSTEM")
    print("=" * 60)
    
    # Check if model exists
    model_path = './models/disease_model.joblib'
    
    if not os.path.exists(model_path):
        print("\n⚠️  Model not found. Training model first...")
        from src.train import train_model
        train_model()
    
    # Make predictions
    print("\n" + "=" * 60)
    print("MAKING PREDICTIONS")
    print("=" * 60)
    
    from src.predict import DiseasePredictor
    
    predictor = DiseasePredictor()
    
    # Test cases
    test_patients = [
        {'age': 45, 'gender': 'Female', 'cost': 15000, 'length_of_stay': 5},
        {'age': 60, 'gender': 'Male', 'cost': 2000, 'length_of_stay': 3},
        {'age': 70, 'gender': 'Female', 'cost': 18000, 'length_of_stay': 8},
        {'age': 35, 'gender': 'Female', 'cost': 500, 'length_of_stay': 2},
        {'age': 78, 'gender': 'Male', 'cost': 10000, 'length_of_stay': 7}
    ]
    
    print("\nTest Predictions:")
    print("-" * 40)
    
    for i, patient in enumerate(test_patients, 1):
        result = predictor.predict(**patient)
        
        if isinstance(result, dict):
            print(f"\nPatient {i}:")
            print(f"  Age: {patient['age']}, Gender: {patient['gender']}")
            print(f"  Cost: ${patient['cost']}, Stay: {patient['length_of_stay']} days")
            print(f"  ➤ Predicted Disease: {result['disease']}")
            print(f"  ➤ Confidence: {result['confidence']:.1f}%")
        else:
            print(f"\nPatient {i}: {result}")
    
    print("\n" + "=" * 60)
    print("SYSTEM READY")
    print("=" * 60)

if __name__ == "__main__":
    main()