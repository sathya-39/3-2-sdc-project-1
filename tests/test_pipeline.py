mport unittest
import pandas as pd
import numpy as np
from data_loader import DataLoader
from preprocess import DataPreprocessor
from train import DiseaseModelTrainer
import config

class TestDiseasePrediction(unittest.TestCase):
    
    def setUp(self):
        """Set up test data"""
        self.data_loader = DataLoader(config.DATASET_PATH)
        self.df = self.data_loader.get_sample_data()
        
    def test_data_loading(self):
        """Test data loading functionality"""
        self.assertEqual(len(self.df), 30)
        self.assertEqual(len(self.df.columns), 7)
        
    def test_preprocessing(self):
        """Test data preprocessing"""
        preprocessor = DataPreprocessor()
        X, y, encoder = preprocessor.preprocess_data(self.df)
        
        self.assertEqual(X.shape[0], 30)
        self.assertEqual(len(y), 30)
        
    def test_model_training(self):
        """Test model training"""
        trainer = DiseaseModelTrainer()
        model, X_test, y_test, encoder = trainer.train(use_svm=False)
        
        self.assertIsNotNone(model)
        self.assertEqual(len(X_test), int(30 * config.TEST_SIZE))
        
    def test_predictions(self):
        """Test prediction functionality"""
        from predict import DiseasePredictor
        
        # Train model first
        trainer = DiseaseModelTrainer()
        trainer.train(use_svm=False)
        
        # Make prediction
        predictor = DiseasePredictor()
        result = predictor.predict(45, 'Female', 15000, 5)
        
        self.assertIn('predicted_disease', result)
        self.assertIn('confidence', result)

if __name__ == '__main__':
    unittest.main()