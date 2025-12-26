import pandas as pd
import os

class DataLoader:
    def __init__(self, data_path):
        self.data_path = data_path
    
    def load_data(self):
        """Load dataset from CSV file"""
        if os.path.exists(self.data_path):
            return pd.read_csv(self.data_path)
        else:
            print(f"File not found: {self.data_path}")
            print("Using sample data instead...")
            return self.get_sample_data()
    
    def get_sample_data(self):
        """Return sample data if file doesn't exist"""
        data = {
            'Patient_ID': list(range(1, 31)),
            'Age': [45, 60, 32, 75, 50, 68, 55, 40, 70, 25, 
                    48, 65, 30, 52, 58, 55, 62, 35, 78, 53, 
                    72, 60, 45, 75, 28, 52, 67, 35, 50, 60],
            'Gender': ['Female', 'Male', 'Female', 'Male', 'Female', 'Male', 'Female', 'Male', 'Female', 'Male',
                      'Female', 'Male', 'Female', 'Male', 'Female', 'Female', 'Male', 'Female', 'Male', 'Female',
                      'Male', 'Female', 'Male', 'Female', 'Male', 'Female', 'Male', 'Female', 'Male', 'Female'],
            'Condition': ['Heart Disease', 'Diabetes', 'Fractured Arm', 'Stroke', 'Cancer', 'Hypertension',
                         'Appendicitis', 'Fractured Leg', 'Heart Attack', 'Allergic Reaction',
                         'Respiratory Infection', 'Prostate Cancer', 'Childbirth', 'Kidney Stones',
                         'Osteoarthritis'] * 2,
            'Cost': [15000, 2000, 500, 10000, 25000, 1000, 8000, 3000, 18000, 100,
                    800, 20000, 12000, 6000, 4000] * 2,
            'Length_of_Stay': [5, 3, 1, 7, 10, 2, 4, 6, 8, 1, 2, 9, 3, 4, 5] * 2,
            'Readmission': ['No', 'Yes', 'No', 'Yes', 'No', 'No', 'No', 'No', 'Yes', 'No',
                           'No', 'No', 'No', 'No', 'No'] * 2
        }
        return pd.DataFrame(data)