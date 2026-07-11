import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, mean_squared_error, r2_score
import joblib
import os
from pathlib import Path
from core.models import Model

MODEL_DIR = Path(__file__).resolve().parent.parent / 'models' / 'saved'

def train_model(model_id, dataset_path, target_column, model_type='classification'):
    """Train a model on the given dataset"""
    try:
        # Load dataset
        df = pd.read_csv(dataset_path)
        
        # Prepare features and target
        X = df.drop(columns=[target_column])
        y = df[target_column]
        
        # Handle categorical variables
        for col in X.select_dtypes(include=['object']).columns:
            X[col] = LabelEncoder().fit_transform(X[col].astype(str))
        
        if y.dtype == 'object':
            y = LabelEncoder().fit_transform(y)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Train model
        if model_type == 'classification':
            model = RandomForestClassifier(n_estimators=100, random_state=42)
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            accuracy = accuracy_score(y_test, y_pred)
        else:
            model = RandomForestRegressor(n_estimators=100, random_state=42)
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            accuracy = r2_score(y_test, y_pred)
        
        # Save model
        model_path = MODEL_DIR / f'{model_id}.pkl'
        os.makedirs(MODEL_DIR, exist_ok=True)
        joblib.dump(model, model_path)
        
        # Update model object
        model_obj = Model.objects.get(id=model_id)
        model_obj.status = 'completed'
        model_obj.accuracy = accuracy
        model_obj.file_path = str(model_path)
        model_obj.save()
        
        return {'success': True, 'accuracy': accuracy, 'model_path': str(model_path)}
        
    except Exception as e:
        # Update model with error status
        Model.objects.filter(id=model_id).update(status='failed')
        return {'success': False, 'error': str(e)}

def predict(model_id, features):
    """Make prediction using a trained model"""
    try:
        model_obj = Model.objects.get(id=model_id)
        model = joblib.load(model_obj.file_path)
        prediction = model.predict([features])
        
        return {
            'success': True,
            'prediction': prediction.tolist()
        }
    except Exception as e:
        return {'success': False, 'error': str(e)}