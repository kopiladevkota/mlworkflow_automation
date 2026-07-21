# backend/ml/auto_ml.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    r2_score, mean_squared_error, mean_absolute_error,
    classification_report, confusion_matrix
)
import joblib
from pathlib import Path
import time
import logging
import json
import os
from datetime import datetime

logger = logging.getLogger(__name__)

MODEL_DIR = Path(__file__).resolve().parent.parent / 'models' / 'saved'
CSV_EXPORT_DIR = Path(__file__).resolve().parent.parent / 'exports' / 'csv'


def train_model(model_id, dataset_path, target_column, model_type='classification', max_rows=10000):
    """
    Train a machine learning model and automatically export results as CSV
    """
    try:
        logger.info(f"Starting training for model {model_id}")
        start_time = time.time()
        
        # Create export directory
        CSV_EXPORT_DIR.mkdir(parents=True, exist_ok=True)
        
        # ============ 1. LOAD AND PREPARE DATA ============
        df = pd.read_csv(dataset_path)
        logger.info(f"Loaded dataset with {len(df)} rows and {len(df.columns)} columns")
        
        if len(df) > max_rows:
            df = df.sample(n=max_rows, random_state=42)
            logger.info(f"Sampled {max_rows} rows from dataset")
        
        # ============ 2. GET MODEL AND FEATURES ============
        from core.models import Model
        model_db = Model.objects.get(id=model_id)
        features = model_db.features.copy()
        
        # Remove target from features if present
        if target_column in features:
            features.remove(target_column)
            logger.warning(f"Removed target '{target_column}' from features")
        
        # Validate features
        available_features = [f for f in features if f in df.columns]
        if not available_features:
            raise ValueError(
                f"None of the features {features} found in dataset. "
                f"Available columns: {df.columns.tolist()}"
            )
        
        if target_column not in df.columns:
            raise ValueError(f"Target column '{target_column}' not found in dataset")
        
        # ============ 3. PREPARE FEATURES AND TARGET ============
        X = df[available_features].copy()
        y = df[target_column].copy()
        
        # ============ 4. HANDLE MISSING VALUES ============
        numeric_cols = X.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            if X[col].isnull().sum() > 0:
                X[col].fillna(X[col].mean(), inplace=True)
        
        categorical_cols = X.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            if X[col].isnull().sum() > 0:
                X[col].fillna(X[col].mode()[0] if not X[col].mode().empty else 'Unknown', inplace=True)
        
        if y.isnull().sum() > 0:
            if y.dtype == 'object':
                y.fillna(y.mode()[0] if not y.mode().empty else 'Unknown', inplace=True)
            else:
                y.fillna(y.mean(), inplace=True)
        
        # ============ 5. ENCODE CATEGORICAL VARIABLES ============
        categorical_cols = X.select_dtypes(include=['object']).columns
        encoders = {}
        for col in categorical_cols:
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))
            encoders[col] = le
        
        target_encoder = None
        if y.dtype == 'object':
            target_encoder = LabelEncoder()
            y_encoded = target_encoder.fit_transform(y)
            target_classes = target_encoder.classes_.tolist()
        else:
            y_encoded = y
            target_classes = None
        
        # ============ 6. SCALE FEATURES ============
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # ============ 7. SPLIT DATA ============
        if len(X) < 10:
            raise ValueError(f"Not enough data. Found {len(X)} rows, need at least 10")
        
        test_size = 0.2 if len(X) > 20 else 0.3
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y_encoded, test_size=test_size, random_state=42
        )
        logger.info(f"Training set: {len(X_train)} rows, Test set: {len(X_test)} rows")
        
        # ============ 8. TRAIN MODEL ============
        logger.info(f"Training {model_type} model...")
        
        if model_type == 'classification':
            model = RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1
            )
        else:
            model = RandomForestRegressor(
                n_estimators=100,
                max_depth=10,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1
            )
        
        model.fit(X_train, y_train)
        logger.info("Model training completed")
        
        # ============ 9. MAKE PREDICTIONS ============
        y_pred = model.predict(X_test)
        y_train_pred = model.predict(X_train)
        y_all_pred = model.predict(X_scaled)  # Predictions on all data
        
        # ============ 10. CALCULATE METRICS ============
        metrics = {}
        
        if model_type == 'classification':
            metrics['accuracy'] = float(accuracy_score(y_test, y_pred))
            metrics['precision'] = float(precision_score(y_test, y_pred, average='weighted', zero_division=0))
            metrics['recall'] = float(recall_score(y_test, y_pred, average='weighted', zero_division=0))
            metrics['f1_score'] = float(f1_score(y_test, y_pred, average='weighted', zero_division=0))
            metrics['train_accuracy'] = float(accuracy_score(y_train, y_train_pred))
        else:
            metrics['r2_score'] = float(r2_score(y_test, y_pred))
            metrics['mse'] = float(mean_squared_error(y_test, y_pred))
            metrics['rmse'] = float(np.sqrt(metrics['mse']))
            metrics['mae'] = float(mean_absolute_error(y_test, y_pred))
            metrics['train_r2'] = float(r2_score(y_train, y_train_pred))
        
        # ============ 11. FEATURE IMPORTANCE ============
        feature_importance = []
        if hasattr(model, 'feature_importances_'):
            importance = model.feature_importances_
            feature_importance = [
                {'feature': available_features[i], 'importance': float(importance[i])}
                for i in range(len(available_features))
            ]
            feature_importance = sorted(feature_importance, key=lambda x: x['importance'], reverse=True)
            metrics['feature_importance'] = feature_importance
        
        # ============ 12. SAVE MODEL ============
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        model_path = MODEL_DIR / f'{model_id}.pkl'
        joblib.dump(model, model_path)
        logger.info(f"Model saved to: {model_path}")
        
        # ============ 13. EXPORT RESULTS AS CSV ============
        csv_export_path = CSV_EXPORT_DIR / f'model_{model_id}_results.csv'
        csv_export_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Create results DataFrame with original data + predictions
        results_df = df.copy()
        results_df['predicted'] = y_all_pred
        
        # Add probability for classification
        if hasattr(model, 'predict_proba'):
            try:
                proba = model.predict_proba(X_scaled)
                for i in range(proba.shape[1]):
                    class_name = f'prob_class_{i}'
                    if target_classes:
                        class_name = f'prob_{target_classes[i]}'
                    results_df[class_name] = proba[:, i]
            except:
                pass
        
        # Add target encoder mapping if available
        if target_classes:
            # Decode predictions to original labels
            results_df['predicted_label'] = [target_classes[int(p)] for p in y_all_pred]
        
        # Save the CSV
        results_df.to_csv(csv_export_path, index=False)
        logger.info(f"📊 Results CSV exported to: {csv_export_path}")
        
        # ============ 14. EXPORT METRICS AS CSV ============
        metrics_export_path = CSV_EXPORT_DIR / f'model_{model_id}_metrics.csv'
        
        # Create metrics DataFrame
        metrics_df = pd.DataFrame([
            {'metric': k, 'value': v} for k, v in metrics.items() 
            if not isinstance(v, (list, dict))
        ])
        metrics_df.to_csv(metrics_export_path, index=False)
        logger.info(f"📊 Metrics CSV exported to: {metrics_export_path}")
        
        # ============ 15. EXPORT FEATURE IMPORTANCE AS CSV ============
        if feature_importance:
            importance_export_path = CSV_EXPORT_DIR / f'model_{model_id}_importance.csv'
            importance_df = pd.DataFrame(feature_importance)
            importance_df.to_csv(importance_export_path, index=False)
            logger.info(f"📊 Feature importance CSV exported to: {importance_export_path}")
        
        # ============ 16. UPDATE DATABASE ============
        model_db.status = 'completed'
        model_db.accuracy = metrics.get('accuracy', metrics.get('r2_score', 0))
        model_db.precision = metrics.get('precision')
        model_db.recall = metrics.get('recall')
        model_db.f1_score = metrics.get('f1_score')
        model_db.file_path = str(model_path)
        model_db.training_time = time.time() - start_time
        model_db.metrics = metrics
        model_db.hyperparameters = model.get_params()
        model_db.save()
        
        # ============ 17. CREATE EXPORT RECORD ============
        from core.models import Export
        Export.objects.create(
            model=model_db,
            format='csv',
            file_path=str(csv_export_path)
        )
        
        # ============ 18. LOG RESULTS ============
        logger.info(f"Training completed for model {model_id}")
        if model_type == 'classification':
            logger.info(f"  Accuracy: {metrics.get('accuracy', 0):.4f}")
            logger.info(f"  Precision: {metrics.get('precision', 0):.4f}")
            logger.info(f"  Recall: {metrics.get('recall', 0):.4f}")
            logger.info(f"  F1 Score: {metrics.get('f1_score', 0):.4f}")
        else:
            logger.info(f"  R² Score: {metrics.get('r2_score', 0):.4f}")
            logger.info(f"  RMSE: {metrics.get('rmse', 0):.4f}")
        
        logger.info(f"  Training time: {model_db.training_time:.2f}s")
        logger.info(f"  CSV exports: {csv_export_path}")
        
        return {
            'success': True,
            'accuracy': metrics.get('accuracy', metrics.get('r2_score', 0)),
            'precision': metrics.get('precision'),
            'recall': metrics.get('recall'),
            'f1_score': metrics.get('f1_score'),
            'r2_score': metrics.get('r2_score'),
            'model_path': str(model_path),
            'csv_path': str(csv_export_path),
            'metrics_path': str(metrics_export_path),
            'training_time': model_db.training_time,
            'samples': len(df),
            'features': available_features,
            'metrics': metrics,
            'feature_importance': feature_importance
        }
        
    except Exception as e:
        logger.error(f"Training failed for model {model_id}: {str(e)}")
        import traceback
        logger.error(traceback.format_exc())
        
        try:
            from core.models import Model
            Model.objects.filter(id=model_id).update(
                status='failed',
                metrics={'error': str(e)}
            )
        except:
            pass
        
        return {
            'success': False,
            'error': str(e),
            'traceback': traceback.format_exc()
        }


def predict(model_id, features):
    """Make a prediction using a trained model"""
    try:
        from core.models import Model
        model_db = Model.objects.get(id=model_id)
        
        if model_db.status != 'completed':
            raise ValueError(f"Model {model_id} is not trained yet. Status: {model_db.status}")
        
        model_path = Path(model_db.file_path)
        if not model_path.exists():
            default_path = MODEL_DIR / f'{model_id}.pkl'
            if default_path.exists():
                model_path = default_path
            else:
                raise FileNotFoundError(f"Model file not found")
        
        model = joblib.load(model_path)
        features_array = np.array(features).reshape(1, -1)
        prediction = model.predict(features_array)
        
        return {
            'success': True,
            'prediction': prediction.tolist(),
            'model_id': model_id,
            'model_name': model_db.name,
            'model_type': model_db.model_type
        }
        
    except Exception as e:
        logger.error(f"Prediction failed for model {model_id}: {str(e)}")
        return {
            'success': False,
            'error': str(e),
            'model_id': model_id
        }