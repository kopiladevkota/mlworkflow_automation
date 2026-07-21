# backend/ml/auto_ml.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.cluster import KMeans
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    r2_score, mean_squared_error, mean_absolute_error,
    classification_report, confusion_matrix,
    silhouette_score, calinski_harabasz_score, davies_bouldin_score
)
import joblib
from pathlib import Path
import time
import logging

logger = logging.getLogger(__name__)

MODEL_DIR = Path(__file__).resolve().parent.parent / 'models' / 'saved'
CSV_EXPORT_DIR = Path(__file__).resolve().parent.parent / 'exports' / 'csv'


def train_model(model_id, dataset_path, target_column, model_type='classification', max_rows=10000):
    """
    Train a machine learning model with comprehensive preprocessing and metrics
    Supports: classification, regression, clustering
    """
    
    try:
        logger.info(f"Starting training for model {model_id}")
        start_time = time.time()
        
        # Create export directory
        CSV_EXPORT_DIR.mkdir(parents=True, exist_ok=True)
        
        # ============ 1. LOAD AND PREPARE DATA ============
        df = pd.read_csv(dataset_path, low_memory=False)
        logger.info(f"Loaded dataset with {len(df)} rows and {len(df.columns)} columns")
        
        if len(df) > max_rows:
            df = df.sample(n=max_rows, random_state=42)
            logger.info(f"Sampled {max_rows} rows from dataset")
        
        # ============ 2. GET MODEL AND FEATURES ============
        from core.models import Model
        model_db = Model.objects.get(id=model_id)
        features = model_db.features.copy()
        
        # Remove target from features if present (prevents data leakage)
        if target_column in features:
            features.remove(target_column)
            logger.warning(f"Removed target '{target_column}' from features")
        
        # Validate features exist in dataset
        available_features = [f for f in features if f in df.columns]
        if not available_features:
            raise ValueError(
                f"None of the features {features} found in dataset. "
                f"Available columns: {df.columns.tolist()}"
            )
        
        if target_column not in df.columns:
            raise ValueError(f"Target column '{target_column}' not found in dataset")
        
        # ============ 3. DETECT ACTUAL PROBLEM TYPE ============
        # Check if target is categorical
        target_unique = df[target_column].nunique()
        target_is_categorical = (df[target_column].dtype == 'object' or target_unique < 20)
        
        # Auto-detect and fix wrong model type
        actual_type = model_type
        if model_type == 'clustering':
            # Clustering doesn't use target for training
            pass
        elif target_is_categorical and model_type == 'regression':
            logger.warning(f"⚠️ Target is categorical ({target_unique} unique) but model type is regression. Switching to classification.")
            actual_type = 'classification'
        elif not target_is_categorical and model_type == 'classification':
            logger.warning(f"⚠️ Target is numeric with {target_unique} unique values but model type is classification. Switching to regression.")
            actual_type = 'regression'
        
        # ============ 4. PREPARE DATA ============
        X = df[available_features].copy()
        y = df[target_column].copy()
        
        # ============ 5. HANDLE CATEGORICAL FEATURES ============
        categorical_cols = X.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            if X[col].isnull().sum() > 0:
                X[col] = X[col].fillna(X[col].mode()[0] if not X[col].mode().empty else 'Unknown')
            X[col] = X[col].astype('category').cat.codes
        
        # ============ 6. HANDLE NUMERIC MISSING VALUES ============
        numeric_cols = X.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            if X[col].isnull().sum() > 0:
                X[col] = X[col].fillna(X[col].mean())
        
        # ============ 7. ENCODE TARGET ============
        target_encoder = None
        if actual_type != 'clustering':
            if target_is_categorical or y.dtype == 'object':
                target_encoder = LabelEncoder()
                y_encoded = target_encoder.fit_transform(y.astype(str))
                target_classes = target_encoder.classes_.tolist()
                logger.info(f"Target classes: {target_classes}")
            else:
                y_encoded = y
                target_classes = None
        else:
            y_encoded = y
            target_classes = None
        
        # ============ 8. SCALE FEATURES ============
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # ============ 9. SPLIT DATA ============
        if len(X) < 10:
            raise ValueError(f"Not enough data. Found {len(X)} rows, need at least 10")
        
        test_size = 0.2 if len(X) > 20 else 0.3
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y_encoded, test_size=test_size, random_state=42
        )
        logger.info(f"Training set: {len(X_train)} rows, Test set: {len(X_test)} rows")
        
        # ============ 10. TRAIN MODEL BASED ON TYPE ============
        metrics = {}
        
        if actual_type == 'clustering':
            # ============ CLUSTERING ============
            n_clusters = min(10, len(np.unique(y)) if len(np.unique(y)) > 1 else 3)
            model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
            model.fit(X_train)
            
            # Predict clusters
            y_pred = model.predict(X_test)
            y_all_pred = model.predict(X_scaled)
            
            # Clustering metrics
            try:
                silhouette = silhouette_score(X_scaled, model.labels_)
                calinski = calinski_harabasz_score(X_scaled, model.labels_)
                davies = davies_bouldin_score(X_scaled, model.labels_)
                
                metrics = {
                    'n_clusters': n_clusters,
                    'silhouette_score': float(silhouette),
                    'calinski_harabasz_score': float(calinski),
                    'davies_bouldin_score': float(davies),
                    'inertia': float(model.inertia_)
                }
                logger.info(f"📊 Clustering Metrics:")
                logger.info(f"  Silhouette Score: {silhouette:.4f}")
                logger.info(f"  Calinski-Harabasz: {calinski:.2f}")
                logger.info(f"  Davies-Bouldin: {davies:.4f}")
            except Exception as e:
                logger.warning(f"Could not calculate all clustering metrics: {e}")
                metrics = {'n_clusters': n_clusters, 'inertia': float(model.inertia_)}
            
            # Save model
            model_path = MODEL_DIR / f'{model_id}.pkl'
            joblib.dump(model, model_path)
            
            # Update database
            model_db.status = 'completed'
            model_db.accuracy = metrics.get('silhouette_score', 0)
            model_db.file_path = str(model_path)
            model_db.training_time = time.time() - start_time
            model_db.metrics = metrics
            model_db.save()
            
            # Export results
            results_df = df.copy()
            results_df['cluster'] = y_all_pred
            results_df.to_csv(CSV_EXPORT_DIR / f'model_{model_id}_results.csv', index=False)
            
            logger.info(f"Training completed for model {model_id} (Clustering)")
            logger.info(f"  Silhouette Score: {metrics.get('silhouette_score', 0):.4f}")
            logger.info(f"  Training time: {model_db.training_time:.2f}s")
            
            return {
                'success': True,
                'accuracy': metrics.get('silhouette_score', 0),
                'model_path': str(model_path),
                'training_time': model_db.training_time,
                'samples': len(df),
                'metrics': metrics,
                'model_type': 'clustering'
            }
        
        # ============ CLASSIFICATION ============
        elif actual_type == 'classification':
            model = RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1
            )
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            y_train_pred = model.predict(X_train)
            y_all_pred = model.predict(X_scaled)
            
            # Classification metrics
            metrics['accuracy'] = float(accuracy_score(y_test, y_pred))
            metrics['precision'] = float(precision_score(y_test, y_pred, average='weighted', zero_division=0))
            metrics['recall'] = float(recall_score(y_test, y_pred, average='weighted', zero_division=0))
            metrics['f1_score'] = float(f1_score(y_test, y_pred, average='weighted', zero_division=0))
            metrics['train_accuracy'] = float(accuracy_score(y_train, y_train_pred))
            
            try:
                metrics['classification_report'] = classification_report(y_test, y_pred, output_dict=True)
            except:
                pass
            
            logger.info(f"  Accuracy: {metrics['accuracy']:.4f}")
            logger.info(f"  Precision: {metrics['precision']:.4f}")
            logger.info(f"  Recall: {metrics['recall']:.4f}")
            logger.info(f"  F1 Score: {metrics['f1_score']:.4f}")
        
        # ============ REGRESSION ============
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
            y_pred = model.predict(X_test)
            y_train_pred = model.predict(X_train)
            y_all_pred = model.predict(X_scaled)
            
            # Regression metrics
            metrics['r2_score'] = float(r2_score(y_test, y_pred))
            metrics['mse'] = float(mean_squared_error(y_test, y_pred))
            metrics['rmse'] = float(np.sqrt(metrics['mse']))
            metrics['mae'] = float(mean_absolute_error(y_test, y_pred))
            metrics['train_r2'] = float(r2_score(y_train, y_train_pred))
            
            logger.info(f"  R² Score: {metrics['r2_score']:.4f}")
            logger.info(f"  RMSE: {metrics['rmse']:.4f}")
            logger.info(f"  MAE: {metrics['mae']:.4f}")
        
        # ============ FEATURE IMPORTANCE ============
        feature_importance = []
        if hasattr(model, 'feature_importances_'):
            importance = model.feature_importances_
            feature_importance = [
                {'feature': available_features[i], 'importance': float(importance[i])}
                for i in range(len(available_features))
            ]
            feature_importance = sorted(feature_importance, key=lambda x: x['importance'], reverse=True)
            metrics['feature_importance'] = feature_importance
            logger.info(f"📊 Top features: {[f['feature'] for f in feature_importance[:3]]}")
        
        # ============ SAVE MODEL ============
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        model_path = MODEL_DIR / f'{model_id}.pkl'
        joblib.dump(model, model_path)
        logger.info(f"Model saved to: {model_path}")
        
        # ============ EXPORT RESULTS ============
        results_df = df.copy()
        results_df['predicted'] = y_all_pred
        
        # Add probability for classification
        if hasattr(model, 'predict_proba'):
            try:
                proba = model.predict_proba(X_scaled)
                for i in range(proba.shape[1]):
                    class_name = f'prob_class_{i}'
                    if target_encoder and target_classes:
                        class_name = f'prob_{target_classes[i]}'
                    results_df[class_name] = proba[:, i]
            except:
                pass
        
        # Save CSVs
        results_df.to_csv(CSV_EXPORT_DIR / f'model_{model_id}_results.csv', index=False)
        logger.info(f"📊 Results CSV exported")
        
        metrics_df = pd.DataFrame([
            {'metric': k, 'value': v} for k, v in metrics.items() 
            if not isinstance(v, (list, dict, np.ndarray))
        ])
        metrics_df.to_csv(CSV_EXPORT_DIR / f'model_{model_id}_metrics.csv', index=False)
        
        if feature_importance:
            importance_df = pd.DataFrame(feature_importance)
            importance_df.to_csv(CSV_EXPORT_DIR / f'model_{model_id}_importance.csv', index=False)
        
        # ============ UPDATE DATABASE ============
        model_db.status = 'completed'
        if actual_type == 'classification':
            model_db.accuracy = metrics.get('accuracy', 0)
            model_db.precision = metrics.get('precision')
            model_db.recall = metrics.get('recall')
            model_db.f1_score = metrics.get('f1_score')
        else:
            model_db.accuracy = metrics.get('r2_score', 0)
            model_db.precision = None
            model_db.recall = None
            model_db.f1_score = None
        
        model_db.file_path = str(model_path)
        model_db.training_time = time.time() - start_time
        model_db.metrics = metrics
        model_db.save()
        
        # ============ LOG COMPLETION ============
        logger.info(f"Training completed for model {model_id}")
        if actual_type == 'classification':
            logger.info(f"  Accuracy: {metrics.get('accuracy', 0):.4f}")
            logger.info(f"  Precision: {metrics.get('precision', 0):.4f}")
            logger.info(f"  Recall: {metrics.get('recall', 0):.4f}")
            logger.info(f"  F1 Score: {metrics.get('f1_score', 0):.4f}")
        elif actual_type == 'regression':
            logger.info(f"  R² Score: {metrics.get('r2_score', 0):.4f}")
            logger.info(f"  RMSE: {metrics.get('rmse', 0):.4f}")
        
        logger.info(f"  Training time: {model_db.training_time:.2f}s")
        
        return {
            'success': True,
            'accuracy': model_db.accuracy,
            'precision': model_db.precision,
            'recall': model_db.recall,
            'f1_score': model_db.f1_score,
            'model_path': str(model_path),
            'training_time': model_db.training_time,
            'samples': len(df),
            'metrics': metrics,
            'model_type': actual_type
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
            'error': str(e)
        }


def predict(model_id, features):
    """Make a prediction using a trained model"""
    try:
        from core.models import Model
        model_db = Model.objects.get(id=model_id)
        
        if model_db.status != 'completed':
            raise ValueError(f"Model {model_id} is not trained yet.")
        
        model_path = Path(model_db.file_path)
        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found")
        
        model = joblib.load(model_path)
        features_array = np.array(features).reshape(1, -1)
        prediction = model.predict(features_array)
        
        return {
            'success': True,
            'prediction': prediction.tolist(),
            'model_id': model_id,
            'model_name': model_db.name,
        }
        
    except Exception as e:
        logger.error(f"Prediction failed for model {model_id}: {str(e)}")
        return {
            'success': False,
            'error': str(e),
            'model_id': model_id
        }