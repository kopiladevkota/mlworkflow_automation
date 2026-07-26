# backend/ml/auto_ml.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.preprocessing import LabelEncoder, StandardScaler, RobustScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    r2_score, mean_squared_error, mean_absolute_error,
    classification_report, confusion_matrix
)
from sklearn.feature_selection import VarianceThreshold
import joblib
from pathlib import Path
import time
import logging
import os

logger = logging.getLogger(__name__)

MODEL_DIR = Path(__file__).resolve().parent.parent / 'models' / 'saved'
CSV_EXPORT_DIR = Path(__file__).resolve().parent.parent / 'exports' / 'csv'


def train_model(model_id, dataset_path, target_column, model_type='classification', max_rows=10000):
    """
    Train a machine learning model with improved accuracy techniques
    
    Args:
        model_id: ID of the model in database
        dataset_path: Path to CSV dataset
        target_column: Name of target column
        model_type: 'classification' or 'regression' or 'clustering'
        max_rows: Maximum rows to use for training
    
    Returns:
        dict: Training results with all metrics
    """
    
    try:
        logger.info(f"🚀 Starting enhanced training for model {model_id}")
        start_time = time.time()
        
        # Create export directory
        CSV_EXPORT_DIR.mkdir(parents=True, exist_ok=True)
        
        # ============ 1. LOAD DATA ============
        df = pd.read_csv(dataset_path, low_memory=False)
        logger.info(f"📊 Loaded {len(df)} rows, {len(df.columns)} columns")
        
        if len(df) > max_rows:
            df = df.sample(n=max_rows, random_state=42)
            logger.info(f"📊 Sampled {max_rows} rows")
        
        # ============ 2. GET MODEL CONFIG ============
        from core.models import Model
        model_db = Model.objects.get(id=model_id)
        features = model_db.features.copy()
        
        # Remove target from features
        if target_column in features:
            features.remove(target_column)
            logger.info(f"🎯 Removed target from features")
        
        # Validate features
        available_features = [f for f in features if f in df.columns]
        if not available_features:
            raise ValueError(f"No valid features found. Available: {df.columns.tolist()}")
        
        if target_column not in df.columns:
            raise ValueError(f"Target '{target_column}' not in dataset")
        
        # ============ 3. DATA PREPROCESSING ============
        X = df[available_features].copy()
        y = df[target_column].copy()
        
        # Auto-detect problem type
        target_unique = y.nunique()
        is_categorical = (y.dtype == 'object' or target_unique < 20)
        
        if is_categorical and model_type == 'regression':
            logger.warning(f"⚠️ Target is categorical, switching to classification")
            model_type = 'classification'
        elif not is_categorical and model_type == 'classification':
            logger.warning(f"⚠️ Target is numeric ({target_unique} unique), switching to regression")
            model_type = 'regression'
        
        # ============ 4. ENCODE CATEGORICAL FEATURES ============
        categorical_cols = X.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            X[col] = X[col].astype('category').cat.codes
        
        # ============ 5. HANDLE MISSING VALUES ============
        for col in X.columns:
            if X[col].isnull().sum() > 0:
                if X[col].dtype in ['int64', 'float64']:
                    X[col].fillna(X[col].median(), inplace=True)
                else:
                    X[col].fillna(X[col].mode()[0] if not X[col].mode().empty else 0, inplace=True)
        
        # ============ 6. ENCODE TARGET ============
        target_encoder = None
        target_classes = None
        if is_categorical or y.dtype == 'object':
            target_encoder = LabelEncoder()
            y_encoded = target_encoder.fit_transform(y.astype(str))
            target_classes = target_encoder.classes_.tolist()
            logger.info(f"🎯 Target classes: {target_classes}")
        else:
            y_encoded = y
        
        # ============ 7. FEATURE SCALING ============
        scaler = RobustScaler()  # More robust than StandardScaler
        X_scaled = scaler.fit_transform(X)
        
        # ============ 8. HANDLE IMBALANCED DATA ============
        if model_type == 'classification':
            class_counts = pd.Series(y_encoded).value_counts()
            logger.info(f"📊 Class distribution: {class_counts.to_dict()}")
            min_class_count = class_counts.min()
            max_class_count = class_counts.max()
            imbalance_ratio = max_class_count / min_class_count if min_class_count > 0 else 0
            
            if imbalance_ratio > 3:
                logger.warning(f"⚠️ Imbalanced dataset detected (ratio: {imbalance_ratio:.2f})")
        
        # ============ 9. FEATURE SELECTION ============
        selector = VarianceThreshold(threshold=0.01)
        X_selected = selector.fit_transform(X_scaled)
        logger.info(f"🔍 Selected {X_selected.shape[1]} of {X_scaled.shape[1]} features after variance threshold")
        
        # ============ 10. SPLIT DATA ============
        if len(X) < 20:
            test_size = 0.3
        else:
            test_size = 0.2
        
        stratify_param = y_encoded if model_type == 'classification' else None
        X_train, X_test, y_train, y_test = train_test_split(
            X_selected, y_encoded, test_size=test_size, random_state=42, 
            stratify=stratify_param
        )
        logger.info(f"📊 Train: {len(X_train)}, Test: {len(X_test)}")
        
        # ============ 11. TRAIN WITH MULTIPLE MODELS ============
        best_model = None
        best_score = -np.inf
        best_model_name = ""
        all_scores = {}
        
        if model_type == 'classification':
            # Classification models with class_weight
            models = {
                'Random Forest': RandomForestClassifier(
                    n_estimators=200,
                    max_depth=10,
                    min_samples_split=5,
                    min_samples_leaf=2,
                    class_weight='balanced',
                    random_state=42,
                    n_jobs=-1
                ),
                'Gradient Boosting': GradientBoostingClassifier(
                    n_estimators=150,
                    learning_rate=0.05,
                    max_depth=5,
                    random_state=42
                ),
            }
            
            for name, model in models.items():
                try:
                    model.fit(X_train, y_train)
                    score = model.score(X_test, y_test)
                    all_scores[name] = score
                    logger.info(f"📈 {name}: {score:.4f}")
                    
                    if score > best_score:
                        best_score = score
                        best_model = model
                        best_model_name = name
                except Exception as e:
                    logger.warning(f"⚠️ {name} failed: {e}")
                    all_scores[name] = 0
        
        else:  # regression
            models = {
                'Random Forest': RandomForestRegressor(
                    n_estimators=200,
                    max_depth=10,
                    min_samples_split=5,
                    min_samples_leaf=2,
                    random_state=42,
                    n_jobs=-1
                ),
                'Gradient Boosting': GradientBoostingRegressor(
                    n_estimators=150,
                    learning_rate=0.05,
                    max_depth=5,
                    random_state=42
                )
            }
            
            for name, model in models.items():
                try:
                    model.fit(X_train, y_train)
                    score = model.score(X_test, y_test)
                    all_scores[name] = score
                    logger.info(f"📈 {name}: {score:.4f}")
                    
                    if score > best_score:
                        best_score = score
                        best_model = model
                        best_model_name = name
                except Exception as e:
                    logger.warning(f"⚠️ {name} failed: {e}")
                    all_scores[name] = -np.inf
        
        # Fallback if no model worked
        if best_model is None:
            logger.warning("⚠️ No model worked, using simple fallback")
            if model_type == 'classification':
                best_model = RandomForestClassifier(n_estimators=100, random_state=42)
            else:
                best_model = RandomForestRegressor(n_estimators=100, random_state=42)
            best_model.fit(X_train, y_train)
            best_score = best_model.score(X_test, y_test)
            best_model_name = "Random Forest (Fallback)"
            all_scores['Random Forest (Fallback)'] = best_score
        
        # ============ 12. CROSS-VALIDATION ============
        try:
            if model_type == 'classification':
                cv_scores = cross_val_score(best_model, X_selected, y_encoded, cv=5, scoring='accuracy')
            else:
                cv_scores = cross_val_score(best_model, X_selected, y_encoded, cv=5, scoring='r2')
            logger.info(f"📊 Cross-validation scores: {cv_scores}")
            logger.info(f"📊 CV mean: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
        except Exception as e:
            cv_scores = np.array([best_score])
            logger.warning(f"⚠️ Cross-validation failed: {e}")
        
        # ============ 13. MAKE PREDICTIONS ============
        y_pred = best_model.predict(X_test)
        y_train_pred = best_model.predict(X_train)
        y_all_pred = best_model.predict(X_selected)
        
        # ============ 14. CALCULATE METRICS ============
        metrics = {
            'best_model': best_model_name,
            'cv_scores': cv_scores.tolist() if hasattr(cv_scores, 'tolist') else [float(cv_scores)]
        }
        
        if model_type == 'classification':
            metrics['accuracy'] = float(accuracy_score(y_test, y_pred))
            metrics['precision'] = float(precision_score(y_test, y_pred, average='weighted', zero_division=0))
            metrics['recall'] = float(recall_score(y_test, y_pred, average='weighted', zero_division=0))
            metrics['f1_score'] = float(f1_score(y_test, y_pred, average='weighted', zero_division=0))
            metrics['train_accuracy'] = float(best_model.score(X_train, y_train))
            
            # Confusion matrix
            try:
                metrics['confusion_matrix'] = confusion_matrix(y_test, y_pred).tolist()
            except:
                pass
                
            # Classification report
            try:
                metrics['classification_report'] = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
            except:
                pass
        else:
            metrics['r2_score'] = float(r2_score(y_test, y_pred))
            metrics['mse'] = float(mean_squared_error(y_test, y_pred))
            metrics['rmse'] = float(np.sqrt(metrics['mse']))
            metrics['mae'] = float(mean_absolute_error(y_test, y_pred))
            metrics['train_r2'] = float(best_model.score(X_train, y_train))
        
        # ============ 15. FEATURE IMPORTANCE ============
        feature_importance = []
        if hasattr(best_model, 'feature_importances_'):
            importance = best_model.feature_importances_
            feature_importance = [
                {'feature': available_features[i], 'importance': float(importance[i])}
                for i in range(len(available_features))
            ]
            feature_importance = sorted(feature_importance, key=lambda x: x['importance'], reverse=True)
            metrics['feature_importance'] = feature_importance
            logger.info(f"📊 Top features: {[f['feature'] for f in feature_importance[:5]]}")
        
        # ============ 16. EXPORT RESULTS ============
        # Results CSV with predictions
        results_df = df.copy()
        results_df['predicted'] = y_all_pred
        
        # Add probability for classification
        if hasattr(best_model, 'predict_proba'):
            try:
                proba = best_model.predict_proba(X_selected)
                for i in range(proba.shape[1]):
                    class_name = f'prob_class_{i}'
                    if target_encoder and target_classes:
                        class_name = f'prob_{target_classes[i]}'
                    results_df[class_name] = proba[:, i]
            except:
                pass
        
        # Save results CSV
        results_df.to_csv(CSV_EXPORT_DIR / f'model_{model_id}_results.csv', index=False)
        logger.info(f"📊 Results CSV exported")
        
        # Metrics CSV
        metrics_df = pd.DataFrame([
            {'metric': k, 'value': v} for k, v in metrics.items() 
            if not isinstance(v, (list, dict, np.ndarray))
        ])
        metrics_df.to_csv(CSV_EXPORT_DIR / f'model_{model_id}_metrics.csv', index=False)
        
        # Feature importance CSV
        if feature_importance:
            importance_df = pd.DataFrame(feature_importance)
            importance_df.to_csv(CSV_EXPORT_DIR / f'model_{model_id}_importance.csv', index=False)
        
        # ============ 17. SAVE MODEL ============
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        model_path = MODEL_DIR / f'{model_id}.pkl'
        
        # Save everything needed for prediction as a dictionary
        model_data = {
            'model': best_model,
            'scaler': scaler,
            'selector': selector,
            'feature_names': available_features,
            'target_encoder': target_encoder,
            'model_type': model_type,
            'target_column': target_column
        }
        joblib.dump(model_data, model_path)
        logger.info(f"💾 Model saved to: {model_path}")
        
        # ============ 18. UPDATE DATABASE ============
        model_db.status = 'completed'
        if model_type == 'classification':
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
        model_db.hyperparameters = best_model.get_params()
        model_db.save()
        
        # ============ 19. LOG RESULTS ============
        logger.info(f"✅ Training completed for {model_db.name}")
        logger.info(f"📊 Best Model: {best_model_name} (Score: {best_score:.4f})")
        logger.info(f"⏱️ Training time: {model_db.training_time:.2f}s")
        
        return {
            'success': True,
            'accuracy': model_db.accuracy,
            'precision': model_db.precision,
            'recall': model_db.recall,
            'f1_score': model_db.f1_score,
            'best_model': best_model_name,
            'model_path': str(model_path),
            'training_time': model_db.training_time,
            'metrics': metrics,
            'model_type': model_type,
            'feature_importance': feature_importance
        }
        
    except Exception as e:
        logger.error(f"❌ Training failed: {str(e)}")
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
    """
    Make a prediction using a trained model
    
    Args:
        model_id: ID of the trained model
        features: List of feature values in the same order as training
    
    Returns:
        dict: Prediction result
    """
    try:
        from core.models import Model
        import joblib
        import numpy as np
        from pathlib import Path
        
        model_db = Model.objects.get(id=model_id)
        
        if model_db.status != 'completed':
            return {
                'success': False,
                'error': f"Model {model_id} is not trained yet. Status: {model_db.status}",
                'model_id': model_id
            }
        
        # Check if model file exists
        model_path = Path(model_db.file_path)
        if not model_path.exists():
            # Try default location
            default_path = MODEL_DIR / f'{model_id}.pkl'
            if default_path.exists():
                model_path = default_path
                logger.info(f"Found model at default location: {default_path}")
            else:
                return {
                    'success': False,
                    'error': f"Model file not found: {model_path}",
                    'model_id': model_id,
                    'model_name': model_db.name
                }
        
        # Load the saved file
        loaded_data = joblib.load(model_path)
        
        # Check if it's a dictionary (new format) or a model object (old format)
        if isinstance(loaded_data, dict):
            # New format - dictionary with all components
            model = loaded_data.get('model')
            scaler = loaded_data.get('scaler')
            selector = loaded_data.get('selector')
            feature_names = loaded_data.get('feature_names', [])
            target_encoder = loaded_data.get('target_encoder')
            model_type = loaded_data.get('model_type', 'classification')
        else:
            # Old format - just the model object
            model = loaded_data
            scaler = None
            selector = None
            feature_names = model_db.features or []
            target_encoder = None
            model_type = model_db.model_type or 'classification'
            logger.warning(f"⚠️ Model {model_id} is in old format. Please retrain for better results.")
        
        # Validate features
        if not isinstance(features, list):
            return {
                'success': False,
                'error': f"Features must be a list, got {type(features).__name__}",
                'model_id': model_id,
                'model_name': model_db.name
            }
        
        # Process features - convert to appropriate types
        processed_features = []
        for i, f in enumerate(features):
            # Try to convert to float
            try:
                processed_features.append(float(f))
            except (ValueError, TypeError):
                # If it's a string (categorical), keep as is
                processed_features.append(str(f))
        
        # Validate feature count
        expected_count = len(feature_names)
        if expected_count > 0 and len(processed_features) != expected_count:
            return {
                'success': False,
                'error': f"Expected {expected_count} features, got {len(processed_features)}. Required: {', '.join(feature_names)}",
                'model_id': model_id,
                'model_name': model_db.name,
                'required_features': feature_names,
                'provided_features': processed_features
            }
        
        # Convert to numpy array
        features_array = np.array(processed_features).reshape(1, -1)
        
        # Apply scaling if available
        if scaler:
            try:
                features_scaled = scaler.transform(features_array)
            except Exception as e:
                logger.warning(f"Scaling failed: {e}, using raw features")
                features_scaled = features_array
        else:
            features_scaled = features_array
        
        # Apply feature selection if available
        if selector:
            try:
                features_selected = selector.transform(features_scaled)
            except Exception as e:
                logger.warning(f"Feature selection failed: {e}, using all features")
                features_selected = features_scaled
        else:
            features_selected = features_scaled
        
        # Make prediction
        try:
            prediction = model.predict(features_selected)
        except Exception as e:
            logger.warning(f"Prediction with processed features failed: {e}, trying raw features")
            try:
                prediction = model.predict(np.array(processed_features).reshape(1, -1))
            except Exception as e2:
                return {
                    'success': False,
                    'error': f"Prediction failed: {str(e2)}",
                    'model_id': model_id,
                    'model_name': model_db.name
                }
        
        # Get probability if available
        probability = None
        if hasattr(model, 'predict_proba'):
            try:
                proba = model.predict_proba(features_selected)
                probability = proba.tolist()
            except:
                pass
        
        # Decode if classification and target encoder exists
        if target_encoder and model_type == 'classification':
            try:
                decoded_prediction = target_encoder.inverse_transform(prediction.astype(int))
                prediction = decoded_prediction
            except Exception as e:
                logger.warning(f"Target decoding failed: {e}")
        
        return {
            'success': True,
            'prediction': prediction.tolist(),
            'probability': probability,
            'model_id': model_id,
            'model_name': model_db.name,
            'model_type': model_type,
            'features_used': feature_names,
            'feature_values': processed_features
        }
        
    except Exception as e:
        import traceback
        error_trace = traceback.format_exc()
        logger.error(f"Prediction failed for model {model_id}: {str(e)}")
        logger.error(error_trace)
        return {
            'success': False,
            'error': str(e),
            'model_id': model_id,
            'traceback': error_trace
        }


def load_model(model_id):
    """
    Load a trained model from file
    
    Args:
        model_id: ID of the model
    
    Returns:
        Loaded model object
    """
    from core.models import Model
    model_db = Model.objects.get(id=model_id)
    
    if not model_db.file_path:
        raise ValueError(f"Model {model_id} has no saved file")
    
    model_path = Path(model_db.file_path)
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    
    return joblib.load(model_path)


def get_model_info(model_id):
    """
    Get detailed information about a trained model
    
    Args:
        model_id: ID of the model
    
    Returns:
        dict: Model information
    """
    from core.models import Model
    model_db = Model.objects.get(id=model_id)
    
    return {
        'id': model_db.id,
        'name': model_db.name,
        'type': model_db.model_type,
        'status': model_db.status,
        'accuracy': model_db.accuracy,
        'precision': model_db.precision,
        'recall': model_db.recall,
        'f1_score': model_db.f1_score,
        'features': model_db.features,
        'target': model_db.target_column,
        'training_time': model_db.training_time,
        'created_at': model_db.created_at,
        'metrics': model_db.metrics,
        'file_path': model_db.file_path
    }