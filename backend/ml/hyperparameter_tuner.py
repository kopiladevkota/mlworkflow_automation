# backend/ml/hyperparameter_tuner.py
from sklearn.model_selection import GridSearchCV
from typing import Dict, Any, Tuple, Optional, List
import numpy as np

class HyperparameterTuner:
    """AI-powered hyperparameter tuning"""
    
    def __init__(self):
        self.best_params: Dict[str, Any] = {}
        self.tuning_history: List[Dict[str, Any]] = []
    
    def tune(self, model, X_train, y_train, param_grid: Optional[Dict[str, list]] = None) -> Tuple[Any, Dict[str, Any]]:
        """Tune hyperparameters using AI"""
        
        if model is None:
            raise ValueError("Model is None. Cannot tune hyperparameters.")
        
        if param_grid is None:
            param_grid = self._get_default_param_grid(model)
        
        # Use GridSearchCV for tuning
        if param_grid:
            try:
                grid_search = GridSearchCV(model, param_grid, cv=3, scoring='accuracy', n_jobs=-1)
                grid_search.fit(X_train, y_train)
                best_model = grid_search.best_estimator_
                best_params = grid_search.best_params_
                self.tuning_history.append({'params': best_params, 'score': grid_search.best_score_})
            except Exception as e:
                print(f"GridSearch failed: {e}. Using default model.")
                best_model = model
                best_params = {}
        else:
            best_model = model
            best_params = {}
        
        self.best_params = best_params
        
        return best_model, {
            'best_params': best_params,
            'n_trials': len(self.tuning_history),
            'recommendation': self._generate_recommendation(best_params)
        }
    
    def _get_default_param_grid(self, model) -> Dict[str, list]:
        """Get default parameter grid for common models"""
        
        model_name = model.__class__.__name__
        
        default_grids = {
            'RandomForestClassifier': {
                'n_estimators': [50, 100],
                'max_depth': [3, 5, None],
                'min_samples_split': [2, 5]
            },
            'RandomForestRegressor': {
                'n_estimators': [50, 100],
                'max_depth': [3, 5, None],
                'min_samples_split': [2, 5]
            },
            'GradientBoostingClassifier': {
                'n_estimators': [50, 100],
                'learning_rate': [0.01, 0.1],
                'max_depth': [3, 5]
            },
            'GradientBoostingRegressor': {
                'n_estimators': [50, 100],
                'learning_rate': [0.01, 0.1],
                'max_depth': [3, 5]
            }
        }
        
        return default_grids.get(model_name, {})
    
    def _generate_recommendation(self, best_params: Dict[str, Any]) -> str:
        """Generate recommendation about hyperparameters"""
        
        if not best_params:
            return "No hyperparameters were tuned. Using default parameters."
        
        return f"Best hyperparameters found: {best_params}"