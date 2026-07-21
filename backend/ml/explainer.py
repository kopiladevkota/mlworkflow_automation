import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, r2_score, mean_squared_error
from typing import Dict, List, Any, Optional, Union
import shap

class ModelExplainer:
    """AI-powered model explanations"""
    
    def __init__(self):
        self.explanation: Dict[str, Any] = {}
    
    def evaluate(self, model, X_test, y_test, y_pred, problem_type: str) -> Dict[str, Any]:
        """Evaluate model performance"""
        
        if problem_type == 'classification':
            return {
                'accuracy': float(accuracy_score(y_test, y_pred)),
                'classification_report': classification_report(y_test, y_pred, output_dict=True)
            }
        else:
            return {
                'r2_score': float(r2_score(y_test, y_pred)),
                'mse': float(mean_squared_error(y_test, y_pred)),
                'rmse': float(np.sqrt(mean_squared_error(y_test, y_pred)))
            }
    
    def explain(self, model, X_train, X_test, y_test, y_pred, feature_names: List[str]) -> Dict[str, Any]:
        """Explain model predictions using SHAP"""
        
        explanation: Dict[str, Any] = {}
        
        # Feature importance (for tree-based models)
        if hasattr(model, 'feature_importances_'):
            importance = model.feature_importances_
            sorted_idx = np.argsort(importance)[::-1]
            
            explanation['feature_importance'] = [
                {'feature': feature_names[i], 'importance': float(importance[i])}
                for i in sorted_idx[:5] if i < len(feature_names)
            ]
        
        # SHAP explanations (if shape is not too large)
        try:
            if X_train.shape[1] <= 20 and X_train.shape[0] <= 1000:
                explainer = shap.TreeExplainer(model)
                shap_values = explainer.shap_values(X_test[:100])
                
                if isinstance(shap_values, list):
                    shap_values = shap_values[0]
                
                explanation['shap_values'] = shap_values.tolist()
        except Exception as e:
            explanation['shap_error'] = str(e)
        
        return explanation