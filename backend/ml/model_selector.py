# backend/ml/model_selector.py
import numpy as np
from typing import Dict, List, Any, Tuple, Optional
from sklearn.ensemble import (
    RandomForestClassifier, RandomForestRegressor,
    GradientBoostingClassifier, GradientBoostingRegressor,
    AdaBoostClassifier, AdaBoostRegressor
)
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.svm import SVC, SVR
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor

class ModelSelector:
    """AI-powered model selection"""
    
    def __init__(self):
        self.models = {
            'classification': {
                'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
                'Gradient Boosting': GradientBoostingClassifier(random_state=42),
                'AdaBoost': AdaBoostClassifier(random_state=42),
                'Decision Tree': DecisionTreeClassifier(random_state=42),
                'KNN': KNeighborsClassifier(),
                'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42)
            },
            'regression': {
                'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
                'Gradient Boosting': GradientBoostingRegressor(random_state=42),
                'AdaBoost': AdaBoostRegressor(random_state=42),
                'Decision Tree': DecisionTreeRegressor(random_state=42),
                'KNN': KNeighborsRegressor(),
                'Linear Regression': LinearRegression()
            }
        }
        
        self.best_model = None
        self.model_scores: Dict[str, float] = {}
    
    def select_best_model(self, X_train, y_train, X_test, y_test, problem_type: str = 'classification') -> Tuple[Any, Dict[str, Any]]:
        """Select the best model using AI"""
        
        models_to_try = self.models.get(problem_type, self.models['classification'])
        best_score = -np.inf
        best_model = None
        scores: Dict[str, float] = {}
        
        for name, model in models_to_try.items():
            try:
                model.fit(X_train, y_train)
                score = model.score(X_test, y_test)
                scores[name] = float(score)
                
                if score > best_score:
                    best_score = score
                    best_model = model
            except Exception as e:
                print(f"Error training {name}: {e}")
                scores[name] = -np.inf
        
        # If no model worked, use Random Forest as fallback
        if best_model is None:
            print("⚠️ No models trained successfully. Using Random Forest as fallback.")
            if problem_type == 'classification':
                best_model = RandomForestClassifier(n_estimators=50, random_state=42)
            else:
                best_model = RandomForestRegressor(n_estimators=50, random_state=42)
            best_model.fit(X_train, y_train)
            best_score = best_model.score(X_test, y_test)
            scores['Random Forest (Fallback)'] = float(best_score)
        
        self.best_model = best_model
        self.model_scores = scores
        
        return best_model, {
            'best_model_name': max(scores.items(), key=lambda x: x[1])[0] if scores else 'Random Forest (Fallback)',
            'best_score': best_score,
            'all_scores': sorted(scores.items(), key=lambda x: x[1], reverse=True),
            'recommendation': self._generate_recommendation(scores)
        }
    
    def _generate_recommendation(self, scores: Dict[str, float]) -> str:
        """Generate AI recommendation about model choice"""
        
        if not scores:
            return "No models could be trained. Check your data."
        
        best_name, best_score = max(scores.items(), key=lambda x: x[1])
        
        if best_score > 0.95:
            return f"🎯 {best_name} performs excellently! (Score: {best_score:.2f})"
        elif best_score > 0.85:
            return f"✅ {best_name} performs well. (Score: {best_score:.2f})"
        elif best_score > 0.75:
            return f"📈 {best_name} shows decent performance. (Score: {best_score:.2f})"
        else:
            return f"⚠️ All models perform poorly. Try more data. Best: {best_name} (Score: {best_score:.2f})"