# backend/ml/ai_agent.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from typing import Dict, Any, Tuple, Optional, List
import json
import os

from .data_analyzer import AIDataAnalyzer
from .feature_engineer import FeatureEngineer
from .model_selector import ModelSelector
from .hyperparameter_tuner import HyperparameterTuner
from .explainer import ModelExplainer

class AIAgent:
    """Main AI Agent that automates the entire ML pipeline"""
    
    def __init__(self):
        self.data_analyzer = AIDataAnalyzer()
        self.feature_engineer = FeatureEngineer()
        self.model_selector = ModelSelector()
        self.hyperparameter_tuner = HyperparameterTuner()
        self.explainer = ModelExplainer()
        
        self.pipeline_report: Dict[str, Any] = {}
    
# backend/ml/ai_agent.py - Update the run method
def run(self, dataset_path: str, target_col: Optional[str] = None) -> Dict[str, Any]:
    """Run the complete AI-powered ML pipeline"""
    
    try:
        # 1. Load and analyze data
        df = pd.read_csv(dataset_path)
        
        # Handle small datasets
        if len(df) < 20:
            print(f"⚠️ Dataset has only {len(df)} rows. Using simpler model.")
        
        # 2. Feature engineering (simplified for small datasets)
        X = df.drop(columns=[target_col]) if target_col else df.iloc[:, :-1]
        y = df[target_col] if target_col else df.iloc[:, -1]
        
        # Convert to numeric if needed
        X = X.select_dtypes(include=[np.number])
        
        # Handle missing values
        X = X.fillna(X.mean())
        y = y.fillna(y.mode()[0] if y.dtype == 'object' else y.mean())
        
        # 3. Split data
        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # 4. Model selection with fallback
        from .model_selector import ModelSelector
        selector = ModelSelector()
        
        problem_type = 'classification' if len(np.unique(y)) < 10 else 'regression'
        best_model, model_results = selector.select_best_model(
            X_train, y_train, X_test, y_test, problem_type
        )
        
        if best_model is None:
            raise ValueError("No model could be trained. Check your data.")
        
        # 5. Hyperparameter tuning
        from .hyperparameter_tuner import HyperparameterTuner
        tuner = HyperparameterTuner()
        tuned_model, tuning_results = tuner.tune(best_model, X_train, y_train)
        
        # 6. Evaluate
        from .explainer import ModelExplainer
        explainer = ModelExplainer()
        y_pred = tuned_model.predict(X_test)
        evaluation = explainer.evaluate(tuned_model, X_test, y_test, y_pred, problem_type)
        
        # 7. Compile report
        self.pipeline_report = {
            'data_analysis': {'rows': len(df), 'columns': len(df.columns)},
            'model_selection': model_results,
            'hyperparameter_tuning': tuning_results,
            'evaluation': evaluation,
            'problem_type': problem_type,
            'target_column': target_col
        }
        
        return self.pipeline_report
        
    except Exception as e:
        print(f"Error in AI Agent: {str(e)}")
        raise
    
    def get_recommendation(self) -> str:
        """Generate natural language recommendation"""
        
        report = self.pipeline_report
        if not report:
            return "Run the pipeline first!"
        
        # Get key metrics
        best_model = report.get('model_selection', {}).get('best_model_name', 'Unknown')
        evaluation = report.get('evaluation', {})
        accuracy = evaluation.get('accuracy', 0)
        
        if 'accuracy' in evaluation:
            score = evaluation['accuracy']
            score_type = 'Accuracy'
        elif 'r2_score' in evaluation:
            score = evaluation['r2_score']
            score_type = 'R² Score'
        else:
            score = 0
            score_type = 'Score'
        
        recommendation = f"""
📊 **AI Pipeline Report**

🎯 **Problem Type:** {report.get('problem_type', 'Unknown')}
📈 **Best Model:** {best_model}
✅ **{score_type}:** {score:.2f}%

🔬 **Data Analysis:**
- Original features: {report.get('feature_engineering', {}).get('n_features_original', 0)}
- Engineered features: {report.get('feature_engineering', {}).get('n_features_final', 0)}
- New features created: {len(report.get('feature_engineering', {}).get('new_features', []))}

📝 **Recommendation:** {report.get('model_selection', {}).get('recommendation', 'No recommendation')}

**Key Features Used:**
{', '.join([f['feature'] for f in report.get('explanations', {}).get('feature_importance', [])[:3]]) if report.get('explanations', {}).get('feature_importance') else 'N/A'}

**Suggested Next Steps:**
1. {'✅ Model is ready for deployment' if score > 0.8 else '⚠️ Consider more feature engineering'}
2. {'🎯 Use this model for predictions' if score > 0.8 else '🔧 Try different algorithms'}
        """
        
        return recommendation