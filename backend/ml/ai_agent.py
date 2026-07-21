# backend/ml/ai_agent.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from typing import Dict, Any, Optional, List
import json
import os
import logging

logger = logging.getLogger(__name__)

from .data_analyzer import AIDataAnalyzer
from .feature_engineer import FeatureEngineer
from .model_selector import ModelSelector
from .hyperparameter_tuner import HyperparameterTuner
from .explainer import ModelExplainer


class AIAgent:
    """Main AI Agent that automates the entire ML pipeline with LLM integration"""
    
    def __init__(self):
        self.data_analyzer = AIDataAnalyzer()
        self.feature_engineer = FeatureEngineer()
        self.model_selector = ModelSelector()
        self.hyperparameter_tuner = HyperparameterTuner()
        self.explainer = ModelExplainer()
        
        # Try to initialize LLM, but don't fail if not available
        self.llm = None
        self.llm_available = False
        try:
            from .llm_connector import get_llm
            self.llm = get_llm()
            # Test if LLM is working
            test_result = self.llm.generate("Say 'LLM is working' in one sentence.")
            if "LLM is working" in test_result:
                self.llm_available = True
                logger.info("✅ LLM initialized successfully")
            else:
                logger.warning("⚠️ LLM test failed - continuing without LLM")
        except Exception as e:
            logger.warning(f"⚠️ LLM not available: {e}")
            self.llm = None
            self.llm_available = False
        
        self.pipeline_report: Dict[str, Any] = {}
        self.llm_insights: Dict[str, Any] = {
            'data_insights': "LLM insights unavailable. Please set API keys to enable.",
            'model_explanation': "LLM explanation unavailable. Please set API keys to enable.",
            'recommendations': ["Run the model and check metrics for insights"],
            'full_report': "LLM report unavailable. Please set API keys to enable."
        }
    
    def run(self, dataset_path: str, target_col: Optional[str] = None) -> Dict[str, Any]:
        """Run the complete AI-powered ML pipeline with LLM insights"""
        
        try:
            logger.info("🤖 AI Agent starting pipeline" + (" with LLM integration" if self.llm_available else ""))
            
            # ============ 1. LOAD AND ANALYZE DATA ============
            df = pd.read_csv(dataset_path)
            logger.info(f"📊 Loaded dataset with {len(df)} rows and {len(df.columns)} columns")
            
            # 2. Auto-detect target
            if target_col is None:
                numeric_cols = df.select_dtypes(include=[np.number]).columns
                if len(numeric_cols) > 0:
                    target_col = numeric_cols[-1]
                else:
                    target_col = df.columns[-1]
                logger.info(f"🎯 Auto-detected target column: {target_col}")
            
            # ============ 3. PREPARE DATA ============
            X = df.drop(columns=[target_col])
            y = df[target_col]
            
            # 4. Determine problem type based on target
            unique_targets = len(y.unique())
            if y.dtype == 'object' or unique_targets < 20:
                problem_type = 'classification'
            else:
                problem_type = 'regression'
            
            # ============ 5. LLM: Data Insights (with fallback) ============
            df_info = {
                'rows': len(df),
                'columns': len(df.columns),
                'features': X.columns.tolist(),
                'target': target_col,
                'problem_type': problem_type,
                'unique_targets': unique_targets
            }
            
            if self.llm_available:
                try:
                    logger.info("🤖 Getting LLM data insights...")
                    self.llm_insights['data_insights'] = self.llm.generate_insights(df_info)
                except Exception as e:
                    logger.error(f"LLM data insights failed: {e}")
                    self.llm_insights['data_insights'] = f"LLM insights unavailable: {str(e)}"
            else:
                logger.info("⏭️ Skipping LLM data insights (not available)")
            
            # ============ 6. HANDLE MISSING VALUES ============
            # Handle numeric columns
            numeric_cols = X.select_dtypes(include=[np.number]).columns
            for col in numeric_cols:
                if X[col].isnull().sum() > 0:
                    X[col] = X[col].fillna(X[col].mean())
                    logger.debug(f"Filled NaN in {col} with mean")
            
            # Handle categorical columns
            categorical_cols = X.select_dtypes(include=['object']).columns
            for col in categorical_cols:
                if X[col].isnull().sum() > 0:
                    X[col] = X[col].fillna(X[col].mode()[0] if not X[col].mode().empty else 'Unknown')
                # Encode categorical
                X[col] = X[col].astype('category').cat.codes
            
            # Encode target if categorical
            target_encoder = None
            if y.dtype == 'object' or problem_type == 'classification':
                from sklearn.preprocessing import LabelEncoder
                target_encoder = LabelEncoder()
                y_encoded = target_encoder.fit_transform(y.astype(str))
                logger.info(f"Target classes: {target_encoder.classes_}")
            else:
                y_encoded = y
            
            # ============ 7. SPLIT DATA ============
            if len(X) < 10:
                raise ValueError(f"Not enough data. Found {len(X)} rows, need at least 10")
            
            test_size = 0.2 if len(X) > 20 else 0.3
            X_train, X_test, y_train, y_test = train_test_split(
                X, y_encoded, test_size=test_size, random_state=42
            )
            logger.info(f"Training set: {len(X_train)} rows, Test set: {len(X_test)} rows")
            
            # ============ 8. MODEL SELECTION ============
            logger.info("🔄 Selecting best model...")
            best_model, model_results = self.model_selector.select_best_model(
                X_train, y_train, X_test, y_test, problem_type
            )
            
            if best_model is None:
                raise ValueError("No model could be trained")
            
            # ============ 9. HYPERPARAMETER TUNING ============
            logger.info("🔧 Tuning hyperparameters...")
            tuned_model, tuning_results = self.hyperparameter_tuner.tune(
                best_model, X_train, y_train
            )
            
            # ============ 10. MODEL EVALUATION ============
            y_pred = tuned_model.predict(X_test)
            evaluation = self.explainer.evaluate(
                tuned_model, X_test, y_test, y_pred, problem_type
            )
            
            # ============ 11. FEATURE IMPORTANCE ============
            feature_importance = []
            if hasattr(tuned_model, 'feature_importances_'):
                importance = tuned_model.feature_importances_
                feature_importance = [
                    {'feature': X.columns[i], 'importance': float(importance[i])}
                    for i in range(len(importance))
                ]
                feature_importance = sorted(feature_importance, key=lambda x: x['importance'], reverse=True)
                logger.info(f"📊 Top features: {[f['feature'] for f in feature_importance[:3]]}")
            
            # ============ 12. LLM: Model Explanation (with fallback) ============
            if self.llm_available:
                try:
                    logger.info("🤖 Generating LLM model explanation...")
                    self.llm_insights['model_explanation'] = self.llm.generate_model_explanation(
                        model_results['best_model_name'],
                        evaluation,
                        feature_importance
                    )
                except Exception as e:
                    logger.error(f"LLM model explanation failed: {e}")
                    self.llm_insights['model_explanation'] = f"LLM explanation unavailable: {str(e)}"
            
            # ============ 13. GENERATE RECOMMENDATIONS ============
            recommendations = [
                f"✅ Best model: {model_results['best_model_name']}",
                f"📊 {problem_type.title()} accuracy: {evaluation.get('accuracy', evaluation.get('r2_score', 0)):.4f}",
            ]
            
            if feature_importance:
                recommendations.append(f"💡 Top features: {', '.join([f['feature'] for f in feature_importance[:3]])}")
            
            if evaluation.get('accuracy', 0) < 0.7 and problem_type == 'classification':
                recommendations.append("⚠️ Consider collecting more data or feature engineering")
            elif evaluation.get('r2_score', 0) < 0.7 and problem_type == 'regression':
                recommendations.append("⚠️ Consider collecting more data or feature engineering")
            else:
                recommendations.append("✅ Model performance looks good! Consider deploying.")
            
            recommendations.append("🔄 Try different algorithms for comparison")
            self.llm_insights['recommendations'] = recommendations
            
            # ============ 14. LLM: Full Report (with fallback) ============
            if self.llm_available:
                try:
                    logger.info("🤖 Generating LLM report...")
                    self.llm_insights['full_report'] = self.llm.generate_report(
                        df_info,
                        model_results,
                        recommendations
                    )
                except Exception as e:
                    logger.error(f"LLM report generation failed: {e}")
                    self.llm_insights['full_report'] = self._generate_fallback_report(
                        df_info, model_results, evaluation, feature_importance
                    )
            else:
                self.llm_insights['full_report'] = self._generate_fallback_report(
                    df_info, model_results, evaluation, feature_importance
                )
            
            # ============ 15. COMPILE REPORT ============
            self.pipeline_report = {
                'data_analysis': df_info,
                'model_selection': model_results,
                'hyperparameter_tuning': tuning_results,
                'evaluation': evaluation,
                'feature_importance': feature_importance,
                'problem_type': problem_type,
                'target_column': target_col,
                'llm_insights': self.llm_insights
            }
            
            logger.info("✅ AI Pipeline completed successfully!")
            return self.pipeline_report
            
        except Exception as e:
            logger.error(f"❌ AI Pipeline failed: {str(e)}")
            import traceback
            logger.error(traceback.format_exc())
            raise
    
    def _generate_fallback_report(self, df_info: Dict, model_results: Dict, 
                                   evaluation: Dict, feature_importance: List) -> str:
        """Generate a fallback report when LLM is not available"""
        
        report = f"""
📊 **AutoML Pipeline Report**

📁 **Dataset Summary:**
- Rows: {df_info.get('rows', 0)}
- Columns: {df_info.get('columns', 0)}
- Problem Type: {df_info.get('problem_type', 'Unknown')}
- Target Column: {df_info.get('target', 'Unknown')}

🤖 **Model Selection:**
- Best Model: {model_results.get('best_model_name', 'Unknown')}
- Score: {model_results.get('best_score', 0):.4f}

📈 **Performance Metrics:**
- Accuracy: {evaluation.get('accuracy', evaluation.get('r2_score', 0)):.4f}
"""
        
        if 'precision' in evaluation:
            report += f"- Precision: {evaluation.get('precision', 0):.4f}\n"
            report += f"- Recall: {evaluation.get('recall', 0):.4f}\n"
            report += f"- F1 Score: {evaluation.get('f1_score', 0):.4f}\n"
        
        if feature_importance:
            report += "\n📊 **Top Features:**\n"
            for i, feat in enumerate(feature_importance[:5], 1):
                report += f"  {i}. {feat['feature']}: {feat['importance']:.4f}\n"
        
        report += f"\n💡 **Recommendation:** {model_results.get('recommendation', 'Check the metrics above.')}"
        
        return report
    
    def get_recommendation(self) -> str:
        """Get LLM-generated recommendation or fallback"""
        return self.llm_insights.get('full_report', "Run the pipeline first!")
    
    def get_insights(self) -> Dict[str, Any]:
        """Get all LLM insights"""
        return self.llm_insights