# backend/ml/llm_connector.py
import os
import json
import logging
from typing import Dict, Any, List, Optional
from pathlib import Path

logger = logging.getLogger(__name__)


class LLMConnector:
    """Connects to various LLM providers with fallback"""
    
    def __init__(self, provider: str = None, model: str = None):
        self.provider = provider or os.getenv('LLM_PROVIDER', 'openai')
        self.model = model or os.getenv('LLM_MODEL', 'gpt-4o-mini')
        self.client = None
        self.available = False
        
        try:
            self.client = self._initialize_client()
            if self.client:
                self.available = True
                logger.info(f"✅ LLM initialized: {self.provider}/{self.model}")
        except Exception as e:
            logger.warning(f"⚠️ LLM not available: {e}")
            self.available = False
    
    def _initialize_client(self):
        """Initialize the appropriate LLM client"""
        if self.provider == 'openai':
            import openai
            api_key = os.getenv('OPENAI_API_KEY')
            if not api_key:
                raise ValueError("OPENAI_API_KEY not set")
            openai.api_key = api_key
            return openai
            
        elif self.provider == 'anthropic':
            import anthropic
            api_key = os.getenv('ANTHROPIC_API_KEY')
            if not api_key:
                raise ValueError("ANTHROPIC_API_KEY not set")
            return anthropic.Anthropic(api_key=api_key)
            
        elif self.provider == 'google':
            import google.generativeai as genai
            api_key = os.getenv('GOOGLE_API_KEY')
            if not api_key:
                raise ValueError("GOOGLE_API_KEY not set")
            genai.configure(api_key=api_key)
            return genai
            
        else:
            raise ValueError(f"Unsupported provider: {self.provider}")
    
    def generate(self, prompt: str, system_prompt: str = None) -> str:
        """Generate text using the LLM"""
        if not self.available:
            return "LLM not available. Please set API keys."
        
        try:
            if self.provider == 'openai':
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": system_prompt or "You are a helpful AI assistant."},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=0.3,
                    max_tokens=2000
                )
                return response.choices[0].message.content
                
            elif self.provider == 'anthropic':
                response = self.client.messages.create(
                    model=self.model,
                    system=system_prompt or "You are a helpful AI assistant.",
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.3,
                    max_tokens=2000
                )
                return response.content[0].text
                
            elif self.provider == 'google':
                model = self.client.GenerativeModel(self.model)
                response = model.generate_content(
                    f"{system_prompt or 'You are a helpful AI assistant.'}\n\n{prompt}"
                )
                return response.text
                
        except Exception as e:
            logger.error(f"LLM generation failed: {e}")
            return f"Error: {str(e)}"
    
    def generate_insights(self, df_info: Dict[str, Any]) -> str:
        """Generate insights about the dataset"""
        if not self.available:
            return "LLM insights unavailable. Please set API keys."
            
        prompt = f"""
        Analyze this dataset and provide key insights:
        
        Dataset Info:
        - Rows: {df_info.get('rows', 0)}
        - Columns: {df_info.get('columns', 0)}
        - Features: {df_info.get('features', [])}
        - Target Column: {df_info.get('target', 'Unknown')}
        - Problem Type: {df_info.get('problem_type', 'Unknown')}
        
        Please provide:
        1. Summary of the data (2-3 sentences)
        2. Potential challenges or issues
        3. Recommendations for preprocessing
        """
        return self.generate(prompt, "You are a data scientist expert.")
    
    def generate_model_explanation(self, model_name: str, metrics: Dict[str, Any], 
                                   feature_importance: List[Dict]) -> str:
        """Generate natural language explanation of model results"""
        if not self.available:
            return "LLM explanation unavailable. Please set API keys."
            
        prompt = f"""
        Explain these ML model results in simple language:
        
        Model: {model_name}
        Accuracy: {metrics.get('accuracy', 'N/A')}
        Precision: {metrics.get('precision', 'N/A')}
        Recall: {metrics.get('recall', 'N/A')}
        F1 Score: {metrics.get('f1_score', 'N/A')}
        
        Top Features:
        {json.dumps(feature_importance[:5], indent=2) if feature_importance else 'N/A'}
        
        Please explain:
        1. How well this model performs
        2. What the most important features are
        3. Recommendations for improvement
        """
        return self.generate(prompt, "You are a machine learning expert explaining to a business user.")
    
    def generate_recommendations(self, metrics: Dict[str, Any]) -> List[str]:
        """Generate recommendations based on metrics"""
        if not self.available:
            return ["Run the model and check metrics for insights"]
            
        prompt = f"""
        Based on these model metrics, provide 3-5 actionable recommendations:
        
        Metrics: {json.dumps(metrics, indent=2)}
        
        Generate specific, actionable recommendations.
        """
        response = self.generate(prompt, "You are a machine learning consultant.")
        return response.split('\n') if response else ["No recommendations available"]
    
    def generate_report(self, data_analysis: Dict, model_results: Dict, 
                        recommendations: List[str]) -> str:
        """Generate a complete AI report"""
        if not self.available:
            return f"""
📊 **AutoML Report**

Data Analysis: {json.dumps(data_analysis, indent=2)}
Model Results: {json.dumps(model_results, indent=2)}
Recommendations: {', '.join(recommendations)}
"""
        
        prompt = f"""
        Generate a comprehensive AI report based on the following:
        
        DATA ANALYSIS:
        {json.dumps(data_analysis, indent=2)}
        
        MODEL RESULTS:
        {json.dumps(model_results, indent=2)}
        
        RECOMMENDATIONS:
        {json.dumps(recommendations, indent=2)}
        
        Create a professional report with:
        1. Executive Summary
        2. Key Findings
        3. Recommendations
        4. Next Steps
        """
        return self.generate(prompt, "You are a senior data scientist writing a professional report.")
    
    def explain_prediction(self, features: List, prediction: Any, 
                          model_name: str, feature_names: List[str]) -> str:
        """Explain a specific prediction"""
        if not self.available:
            return "LLM explanation unavailable. Please set API keys."
            
        prompt = f"""
        Explain this prediction:
        
        Model: {model_name}
        Features: {dict(zip(feature_names, features))}
        Prediction: {prediction}
        
        Please provide:
        1. What this prediction means
        2. Why the model made this prediction
        3. Key factors that influenced the decision
        4. Confidence level
        """
        return self.generate(prompt, "You are an AI explainability expert.")


# Singleton instance
_llm_instance = None

def get_llm():
    global _llm_instance
    if _llm_instance is None:
        _llm_instance = LLMConnector()
    return _llm_instance