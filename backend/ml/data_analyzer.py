import pandas as pd
import numpy as np
from typing import Dict, List, Any
import json

class AIDataAnalyzer:
    """AI-powered data analysis and understanding"""
    
    def __init__(self):
        self.analysis_report = {}
    
    def analyze(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Analyze dataset and generate AI insights"""
        
        analysis = {
            'data_type': self._detect_problem_type(df),
            'feature_importance': self._analyze_features(df),
            'missing_values': self._analyze_missing(df),
            'outliers': self._detect_outliers(df),
            'recommendations': self._generate_recommendations(df),
            'summary': self._generate_summary(df)
        }
        
        self.analysis_report = analysis
        return analysis
    
    def _detect_problem_type(self, df: pd.DataFrame) -> str:
        """Detect if this is classification, regression, or clustering"""
        
        # Find numeric columns
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
        
        # Check if there's a column with few unique values (likely target)
        for col in numeric_cols:
            unique_count = df[col].nunique()
            if unique_count <= 10 and unique_count > 1:
                return {
                    'type': 'classification',
                    'suggested_target': col,
                    'n_classes': unique_count
                }
        
        for col in numeric_cols:
            if df[col].nunique() > 10:
                return {
                    'type': 'regression',
                    'suggested_target': col
                }
        
        return {
            'type': 'unknown',
            'suggested_target': None
        }
    
    def _analyze_features(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Analyze feature importance using AI"""
        
        feature_analysis = {}
        for col in df.columns:
            feature_analysis[col] = {
                'type': 'categorical' if df[col].dtype == 'object' else 'numeric',
                'unique_count': df[col].nunique(),
                'null_count': df[col].isnull().sum(),
                'null_percentage': (df[col].isnull().sum() / len(df)) * 100,
                'suggested_use': self._suggest_feature_use(df, col)
            }
        return feature_analysis
    
    def _suggest_feature_use(self, df: pd.DataFrame, col: str) -> str:
        """Suggest if feature should be used for ML"""
        
        null_pct = (df[col].isnull().sum() / len(df)) * 100
        
        if null_pct > 50:
            return 'drop'  # Too many missing values
        
        if df[col].nunique() == len(df) / 2:  # Too many unique values
            return 'drop'  # Might be ID column
        
        if df[col].nunique() == 1:
            return 'drop'  # Constant column
        
        return 'use'
    
    def _detect_outliers(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Detect outliers using IQR method"""
        
        outliers = {}
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        for col in numeric_cols:
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            outliers[col] = {
                'count': ((df[col] < lower_bound) | (df[col] > upper_bound)).sum(),
                'lower_bound': lower_bound,
                'upper_bound': upper_bound,
                'suggestion': 'remove' if ((df[col] < lower_bound) | (df[col] > upper_bound)).sum() > len(df) * 0.1 else 'keep'
            }
        
        return outliers
    
    def _analyze_missing(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Analyze missing values"""
        
        missing = {}
        for col in df.columns:
            if df[col].isnull().sum() > 0:
                missing[col] = {
                    'count': df[col].isnull().sum(),
                    'percentage': (df[col].isnull().sum() / len(df)) * 100,
                    'suggestion': 'drop' if (df[col].isnull().sum() / len(df)) > 0.5 else 'impute'
                }
        
        return missing
    
    def _generate_recommendations(self, df: pd.DataFrame) -> List[str]:
        """Generate AI recommendations"""
        
        recommendations = []
        
        # Check data quality
        if df.isnull().sum().sum() > 0:
            recommendations.append("Missing values detected. Consider imputing or dropping columns with >50% missing.")
        
        # Check data types
        if df.select_dtypes(include=['object']).shape[1] > 0:
            recommendations.append("Categorical columns detected. Ensure they are properly encoded.")
        
        # Check for outliers
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            if (df[col] < df[col].quantile(0.01)).sum() > 0 or (df[col] > df[col].quantile(0.99)).sum() > 0:
                recommendations.append(f"Outliers detected in {col}. Consider scaling or winsorization.")
        
        # Check scale
        if len(numeric_cols) > 0:
            scales = [df[col].std() for col in numeric_cols if df[col].std() > 0]
            if max(scales) / min(scales) > 100:
                recommendations.append("Features have different scales. Consider standardization.")
        
        return recommendations
    
    def _generate_summary(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Generate dataset summary"""
        
        return {
            'rows': len(df),
            'columns': len(df.columns),
            'numeric_features': len(df.select_dtypes(include=[np.number]).columns),
            'categorical_features': len(df.select_dtypes(include=['object']).columns),
            'missing_values': df.isnull().sum().sum()
        }