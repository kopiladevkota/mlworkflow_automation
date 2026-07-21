import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from typing import List, Tuple, Dict, Any

class FeatureEngineer:
    """AI-powered feature engineering"""
    
    def __init__(self):
        self.transformations = {}
        self.scaler = StandardScaler()
        self.label_encoders = {}
    
    def engineer_features(self, df: pd.DataFrame, target_col: str = None) -> Tuple[pd.DataFrame, List[str]]:
        """Automatically engineer features"""
        
        df_engineered = df.copy()
        new_features = []
        
        # 1. Handle missing values
        df_engineered = self._handle_missing(df_engineered)
        
        # 2. Encode categorical features
        df_engineered, categorical_transforms = self._encode_categorical(df_engineered)
        new_features.extend(categorical_transforms)
        
        # 3. Create interaction features
        interaction_features = self._create_interactions(df_engineered, target_col)
        new_features.extend(interaction_features)
        
        # 4. Create polynomial features
        poly_features = self._create_polynomial(df_engineered)
        new_features.extend(poly_features)
        
        # 5. Scale numeric features
        df_engineered = self._scale_features(df_engineered)
        
        return df_engineered, new_features
    
    def _handle_missing(self, df: pd.DataFrame) -> pd.DataFrame:
        """Handle missing values using AI"""
        
        df_filled = df.copy()
        
        for col in df.columns:
            if df[col].isnull().sum() > 0:
                if df[col].dtype == 'object':
                    # Fill categorical with mode
                    df_filled[col].fillna(df[col].mode()[0], inplace=True)
                    self.transformations[col] = {'method': 'mode_imputation'}
                else:
                    # Fill numeric with median
                    df_filled[col].fillna(df[col].median(), inplace=True)
                    self.transformations[col] = {'method': 'median_imputation'}
        
        return df_filled
    
    def _encode_categorical(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
        """Encode categorical variables"""
        
        df_encoded = df.copy()
        new_features = []
        categorical_cols = df.select_dtypes(include=['object']).columns
        
        for col in categorical_cols:
            le = LabelEncoder()
            # Handle missing values first
            df_encoded[col] = df_encoded[col].fillna('missing')
            df_encoded[f'{col}_encoded'] = le.fit_transform(df_encoded[col])
            self.label_encoders[col] = le
            new_features.append(f'{col}_encoded')
            # Keep original for reference but drop it
            df_encoded.drop(columns=[col], inplace=True)
        
        return df_encoded, new_features
    
    def _create_interactions(self, df: pd.DataFrame, target_col: str = None) -> List[str]:
        """Create interaction features"""
        
        new_features = []
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        
        # Remove target column if present
        if target_col in numeric_cols:
            numeric_cols.remove(target_col)
        
        # Create interactions between important features
        if len(numeric_cols) >= 2:
            # Correlation-based interaction selection
            if target_col:
                correlations = df[numeric_cols].corrwith(df[target_col]).abs()
                top_features = correlations.nlargest(3).index.tolist()
            else:
                top_features = numeric_cols[:3]
            
            # Create pairwise interactions
            for i in range(len(top_features)):
                for j in range(i+1, len(top_features)):
                    col1, col2 = top_features[i], top_features[j]
                    new_feature = f'{col1}_x_{col2}'
                    df[new_feature] = df[col1] * df[col2]
                    new_features.append(new_feature)
        
        return new_features
    
    def _create_polynomial(self, df: pd.DataFrame) -> List[str]:
        """Create polynomial features"""
        
        new_features = []
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        
        # Use only top 2 features by variance
        if len(numeric_cols) > 0:
            variances = df[numeric_cols].var()
            top_features = variances.nlargest(2).index.tolist()
            
            for col in top_features:
                squared = f'{col}_squared'
                df[squared] = df[col] ** 2
                new_features.append(squared)
                
                cubed = f'{col}_cubed'
                df[cubed] = df[col] ** 3
                new_features.append(cubed)
        
        return new_features
    
    def _scale_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Scale numeric features"""
        
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            df[numeric_cols] = self.scaler.fit_transform(df[numeric_cols])
        
        return df