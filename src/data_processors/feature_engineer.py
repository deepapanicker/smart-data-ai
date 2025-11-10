"""
Feature Engineer
AI-assisted feature engineering
"""

import logging
import pandas as pd
import numpy as np
from typing import List, Dict, Any, Optional
from datetime import datetime

logger = logging.getLogger(__name__)


class FeatureEngineer:
    """AI-assisted feature engineering"""
    
    def __init__(self):
        """Initialize feature engineer"""
        self.created_features = []
    
    def engineer_features(
        self,
        data: pd.DataFrame,
        target_column: Optional[str] = None,
        auto_features: bool = True
    ) -> pd.DataFrame:
        """
        Engineer features from data
        
        Args:
            data: Input DataFrame
            target_column: Target column for supervised feature engineering
            auto_features: Automatically create common features
            
        Returns:
            DataFrame with engineered features
        """
        engineered_data = data.copy()
        
        if auto_features:
            engineered_data = self._create_auto_features(engineered_data)
        
        # Create date features
        engineered_data = self._create_date_features(engineered_data)
        
        # Create interaction features
        engineered_data = self._create_interaction_features(engineered_data)
        
        # Create aggregation features
        if target_column:
            engineered_data = self._create_aggregation_features(engineered_data, target_column)
        
        logger.info(f"Created {len(self.created_features)} new features")
        return engineered_data
    
    def _create_auto_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """Automatically create common features"""
        # Count features
        for col in data.select_dtypes(include=['object']).columns:
            if data[col].nunique() < 20:  # Categorical
                count_col = f"{col}_count"
                data[count_col] = data.groupby(col)[col].transform('count')
                self.created_features.append(count_col)
        
        # Statistical features for numeric columns
        numeric_cols = data.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            # Z-score
            zscore_col = f"{col}_zscore"
            data[zscore_col] = (data[col] - data[col].mean()) / data[col].std()
            self.created_features.append(zscore_col)
        
        return data
    
    def _create_date_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """Create features from date columns"""
        for col in data.columns:
            if data[col].dtype == 'datetime64[ns]' or 'date' in col.lower():
                try:
                    if data[col].dtype != 'datetime64[ns]':
                        data[col] = pd.to_datetime(data[col], errors='coerce')
                    
                    data[f"{col}_year"] = data[col].dt.year
                    data[f"{col}_month"] = data[col].dt.month
                    data[f"{col}_day"] = data[col].dt.day
                    data[f"{col}_dayofweek"] = data[col].dt.dayofweek
                    data[f"{col}_is_weekend"] = data[col].dt.dayofweek.isin([5, 6]).astype(int)
                    
                    self.created_features.extend([
                        f"{col}_year", f"{col}_month", f"{col}_day",
                        f"{col}_dayofweek", f"{col}_is_weekend"
                    ])
                except Exception as e:
                    logger.warning(f"Could not create date features for {col}: {str(e)}")
        
        return data
    
    def _create_interaction_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """Create interaction features between numeric columns"""
        numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()
        
        if len(numeric_cols) >= 2:
            # Create product of first two numeric columns
            if len(numeric_cols) >= 2:
                col1, col2 = numeric_cols[0], numeric_cols[1]
                interaction_col = f"{col1}_x_{col2}"
                data[interaction_col] = data[col1] * data[col2]
                self.created_features.append(interaction_col)
        
        return data
    
    def _create_aggregation_features(
        self,
        data: pd.DataFrame,
        target_column: str
    ) -> pd.DataFrame:
        """Create aggregation features grouped by target"""
        if target_column not in data.columns:
            return data
        
        # Group by target and create aggregations
        for col in data.select_dtypes(include=[np.number]).columns:
            if col != target_column:
                grouped = data.groupby(target_column)[col]
                
                data[f"{col}_mean_by_{target_column}"] = grouped.transform('mean')
                data[f"{col}_std_by_{target_column}"] = grouped.transform('std')
                
                self.created_features.extend([
                    f"{col}_mean_by_{target_column}",
                    f"{col}_std_by_{target_column}"
                ])
        
        return data
    
    def get_feature_list(self) -> List[str]:
        """Get list of created features"""
        return self.created_features

