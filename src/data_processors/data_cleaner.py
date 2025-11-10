"""
Data Cleaner
AI-powered data cleaning and preprocessing
"""

import logging
import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional

logger = logging.getLogger(__name__)


class DataCleaner:
    """AI-powered data cleaning"""
    
    def __init__(self):
        """Initialize data cleaner"""
        self.cleaning_stats = {}
    
    def clean(
        self,
        data: pd.DataFrame,
        auto_detect: bool = True,
        strategies: Optional[Dict[str, str]] = None
    ) -> pd.DataFrame:
        """
        Clean data using AI-powered strategies
        
        Args:
            data: DataFrame to clean
            auto_detect: Automatically detect cleaning strategies
            strategies: Manual cleaning strategies
            
        Returns:
            Cleaned DataFrame
        """
        cleaned_data = data.copy()
        stats = {
            'original_rows': len(data),
            'original_columns': len(data.columns),
            'removed_rows': 0,
            'filled_nulls': 0,
            'outliers_removed': 0
        }
        
        # Remove duplicates
        before = len(cleaned_data)
        cleaned_data = cleaned_data.drop_duplicates()
        stats['removed_rows'] += before - len(cleaned_data)
        
        # Handle missing values
        if auto_detect:
            cleaned_data, filled = self._auto_handle_missing(cleaned_data)
            stats['filled_nulls'] = filled
        else:
            cleaned_data = self._handle_missing(cleaned_data, strategies or {})
        
        # Remove outliers
        if auto_detect:
            cleaned_data, removed = self._auto_remove_outliers(cleaned_data)
            stats['outliers_removed'] = removed
        
        stats['final_rows'] = len(cleaned_data)
        stats['final_columns'] = len(cleaned_data.columns)
        self.cleaning_stats = stats
        
        logger.info(f"Cleaned data: {stats}")
        return cleaned_data
    
    def _auto_handle_missing(self, data: pd.DataFrame) -> tuple:
        """Automatically handle missing values"""
        filled_count = 0
        
        for col in data.columns:
            null_count = data[col].isnull().sum()
            if null_count > 0:
                if data[col].dtype in ['int64', 'float64']:
                    # Fill numeric with median
                    data[col].fillna(data[col].median(), inplace=True)
                    filled_count += null_count
                elif data[col].dtype == 'object':
                    # Fill categorical with mode
                    mode_value = data[col].mode()[0] if len(data[col].mode()) > 0 else 'Unknown'
                    data[col].fillna(mode_value, inplace=True)
                    filled_count += null_count
        
        return data, filled_count
    
    def _handle_missing(
        self,
        data: pd.DataFrame,
        strategies: Dict[str, str]
    ) -> pd.DataFrame:
        """Handle missing values with custom strategies"""
        for col, strategy in strategies.items():
            if col in data.columns:
                if strategy == 'mean':
                    data[col].fillna(data[col].mean(), inplace=True)
                elif strategy == 'median':
                    data[col].fillna(data[col].median(), inplace=True)
                elif strategy == 'mode':
                    mode_value = data[col].mode()[0] if len(data[col].mode()) > 0 else 'Unknown'
                    data[col].fillna(mode_value, inplace=True)
                elif strategy == 'drop':
                    data.dropna(subset=[col], inplace=True)
        
        return data
    
    def _auto_remove_outliers(self, data: pd.DataFrame) -> tuple:
        """Automatically remove outliers using IQR method"""
        removed_count = 0
        numeric_cols = data.select_dtypes(include=[np.number]).columns
        
        for col in numeric_cols:
            Q1 = data[col].quantile(0.25)
            Q3 = data[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            before = len(data)
            data = data[(data[col] >= lower_bound) & (data[col] <= upper_bound)]
            removed_count += before - len(data)
        
        return data, removed_count
    
    def get_cleaning_report(self) -> Dict[str, Any]:
        """Get cleaning statistics report"""
        return self.cleaning_stats

