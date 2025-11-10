"""
Data Analyzer
AI-powered data analysis and insights generation
"""

import logging
import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional

logger = logging.getLogger(__name__)


class DataAnalyzer:
    """AI-powered data analysis"""
    
    def __init__(self):
        """Initialize data analyzer"""
        self.analysis_results = {}
    
    def analyze(
        self,
        data: pd.DataFrame,
        target_column: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Perform comprehensive data analysis
        
        Args:
            data: DataFrame to analyze
            target_column: Optional target column for supervised analysis
            
        Returns:
            Dictionary with analysis results
        """
        results = {
            'summary': self._generate_summary(data),
            'statistics': self._calculate_statistics(data),
            'correlations': self._calculate_correlations(data),
            'distributions': self._analyze_distributions(data),
            'missing_data': self._analyze_missing(data),
            'outliers': self._detect_outliers(data)
        }
        
        if target_column and target_column in data.columns:
            results['target_analysis'] = self._analyze_target(data, target_column)
        
        self.analysis_results = results
        return results
    
    def _generate_summary(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Generate data summary"""
        return {
            'shape': data.shape,
            'columns': data.columns.tolist(),
            'dtypes': data.dtypes.to_dict(),
            'memory_usage': data.memory_usage(deep=True).sum()
        }
    
    def _calculate_statistics(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Calculate statistical measures"""
        numeric_cols = data.select_dtypes(include=[np.number]).columns
        stats = {}
        
        for col in numeric_cols:
            stats[col] = {
                'mean': float(data[col].mean()),
                'median': float(data[col].median()),
                'std': float(data[col].std()),
                'min': float(data[col].min()),
                'max': float(data[col].max()),
                'skewness': float(data[col].skew()),
                'kurtosis': float(data[col].kurtosis())
            }
        
        return stats
    
    def _calculate_correlations(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Calculate correlations"""
        numeric_cols = data.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 1:
            corr_matrix = data[numeric_cols].corr()
            return corr_matrix.to_dict()
        return {}
    
    def _analyze_distributions(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Analyze data distributions"""
        distributions = {}
        numeric_cols = data.select_dtypes(include=[np.number]).columns
        
        for col in numeric_cols:
            distributions[col] = {
                'is_normal': self._is_normal_distribution(data[col]),
                'percentiles': {
                    '25th': float(data[col].quantile(0.25)),
                    '50th': float(data[col].quantile(0.50)),
                    '75th': float(data[col].quantile(0.75)),
                    '95th': float(data[col].quantile(0.95))
                }
            }
        
        return distributions
    
    def _is_normal_distribution(self, series: pd.Series) -> bool:
        """Check if distribution is approximately normal"""
        from scipy import stats
        try:
            _, p_value = stats.normaltest(series.dropna())
            return p_value > 0.05
        except:
            return False
    
    def _analyze_missing(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Analyze missing data patterns"""
        missing = data.isnull().sum()
        missing_pct = (missing / len(data)) * 100
        
        return {
            'total_missing': int(missing.sum()),
            'missing_per_column': missing.to_dict(),
            'missing_percentage': missing_pct.to_dict()
        }
    
    def _detect_outliers(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Detect outliers using IQR method"""
        outliers = {}
        numeric_cols = data.select_dtypes(include=[np.number]).columns
        
        for col in numeric_cols:
            Q1 = data[col].quantile(0.25)
            Q3 = data[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            outlier_count = len(data[(data[col] < lower_bound) | (data[col] > upper_bound)])
            outliers[col] = {
                'count': int(outlier_count),
                'percentage': float((outlier_count / len(data)) * 100),
                'bounds': {'lower': float(lower_bound), 'upper': float(upper_bound)}
            }
        
        return outliers
    
    def _analyze_target(
        self,
        data: pd.DataFrame,
        target_column: str
    ) -> Dict[str, Any]:
        """Analyze target variable"""
        target_analysis = {
            'type': 'numeric' if data[target_column].dtype in [np.number] else 'categorical',
            'unique_values': int(data[target_column].nunique())
        }
        
        if target_analysis['type'] == 'numeric':
            target_analysis['statistics'] = {
                'mean': float(data[target_column].mean()),
                'std': float(data[target_column].std()),
                'min': float(data[target_column].min()),
                'max': float(data[target_column].max())
            }
        else:
            target_analysis['value_counts'] = data[target_column].value_counts().to_dict()
        
        return target_analysis
    
    def generate_insights(self) -> List[str]:
        """Generate human-readable insights from analysis"""
        insights = []
        
        if 'missing_data' in self.analysis_results:
            missing = self.analysis_results['missing_data']
            if missing['total_missing'] > 0:
                insights.append(f"Found {missing['total_missing']} missing values across the dataset")
        
        if 'outliers' in self.analysis_results:
            for col, outlier_info in self.analysis_results['outliers'].items():
                if outlier_info['count'] > 0:
                    insights.append(
                        f"Column '{col}' has {outlier_info['count']} outliers "
                        f"({outlier_info['percentage']:.2f}%)"
                    )
        
        return insights

