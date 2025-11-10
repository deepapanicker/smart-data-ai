"""
Unit tests for DataCleaner
"""

import pytest
import pandas as pd
import numpy as np
from src.data_processors.data_cleaner import DataCleaner


class TestDataCleaner:
    """Test cases for DataCleaner"""
    
    def setup_method(self):
        """Set up test fixtures"""
        self.cleaner = DataCleaner()
    
    def test_clean_removes_duplicates(self):
        """Test that duplicates are removed"""
        data = pd.DataFrame({
            'id': [1, 2, 2, 3],
            'name': ['A', 'B', 'B', 'C']
        })
        
        cleaned = self.cleaner.clean(data)
        
        assert len(cleaned) == 3
        assert cleaned['id'].nunique() == 3
    
    def test_clean_handles_missing_values(self):
        """Test missing value handling"""
        data = pd.DataFrame({
            'id': [1, 2, 3],
            'value': [10, None, 30]
        })
        
        cleaned = self.cleaner.clean(data, auto_detect=True)
        
        assert cleaned['value'].isnull().sum() == 0
    
    def test_get_cleaning_report(self):
        """Test cleaning report generation"""
        data = pd.DataFrame({
            'id': [1, 2, 2],
            'value': [10, 20, 20]
        })
        
        self.cleaner.clean(data)
        report = self.cleaner.get_cleaning_report()
        
        assert 'original_rows' in report
        assert 'final_rows' in report
        assert report['removed_rows'] > 0


if __name__ == '__main__':
    pytest.main([__file__, '-v'])

