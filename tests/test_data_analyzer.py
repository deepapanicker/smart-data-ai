"""
Unit tests for DataAnalyzer
"""

import pytest
import pandas as pd
import numpy as np
from src.data_processors.data_analyzer import DataAnalyzer


class TestDataAnalyzer:
    """Test cases for DataAnalyzer"""
    
    def setup_method(self):
        """Set up test fixtures"""
        self.analyzer = DataAnalyzer()
        self.sample_data = pd.DataFrame({
            'id': range(1, 11),
            'value': np.random.randn(10) * 10 + 50,
            'category': ['A', 'B', 'A', 'B', 'A'] * 2
        })
    
    def test_analyze_generates_summary(self):
        """Test that analysis generates summary"""
        results = self.analyzer.analyze(self.sample_data)
        
        assert 'summary' in results
        assert results['summary']['shape'] == self.sample_data.shape
    
    def test_analyze_calculates_statistics(self):
        """Test statistical calculations"""
        results = self.analyzer.analyze(self.sample_data)
        
        assert 'statistics' in results
        assert 'value' in results['statistics']
        assert 'mean' in results['statistics']['value']
    
    def test_generate_insights(self):
        """Test insight generation"""
        self.analyzer.analyze(self.sample_data)
        insights = self.analyzer.generate_insights()
        
        assert isinstance(insights, list)
        assert len(insights) >= 0


if __name__ == '__main__':
    pytest.main([__file__, '-v'])

