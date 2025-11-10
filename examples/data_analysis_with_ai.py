"""
Data Analysis with AI Example

This example demonstrates how to analyze data and generate AI-powered insights.
"""

import sys
import os
import logging
import pandas as pd

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_processors.data_analyzer import DataAnalyzer
from src.data_processors.data_cleaner import DataCleaner
from src.llm_integration.openai_client import OpenAIClient

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__)


def main():
    """Main example function"""
    print("=" * 60)
    print("Smart Data AI - Data Analysis with AI Example")
    print("=" * 60)
    print()
    
    # Create sample data
    print("1. Creating sample data...")
    data = pd.DataFrame({
        'customer_id': range(1, 101),
        'age': [25 + i % 50 for i in range(100)],
        'purchase_amount': [50 + i * 2 + (i % 10) * 5 for i in range(100)],
        'satisfaction_score': [3 + (i % 3) for i in range(100)]
    })
    print(f"   ✅ Created dataset with {len(data)} rows")
    print()
    
    # Clean data
    print("2. Cleaning data...")
    cleaner = DataCleaner()
    cleaned_data = cleaner.clean(data, auto_detect=True)
    report = cleaner.get_cleaning_report()
    print(f"   ✅ Cleaning complete: {report}")
    print()
    
    # Analyze data
    print("3. Analyzing data...")
    analyzer = DataAnalyzer()
    analysis = analyzer.analyze(cleaned_data, target_column='purchase_amount')
    insights = analyzer.generate_insights()
    print("   Key Insights:")
    for insight in insights:
        print(f"   - {insight}")
    print()
    
    # Generate AI insights
    print("4. Generating AI-powered insights...")
    try:
        llm = OpenAIClient(api_key=os.getenv('OPENAI_API_KEY'))
        ai_insights = llm.generate_insights(
            data_summary=analysis['summary'],
            context="This is customer purchase data"
        )
        print("   AI Insights:")
        print(f"   {ai_insights}")
    except Exception as e:
        print(f"   ⚠️  Could not generate AI insights: {str(e)}")
        print("   Please set OPENAI_API_KEY environment variable")
    print()
    
    print("=" * 60)
    print("✅ Example completed!")
    print("=" * 60)


if __name__ == '__main__':
    main()

