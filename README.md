# Smart Data AI

An intelligent data platform that combines data processing, Large Language Models (LLMs), AI models, and Model Context Protocol (MCP) for advanced data analytics and automation.

## 🎯 Features

- **Data Processing**: Advanced data transformation and analysis
- **LLM Integration**: Seamless integration with OpenAI, Anthropic, and other LLM providers
- **AI Models**: Custom AI models for data insights and predictions
- **MCP Support**: Model Context Protocol integration for enhanced AI capabilities
- **Vector Databases**: Embedding generation and similarity search
- **RAG (Retrieval Augmented Generation)**: Context-aware AI responses
- **Data Intelligence**: Automated insights and recommendations

## 📋 Prerequisites

- Python 3.9+
- pip
- OpenAI API key (or other LLM provider)
- Optional: Vector database (Pinecone, Weaviate, or local)

## 🛠️ Installation

### 1. Clone the repository

```bash
git clone https://github.com/deepapanicker/smart-data-ai.git
cd smart-data-ai
```

### 2. Create virtual environment

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment

```bash
cp .env.example .env
# Edit .env with your API keys
```

## 📁 Project Structure

```
smart-data-ai/
├── src/
│   ├── data_processors/    # Data processing modules
│   │   ├── data_cleaner.py
│   │   ├── feature_engineer.py
│   │   └── data_analyzer.py
│   ├── llm_integration/    # LLM integration
│   │   ├── openai_client.py
│   │   ├── anthropic_client.py
│   │   └── llm_prompt_manager.py
│   ├── ai_models/          # AI model implementations
│   │   ├── embeddings.py
│   │   ├── classifier.py
│   │   └── predictor.py
│   ├── mcp_clients/        # MCP client implementations
│   │   ├── mcp_client.py
│   │   └── mcp_server.py
│   └── utils/              # Utility functions
│       ├── vector_store.py
│       └── rag_engine.py
├── examples/               # Example scripts
├── tests/                  # Unit tests
├── config/                 # Configuration files
├── data/                   # Sample data
└── README.md
```

## 🚀 Quick Start

### Basic LLM Integration

```python
from src.llm_integration.openai_client import OpenAIClient

client = OpenAIClient(api_key="your-api-key")
response = client.generate(
    prompt="Analyze this data: [1, 2, 3, 4, 5]",
    model="gpt-4"
)
print(response)
```

### Data Analysis with AI

```python
from src.data_processors.data_analyzer import DataAnalyzer
from src.llm_integration.openai_client import OpenAIClient

analyzer = DataAnalyzer()
llm = OpenAIClient()

# Analyze data
data = pd.DataFrame({...})
insights = analyzer.analyze(data)

# Get AI-powered insights
ai_insights = llm.generate_insights(insights)
```

### MCP Integration

```python
from src.mcp_clients.mcp_client import MCPClient

client = MCPClient(server_url="http://localhost:8000")
context = client.get_context(query="customer data analysis")
response = client.query_with_context(context, "What are the trends?")
```

## 📊 Use Cases

1. **Automated Data Insights**: Generate insights from data automatically
2. **Natural Language Queries**: Query data using natural language
3. **Intelligent Data Cleaning**: AI-powered data quality improvement
4. **Predictive Analytics**: Build predictive models with AI assistance
5. **Document Analysis**: Extract insights from documents using RAG

## 🔧 Configuration

Edit `config/config.yaml`:

```yaml
llm:
  provider: openai
  api_key: ${OPENAI_API_KEY}
  model: gpt-4
  temperature: 0.7

mcp:
  enabled: true
  server_url: http://localhost:8000

vector_store:
  provider: pinecone
  api_key: ${PINECONE_API_KEY}
```

## 🧪 Testing

```bash
# Run all tests
pytest tests/

# Run with coverage
pytest --cov=src tests/
```

## 📝 Examples

See `examples/` directory for:
- Basic LLM usage
- Data analysis with AI
- MCP integration
- RAG implementation
- Vector search

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## 📝 License

MIT License

## 👤 Author

**Deepa Govinda Panicker**

- GitHub: [@deepapanicker](https://github.com/deepapanicker)
- Portfolio: [deepapanicker.com](https://deepapanicker.com)

