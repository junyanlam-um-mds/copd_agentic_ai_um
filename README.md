# ZephyrX - COPD Intelligence Console 👨‍🔬

[![Python](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-green.svg)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.30+-red.svg)](https://streamlit.io/)
[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

An intelligent agentic AI system for analyzing, cleaning, and modeling COPD (Chronic Obstructive Pulmonary Disease) clinical datasets. ZephyrX leverages advanced language models and specialized tools to provide clinical data intelligence through a conversational interface.

## 🌟 Features

- **🤖 AI-Powered Agent**: Utilizes `smolagents` framework with Qwen2.5-Coder-32B-Instruct for intelligent data analysis
- **📊 Complete Data Pipeline**: Full 4-stage analysis pipeline (Profiling → Cleaning → EDA → Model Recommendation)
- **🧹 Data Cleaning**: Automated COPD-specific data cleaning and clinical filtering
- **📈 Exploratory Data Analysis**: Generates comprehensive visualizations (correlation heatmaps, distributions, scatter plots)
- **🎯 Predictive Modeling**: Automated ML model training with FLAML (Fast Lightweight AutoML)
- **💬 Conversational Interface**: Natural language queries for complex data operations
- **🔄 Streaming Responses**: Real-time agent reasoning with Server-Sent Events (SSE)
- **💾 Memory Management**: Persistent chat history across sessions
- **🎨 Modern UI**: Premium dark-themed Streamlit interface

## 🏗️ Architecture

```
┌─────────────────┐
│  Streamlit UI   │  ← User Interface (Premium Dark Theme)
└────────┬────────┘
         │
         ↓
┌─────────────────┐
│   FastAPI       │  ← Backend API (REST + SSE Streaming)
└────────┬────────┘
         │
         ↓
┌─────────────────┐
│  CodeAgent      │  ← AI Agent (smolagents + Qwen2.5)
└────────┬────────┘
         │
         ↓
┌─────────────────────────────────────────┐
│  Clinical Tools                          │
│  • full_dataset_analysis                │
│  • clean_copd_data                      │
│  • clinical_deep_dive                   │
│  • analyze_and_visualize_data           │
│  • train_predictive_model               │
└─────────────────────────────────────────┘
```

## 📁 Project Structure

```
copd_agentic_ai_um/
├── app.py                      # Streamlit frontend application
├── main.py                     # FastAPI backend server
├── requirements.txt            # Python dependencies
├── .env                        # Environment variables (HF_TOKEN)
├── data/
│   └── raw/                    # CSV datasets
│       ├── malaysia_pediatric_copd_dataset (1).csv
│       └── malaysia_pediatric_copd_dataset (1)_cleaned.csv
├── src/
│   ├── __init__.py
│   ├── agent_brain.py          # Core agent logic and orchestration
│   ├── memory_manager.py       # Chat history persistence
│   └── tools/
│       ├── __init__.py
│       ├── clearning.py        # Data cleaning tools
│       ├── eda_and_modelling.py # EDA and ML modeling
│       └── data_analysis_pipeline.py # Full analysis pipeline
└── output/                     # Generated visualizations and models
```

## 🚀 Getting Started

### Prerequisites

- Python 3.9 or higher
- HuggingFace account and API token
- Virtual environment (recommended)

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/junyanlam-um-mds/copd_agentic_ai_um.git
   cd copd_agentic_ai_um
   ```

2. **Create and activate virtual environment**
   ```bash
   python3 -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

4. **Set up environment variables**
   
   Create a `.env` file in the root directory:
   ```env
   HF_TOKEN=your_huggingface_token_here
   ```
   
   Get your HuggingFace token from: https://huggingface.co/settings/tokens

### Running the Application

#### Option 1: Run Streamlit UI (Recommended)

```bash
streamlit run app.py
```

The application will open in your browser at `http://localhost:8501`

#### Option 2: Run FastAPI Backend Only

```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

API documentation will be available at `http://localhost:8000/docs`

## 💡 Usage

### Using the Streamlit Interface

1. **Upload Dataset**: Use the sidebar to upload a CSV file or select from existing datasets
2. **Ask Questions**: Type natural language queries about your data
3. **View Results**: See real-time agent reasoning, visualizations, and analysis results
4. **Explore History**: Review previous analyses and conversations
5. **Clear Memory**: Reset chat history when starting a new analysis

### Example Queries

```
"What is in this dataset?"
"Analyze my data and give me a full report"
"Clean the COPD data and remove outliers"
"Show me correlation heatmaps"
"Train a predictive model for [target_column]"
"What machine learning model should I use?"
"Give me a clinical deep dive on the patient data"
```

### Using the API

#### POST /process
Process a query (non-streaming):
```bash
curl -X POST "http://localhost:8000/process" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "Analyze the dataset",
    "session_id": "user123",
    "active_file": "data/raw/your_dataset.csv"
  }'
```

#### POST /process_stream
Stream agent reasoning (SSE):
```bash
curl -N "http://localhost:8000/process_stream?query=Analyze%20the%20data&session_id=user123"
```

#### GET /datasets
List available datasets:
```bash
curl "http://localhost:8000/datasets"
```

#### POST /clear_memory
Clear session memory:
```bash
curl -X POST "http://localhost:8000/clear_memory?session_id=user123"
```

## 🛠️ Tools & Capabilities

### 1. Full Dataset Analysis
Complete 4-stage pipeline:
- **Stage 1**: Data Profiling (shape, types, missing values, memory usage)
- **Stage 2**: Cleaning Analysis (outlier detection, missing value handling)
- **Stage 3**: EDA & Visualizations (correlation heatmaps, distributions, scatter plots)
- **Stage 4**: Model Recommendation (analyzes features and suggests suitable ML models)

### 2. COPD Data Cleaning
- Removes duplicates and handles missing values
- Detects and handles outliers using IQR method
- Standardizes clinical data formats
- Generates cleaning reports

### 3. Clinical Deep Dive
- Filters data by clinical criteria
- Performs targeted analysis on patient subgroups
- Generates clinical insights and statistics

### 4. Exploratory Data Analysis
- Generates comprehensive statistical profiles
- Creates publication-ready visualizations
- Identifies patterns and correlations
- Saves plots as high-resolution PNG files

### 5. Predictive Modeling
- Automated model selection using FLAML
- Trains classification or regression models
- Provides performance metrics and evaluation
- Saves trained models for deployment

## 🧠 How It Works

1. **User Query**: User asks a question in natural language
2. **Context Building**: System adds conversation history and active dataset context
3. **Agent Planning**: CodeAgent analyzes the query and plans tool usage
4. **Tool Execution**: Agent executes appropriate tools (cleaning, EDA, modeling)
5. **Result Synthesis**: Agent synthesizes results into a coherent answer
6. **Memory Storage**: Conversation and results are stored for context

The agent is designed to:
- ✅ Work ONLY with local CSV files
- ✅ Never attempt internet access or data downloads
- ✅ Use conversation history for context-aware responses
- ✅ Provide detailed reasoning traces
- ✅ Handle multi-step complex queries

## 📊 Supported Data Formats

- **CSV files** with clinical/medical data
- Recommended columns: Patient demographics, clinical measurements, diagnostic outcomes
- Handles numeric, categorical, and datetime features
- Supports datasets with missing values and outliers

## 🔒 Security & Privacy

- All data processing is **local** - no data is sent to external services except LLM inference
- HuggingFace token required only for model inference API
- No data persistence outside local filesystem
- Session-based memory management with local storage

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 👥 Authors

- University of Malaya (UM) - Medical Data Science Team
- GitHub: [@junyanlam-um-mds](https://github.com/junyanlam-um-mds)

## 🙏 Acknowledgments

- **smolagents**: Agentic AI framework
- **HuggingFace**: Model hosting and inference
- **FLAML**: Fast Lightweight AutoML library
- **FastAPI & Streamlit**: Modern web frameworks

## 📧 Contact

For questions, issues, or collaborations, please open an issue on GitHub.

---

**Note**: This project is designed for research and educational purposes. Always validate clinical insights with qualified medical professionals before making healthcare decisions.