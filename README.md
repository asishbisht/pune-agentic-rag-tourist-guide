# 🗺️ Pune Tourist Explorer
### Agentic RAG-Based Intelligent Tourist Exploration System

> A conversational travel assistant that brings destination knowledge, retrieval-grounded answers, route information, and weather tools into one exploratory experience.

<p align="center">
  <a href="https://github.com/asishbisht/pune-agentic-rag-tourist-guide"><img src="https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white" alt="Python"></a>
  <img src="https://img.shields.io/badge/Agent_Workflow-LangGraph-1C3C3C" alt="LangGraph">
  <img src="https://img.shields.io/badge/RAG-ChromaDB-5B45D5" alt="RAG">
  <img src="https://img.shields.io/badge/Interface-Streamlit-FF4B4B?logo=streamlit&logoColor=white" alt="Streamlit">
  <img src="https://img.shields.io/badge/LLM-Google_Gemini-4285F4?logo=google&logoColor=white" alt="Gemini">
</p>

## ✨ Overview

Planning a trip often means switching between travel blogs, maps, weather apps, and general-purpose chatbots. That information can be scattered, and an LLM may confidently produce details that are not grounded in reliable local data.

**Pune Tourist Explorer** is an academic AI project exploring a more integrated approach. It combines an agentic workflow with Retrieval-Augmented Generation (RAG), structured tourism data, and external travel tools to help users explore destinations and ask follow-up questions conversationally.

The project is designed around Pune tourism, with a tourism dataset that currently contains **20 destination records**.

## 🚀 What it can do

- **Conversational exploration** — ask natural-language questions about destinations and travel interests.
- **Retrieval-grounded tourism answers** — retrieve relevant information from a curated tourism knowledge base to support responses.
- **Agentic tool use** — route requests through a LangGraph workflow and registered tools.
- **Structured tourism lookup** — access destination records through SQL-backed tools.
- **Route assistance** — request route and travel information through map integrations.
- **Weather lookup** — connect travel questions with external weather information.
- **Resilient tool handling** — includes validation, error handling, fallback behavior, and tests for failure scenarios.
- **Developer trace** — inspect agent messages and tool-call activity in the Streamlit interface.

## 🧠 System architecture

<p align="center"><img src="docs/architecture.svg" alt="Pune Tourist Explorer architecture diagram" width="100%"></p>

The diagram above shows the main application flow and the data/services used by the agent. The Mermaid source below keeps the architecture editable in GitHub Markdown.

```mermaid
flowchart TD
    U[User] --> UI[Streamlit Chat Interface]
    UI --> A[LangGraph Agent]
    A --> L[Gemini LLM]
    L -->|Tool selection| R[Tool Registry]
    R --> T1[Tourism RAG]
    R --> T2[Tourism SQL]
    R --> T3[Maps & Routes]
    R --> T4[Weather]
    T1 --> V[ChromaDB Vector Store]
    T1 --> K[Tourism Knowledge Base]
    T2 --> D[(SQLite Tourism Database)]
    T3 --> M[Maps API]
    T4 --> W[Weather API]
    T1 --> O[Tool Results]
    T2 --> O
    T3 --> O
    T4 --> O
    O --> A
    A --> F[Formatted Assistant Response]
    F --> UI
```

### How a request flows

1. The user asks a travel-related question in the Streamlit interface.
2. The LangGraph agent uses the LLM to decide whether a registered tool can help.
3. The application executes the selected tool, such as tourism retrieval, SQL lookup, routing, or weather.
4. Tool results are returned to the agent as context.
5. The agent produces a conversational response for the user.

**Important:** the LLM selects tools; the Python application executes them. External API results and retrieval results depend on the configured services and available data.

## 🧰 Tech stack

| Area | Technology |
|---|---|
| Language | Python |
| Agent orchestration | LangGraph |
| LLM / tool calling | Google Gemini, LangChain integration |
| Retrieval | RAG, embeddings, ChromaDB |
| Structured data | SQLite |
| User interface | Streamlit |
| API & configuration | Requests, python-dotenv |
| Testing | pytest |

## 📁 Repository structure

```text
.
├── app.py
├── data/
│   └── india_tourism.db
├── src/
│   ├── agents/
│   │   ├── graph.py
│   │   ├── tool_registry.py
│   │   └── response_formatters.py
│   ├── retrieval/
│   │   ├── chunking.py
│   │   ├── embeddings.py
│   │   ├── ingest.py
│   │   ├── retriever.py
│   │   ├── vector_store.py
│   │   └── evaluate_retrieval.py
│   ├── tools/
│   │   ├── tourism_rag.py
│   │   ├── tourism_sql.py
│   │   ├── maps.py
│   │   ├── weather.py
│   │   └── tool_result.py
│   └── utils/
├── tests/
├── test_agent_behavior.py
├── requirements.txt
└── .env.example
```

## ⚙️ Run locally

### 1. Clone the repository

```bash
git clone https://github.com/asishbisht/pune-agentic-rag-tourist-guide.git
cd pune-agentic-rag-tourist-guide
```

### 2. Create and activate a virtual environment

**Windows PowerShell**
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux**
```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure API keys

Copy the example environment file:

**Windows PowerShell**
```powershell
Copy-Item .env.example .env
```

**macOS / Linux**
```bash
cp .env.example .env
```

Add your own keys to `.env`:

```env
GEMINI_API_KEY=your_gemini_api_key
GOOGLE_MAPS_API_KEY=your_google_maps_api_key
OPENWEATHER_API_KEY=your_openweather_api_key
```

Keep `.env` private. Never commit real API keys or credentials.

### 5. Launch the application

```bash
streamlit run app.py
```

Streamlit will provide a local URL in the terminal to open the application.

> **Setup note:** external map and weather features require valid API credentials. Retrieval features also depend on the tourism knowledge base and local vector-store setup being available. Check the retrieval ingestion module and project configuration if running from a fresh clone requires an initial data-ingestion step.

## 🧪 Tests

The project includes tests for retrieval, tool-result validation, agent formatting and registry behavior, fallback paths, partial failures, and map-tool validation/error handling.

Run the automated test suite with:

```bash
python -m pytest
```

## 🎯 Project goals

This project is an exploration of how to combine:

- LLM-based tool selection with explicit application-side execution
- Retrieval grounding to reduce unsupported tourism answers
- Structured and semantic data access in one workflow
- External travel services behind reusable tool interfaces
- Testing and fallback design for more dependable agent behavior

## 🛣️ Roadmap

- [ ] Add a polished product walkthrough with real app screenshots
- [ ] Document data ingestion and vector-store initialization from a clean clone
- [ ] Add retrieval evaluation examples and metrics
- [ ] Improve user preference and itinerary handling
- [ ] Expand destination coverage and source documentation
- [ ] Add deployment guidance

## 👨‍💻 Author

**Asish Bisht**  
M.Sc. Data Science | AI, Machine Learning & Data Analytics

- GitHub: [@asishbisht](https://github.com/asishbisht)
- Project repository: [Pune Tourist Explorer](https://github.com/asishbisht/pune-agentic-rag-tourist-guide)

---

*Built as a learning and engineering project in Agentic AI, RAG, tool integration, and conversational applications.*
