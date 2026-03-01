# 🧠 RAG-Assistant: Agentic Document Intelligence

A premium, production-grade **Retrieval-Augmented Generation (RAG)** system featuring a **multi-agentic LangGraph architecture**, **ML-driven document clustering**, and a high-fidelity **Streamlit** dashboard.

---

## 🚀 Key Features

### 🤖 Multi-Agentic Orchestration
Powered by **LangGraph** and **LangChain**, the system utilizes a **ReAct (Reasoning and Action) Agent** that dynamically decides between:
*   **Internal Knowledge Base**: High-priority search within your local PDFs, TXTs, and website crawls.
*   **Wikipedia**: Real-time retrieval for general knowledge context.
*   **Arxiv**: Deep-dive search for academic and scientific papers.

### 🧬 "Specialist" ML Layer
Unlike traditional RAG systems, this pipeline includes an **Unsupervised ML Layer** before vector storage:
*   **K-Means Clustering**: Documents are semantically grouped into clusters using OpenAI Embeddings.
*   **Topic Enrichment**: An LLM-driven synthesizer labels each cluster with a theme, allowing for smarter, metadata-guided retrieval.

### ⚡ Professional API & UI
*   **FastAPI Backend**: A high-performance async API with lifespan management for pre-indexing data.
*   **Premium Streamlit Dashboard**: A "WOW" factor UI featuring custom glassmorphism, Space Grotesk typography, and fluid CSS animations.
*   **Local-First Priority**: Configured to prioritize your private data over public sources when name collisions occur.

---

## 🛠️ Tech Stack

*   **Logic**: Python 3.13, LangGraph, LangChain
*   **ML/Vectors**: Scikit-Learn (K-Means), FAISS, OpenAI Embeddings
*   **API**: FastAPI, Uvicorn, Pydantic
*   **Frontend**: Streamlit (with Custom CSS/Animations)
*   **Deployment**: Environment variables via `.env`, Python virtual environments

---

## 📁 Project Structure

```text
.
├── main.py                 # FastAPI Application & Orchestration
├── streamlit_app.py        # Premium Chatbot Frontend
├── src/
│   ├── document_ingestion/ # Loaders & ML Clustering Layer
│   ├── vectorstore/        # FAISS & Embedding Logic
│   ├── graph_builder/      # LangGraph Topology
│   ├── nodes/              # ReAct Agent & Logic Nodes
│   └── state/              # Typed State Management
├── data/                   # Your Local Document Repository
└── tests/                  # Integrity & Logic Tests
```

---

## ⚙️ Installation & Setup

### 1. Clone the repository
```bash
git clone https://github.com/sxs6596/RAG-Assistant.git
cd RAG-Assistant
```

### 2. Configure Environment
Create a `.env` file in the root directory:
```env
OPENAI_API_KEY=your_api_key_here
USER_AGENT=RAG-Assistant-Agent
```

### 3. Install Dependencies
```bash
# Recommended using pip or uv
pip install -r requirements.txt
```

---

## 🏃 Run the Application

### Start the Backend Service
This will ingest data from the `data/` folder, run the ML clustering layer, and start the API.
```bash
KMP_DUPLICATE_LIB_OK=TRUE python3 main.py
```

### Start the Frontend Dashboard
In a new terminal, launch the premium chatbot UI:
```bash
streamlit run streamlit_app.py --server.port 8502
```

Open your browser to: **[http://localhost:8502](http://localhost:8502)**

---

## 👨‍💻 Author
**Siva Sri Harsha Suthapalli**
*Full Stack AI Engineer *
