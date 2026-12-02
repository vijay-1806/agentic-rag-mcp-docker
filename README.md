# Agentic RAG with Model Context Protocol (MCP) & Docker

A decoupled, production-ready **Agentic RAG** system built using the **Model Context Protocol (MCP v2 Python SDK)**, **Google Gemini**, and **ChromaDB**, containerized with **Docker** for remote SSE/HTTP communication.

Instead of hardcoding retrieval logic inside a monolithic chatbot, this project exposes a local PDF knowledge base as a standalone MCP microservice that any MCP-compatible AI client or agent can dynamically query.

---

## Architecture

```text
┌───────────────────────────┐         HTTP / SSE          ┌─────────────────────────────────┐
│     MCP Host & Client     │ ◄─────────────────────────► │    Docker Container (Port 8050) │
│   (mcp_host_client.py)    │   http://localhost:8050/sse │       (mcp_rag_server.py)       │
│                           │                             │                                 │
│  • Google Gemini LLM      │                             │  • MCPServer (FastMCP v2)       │
│  • Dynamic Tool Calling   │                             │  • Tool: search_local_docs()    │
└───────────────────────────┘                             │  • ChromaDB + Gemini Embeddings │
                                                          └─────────────────────────────────┘
```

### How It Works
1. **Dynamic Decision-Making:** When a user asks a question, Gemini evaluates whether external context is needed based on the exposed MCP tool schema (`search_local_docs`).
2. **Remote Tool Execution:** If document knowledge is required, the client sends a JSON-RPC request over **Server-Sent Events (SSE)** to the Dockerized MCP server.
3. **Retrieval & Synthesis:** The MCP server queries the local Chroma vector database and streams the relevant chunks back to Gemini to generate a grounded response.

---

## Project Structure

```text
RAG-CHATBOT/
├── docs/                  # Source PDF documents (e.g., Spam_Classifier.pdf)
├── vector_db/             # Persisted ChromaDB vector store (generated via ingest.py)
├── ingest.py              # Splits PDFs into chunks and generates Gemini embeddings
├── mcp_rag_server.py      # Standalone MCP Server exposing the RAG search tool over SSE
├── mcp_host_client.py     # Interactive CLI Host connecting Gemini LLM to the MCP Server
├── Dockerfile             # Container configuration for the MCP Server
├── requirements.txt       # Python dependencies
├── .env.example           # Template for environment variables
└── .gitignore             # Excludes secrets, virtual environments, and local DB files
```

---

## Prerequisites

- **Python 3.12+**
- **Docker** (installed and running)
- **Google Gemini API Key**

---

## Setup & Execution

### 1. Clone the Repository & Configure Environment
```bash
git clone https://github.com<your-username>/agentic-rag-mcp-docker.git
cd agentic-rag-mcp-docker

cp .env.example .env
# Add your GOOGLE_API_KEY inside the .env file
```

### 2. Generate the Vector Database
Create a virtual environment, install dependencies, and ingest your PDF documents from the `docs/` folder:
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

python3 ingest.py
```

### 3. Build & Run the Dockerized MCP Server (Terminal 1)
Package the MCP server and the generated `vector_db` into a Docker container and expose it on port `8050`:
```bash
docker build --network=host -t rag-mcp-server .
docker run -p 8050:8050 --env-file .env rag-mcp-server
```
The MCP server will start listening at `http://0.0.0`.

### 4. Run the Gemini MCP Host Client (Terminal 2)
Open a second terminal, activate the virtual environment, and start the interactive chat client:
```bash
source venv/bin/activate
python3 mcp_host_client.py
```

---

## Example Usage

- **General Query (No MCP Tool Call):**
  ```text
  You: Hello, who are you?
  AI: Hello! I am an AI assistant...
  ```
- **Document-Specific Query (Triggers Docker MCP Tool):**
  ```text
  You: Summarize the Spam Classifier document.
  🤖 [Gemini calling Docker MCP Tool: search_local_docs with {'query': 'Spam Classifier summary'}]
  AI: Based on the document, the Spam Classifier project...
  ```

---

## Tech Stack

- **Protocol:** Model Context Protocol (`mcp` v2 Python SDK)
- **LLM & Embeddings:** Google Gemini (`gemini-3.5-flash-lite`, `models/gemini-embedding-001`)
- **Vector Store & Orchestration:** ChromaDB, LangChain
- **Deployment:** Docker (SSE / HTTP Transport)
