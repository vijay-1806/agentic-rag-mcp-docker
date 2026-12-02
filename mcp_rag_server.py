import os
import warnings

warnings.filterwarnings("ignore")

from dotenv import load_dotenv
from mcp.server.mcpserver import MCPServer

load_dotenv()

mcp = MCPServer("LocalRAGServer")

DB_DIR = "vector_db"
_vector_store = None

def get_vector_store():
    """Lazy load ChromaDB only when the tool is actually called."""
    global _vector_store
    if _vector_store is None:
        from langchain_google_genai import GoogleGenerativeAIEmbeddings
        from langchain_chroma import Chroma
        embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
        _vector_store = Chroma(persist_directory=DB_DIR, embedding_function=embeddings)
    return _vector_store

@mcp.tool()
def search_local_docs(query: str) -> str:
    """Searches the local PDF documents (Spam_Classifier.pdf) in the vector database for relevant information."""
    try:
        vector_store = get_vector_store()
        results = vector_store.similarity_search(query, k=3)
        if not results:
            return "No relevant information found in local documents."
        
        formatted_chunks = []
        for doc in results:
            source = doc.metadata.get("source", "Unknown")
            page = doc.metadata.get("page", "?")
            formatted_chunks.append(f"[Source: {source}, Page {page}]\n{doc.page_content}")
        
        return "\n\n---\n\n".join(formatted_chunks)
    except Exception as e:
        return f"Error searching vector database: {str(e)}"

if __name__ == "__main__":
    mcp.run(transport="sse", host="0.0.0.0", port=8050)
