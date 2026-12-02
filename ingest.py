import os
from dotenv import load_dotenv
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma

# Load environment variables (reads GOOGLE_API_KEY from .env)
load_dotenv()

# Directory paths
DATA_DIR = "docs"
DB_DIR = "vector_db"

def load_pdfs_from_folder(folder_path):
    """Reads all PDF files from the specified directory using pypdf."""
    documents = []
    if not os.path.exists(folder_path):
        return documents

    for filename in os.listdir(folder_path):
        if filename.endswith(".pdf"):
            file_path = os.path.join(folder_path, filename)
            reader = PdfReader(file_path)
            for page_num, page in enumerate(reader.pages):
                text = page.extract_text()
                if text:
                    documents.append(
                        Document(
                            page_content=text,
                            metadata={"source": filename, "page": page_num + 1}
                        )
                    )
    return documents

def build_vector_database():
    """Splits text into chunks, generates embeddings, and saves to ChromaDB."""
    print(f"Loading PDF documents from '{DATA_DIR}'...")
    documents = load_pdfs_from_folder(DATA_DIR)
    
    if not documents:
        print(f"No PDF files found in '{DATA_DIR}'. Please add files and try again.")
        return

    print(f"Successfully loaded {len(documents)} document pages.")

    # Split documents into smaller chunks for accurate retrieval
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    chunks = text_splitter.split_documents(documents)
    print(f"Created {len(chunks)} text chunks.")

    # Initialize the active Google Gemini Embedding model
    print("Generating embeddings and saving to Vector DB...")
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    
    # Store chunks and embeddings in a persistent Chroma database
    Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=DB_DIR
    )
    print(f"Success! Vector database has been saved to '{DB_DIR}'.")

if __name__ == "__main__":
    build_vector_database()
