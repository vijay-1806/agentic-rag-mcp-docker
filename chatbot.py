import os
import streamlit as st
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# Load environment variables (reads GOOGLE_API_KEY from .env)
load_dotenv()

# Path to the existing vector database created by ingest.py
DB_DIR = "vector_db"

# Configure the Streamlit web page
st.set_page_config(page_title="Enterprise RAG Chatbot", page_icon="🤖")
st.title("🤖 Document Intelligence Chatbot")
st.caption("Ask questions based on your custom PDF knowledge base.")

def format_docs(docs):
    """Combines retrieved document chunks into a single context string."""
    return "\n\n".join(doc.page_content for doc in docs)

@st.cache_resource
def initialize_rag_chain():
    """Loads the Vector DB, initializes the LLM, and builds the modern LCEL RAG chain."""
    
    # 1. Initialize the exact same embedding model used in ingest.py
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    
    # 2. Connect to the existing persistent Chroma vector database
    vector_db = Chroma(
        persist_directory=DB_DIR,
        embedding_function=embeddings
    )
    retriever = vector_db.as_retriever(search_kwargs={"k": 3})

    # 3. Initialize the active Gemini LLM
    llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0.2)

    # 4. Define the system prompt to strictly enforce document-based answers
    system_prompt = (
        "You are a helpful AI assistant. Use the following retrieved context to answer "
        "the user's question accurately. If the answer cannot be found in the context, "
        "politely state that you do not have that information in your documents. "
        "Do not make up answers.\n\n"
        "Context:\n{context}"
    )
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
    ])

    # 5. Build the RAG pipeline using LangChain Expression Language (LCEL)
    rag_chain = (
        {"context": retriever | format_docs, "input": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    
    return rag_chain

# Verify that the vector database exists before starting the app
if not os.path.exists(DB_DIR):
    st.error(f"Vector database '{DB_DIR}' not found! Please run 'python3 ingest.py' first.")
    st.stop()

# Initialize the RAG pipeline
rag_chain = initialize_rag_chain()

# Initialize session state to store chat history
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Hello! Ask me anything about your uploaded documents."}
    ]

# Render previous chat messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Capture new user input
if user_query := st.chat_input("Type your question here..."):
    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.markdown(user_query)

    # Generate and display the assistant's response
    with st.chat_message("assistant"):
        with st.spinner("Searching documents and generating answer..."):
            answer = rag_chain.invoke(user_query)
            st.markdown(answer)
            
    st.session_state.messages.append({"role": "assistant", "content": answer})
