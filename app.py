"""
Single-File Agentic RAG Application
Combines PDF-first RAG with intelligent fallback to external tools (Tavily, Wikipedia, arXiv)
Built with Streamlit, LangChain, and OpenAI
"""

import os
import io
import json
from typing import List, Dict, Optional, Tuple
from datetime import datetime
import streamlit as st
from dotenv import load_dotenv

# LangChain imports
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.tools import Tool
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.documents import Document

# External tool imports
import requests
from datetime import datetime

# Load environment variables
load_dotenv()


# ============================================================================
# STREAMLIT PAGE CONFIGURATION
# ============================================================================

st.set_page_config(
    page_title="Agentic RAG Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("🤖 Agentic RAG Assistant")
st.markdown("""
This assistant combines **PDF-first retrieval** with **intelligent external tool integration**.
Upload a PDF, ask questions, and get answers from the best available source.
""")


# ============================================================================
# INITIALIZE SESSION STATE
# ============================================================================

def initialize_session_state():
    """Initialize all session state variables"""
    if "pdf_processed" not in st.session_state:
        st.session_state.pdf_processed = False
    if "vector_store" not in st.session_state:
        st.session_state.vector_store = None
    if "pdf_documents" not in st.session_state:
        st.session_state.pdf_documents = []
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "api_keys_set" not in st.session_state:
        st.session_state.api_keys_set = False


initialize_session_state()


# ============================================================================
# SIDEBAR - API CONFIGURATION
# ============================================================================

with st.sidebar:
    st.header("⚙️ Configuration")
    
    # API Keys
    st.subheader("API Keys")
    openai_key = st.text_input(
        "OpenAI API Key",
        type="password",
        value=os.getenv("OPENAI_API_KEY", ""),
        help="Required for embeddings and LLM"
    )
    
    tavily_key = st.text_input(
        "Tavily API Key",
        type="password",
        value=os.getenv("TAVILY_API_KEY", ""),
        help="Optional: For web search capabilities"
    )
    
    # Settings
    st.subheader("RAG Settings")
    chunk_size = st.slider(
        "PDF Chunk Size",
        min_value=256,
        max_value=2048,
        value=1024,
        step=256,
        help="Size of text chunks for embedding"
    )
    
    chunk_overlap = st.slider(
        "Chunk Overlap",
        min_value=0,
        max_value=256,
        value=128,
        step=32,
        help="Overlap between consecutive chunks"
    )
    
    retrieval_k = st.slider(
        "Retrieved Chunks (k)",
        min_value=1,
        max_value=10,
        value=4,
        help="Number of chunks to retrieve from PDF"
    )
    
    confidence_threshold = st.slider(
        "PDF Confidence Threshold",
        min_value=0.0,
        max_value=1.0,
        value=0.5,
        step=0.1,
        help="Threshold to determine if PDF has sufficient answer"
    )
    
    # Validate API keys
    if openai_key:
        os.environ["OPENAI_API_KEY"] = openai_key
        st.session_state.api_keys_set = True
    if tavily_key:
        os.environ["TAVILY_API_KEY"] = tavily_key
    
    if not st.session_state.api_keys_set:
        st.warning("⚠️ OpenAI API key is required")
    else:
        st.success("✅ OpenAI API key configured")


# ============================================================================
# PDF PROCESSING FUNCTIONS
# ============================================================================

def process_pdf_upload(pdf_file) -> Tuple[bool, str, List[Document]]:
    """
    Process uploaded PDF and create vector store
    Returns: (success, message, documents)
    """
    try:
        if not st.session_state.api_keys_set:
            return False, "❌ OpenAI API key not configured", []
        
        # Save uploaded file temporarily
        temp_path = f"/tmp/{pdf_file.name}"
        with open(temp_path, "wb") as f:
            f.write(pdf_file.getbuffer())
        
        # Load PDF
        loader = PyPDFLoader(temp_path)
        documents = loader.load()
        
        if not documents:
            return False, "❌ No content found in PDF", []
        
        # Split text into chunks
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=st.session_state.get("chunk_size", 1024),
            chunk_overlap=st.session_state.get("chunk_overlap", 128),
            separators=["\n\n", "\n", " ", ""]
        )
        
        chunks = text_splitter.split_documents(documents)
        
        if not chunks:
            return False, "❌ Could not split PDF into chunks", []
        
        # Create embeddings
        embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
        
        # Create FAISS vector store
        vector_store = FAISS.from_documents(chunks, embeddings)
        
        # Clean up
        os.remove(temp_path)
        
        return True, f"✅ PDF processed: {len(chunks)} chunks created", chunks
    
    except Exception as e:
        return False, f"❌ PDF processing error: {str(e)}", []


def create_pdf_retriever(vector_store, k: int = 4):
    """Create a retriever from vector store"""
    if vector_store is None:
        return None
    return vector_store.as_retriever(search_kwargs={"k": k})


# ============================================================================
# EXTERNAL TOOLS
# ============================================================================

def tavily_search(query: str) -> str:
    """Search the web using Tavily API"""
    try:
        api_key = os.getenv("TAVILY_API_KEY")
        if not api_key:
            return "Tavily API key not configured"
        
        url = "https://api.tavily.com/search"
        payload = {
            "api_key": api_key,
            "query": query,
            "include_answer": True,
            "max_results": 5
        }
        
        response = requests.post(url, json=payload, timeout=10)
        response.raise_for_status()
        
        data = response.json()
        
        if data.get("answer"):
            return f"Web Search Result:\n{data['answer']}\n\nSources:\n" + \
                   "\n".join([f"- {r.get('title', 'N/A')}: {r.get('url', 'N/A')}" 
                              for r in data.get("results", [])[:3]])
        
        return "No results found"
    
    except Exception as e:
        return f"Web search error: {str(e)}"


def wikipedia_search(query: str) -> str:
    """Search Wikipedia for information"""
    try:
        import wikipedia
        
        results = wikipedia.search(query, results=3)
        if not results:
            return "No Wikipedia articles found"
        
        article_text = wikipedia.summary(results[0], sentences=5)
        return f"Wikipedia: {results[0]}\n\n{article_text}"
    
    except ImportError:
        return "Wikipedia library not installed"
    except Exception as e:
        return f"Wikipedia search error: {str(e)}"


def arxiv_search(query: str) -> str:
    """Search arXiv for academic papers"""
    try:
        import arxiv
        
        client = arxiv.Client()
        search = arxiv.Search(
            query=query,
            max_results=3,
            sort_by=arxiv.SortCriterion.SubmittedDate
        )
        
        results = []
        for paper in client.results(search):
            results.append(
                f"📄 {paper.title}\n"
                f"   Authors: {', '.join([author.name for author in paper.authors[:3]])}\n"
                f"   URL: {paper.entry_id}\n"
                f"   Summary: {paper.summary[:300]}...\n"
            )
        
        if not results:
            return "No arXiv papers found"
        
        return "Academic Papers from arXiv:\n\n" + "\n".join(results)
    
    except ImportError:
        return "arXiv library not installed"
    except Exception as e:
        return f"arXiv search error: {str(e)}"


# ============================================================================
# RAG AND EXTERNAL SEARCH FUNCTIONS
# ============================================================================


def answer_from_pdf(query: str, retriever, k: int = 4, confidence_threshold: float = 0.5) -> Tuple[str, List[Document], float]:
    """
    Try to answer question using PDF retrieval
    Returns: (answer, retrieved_docs, confidence_score)
    """
    if retriever is None:
        return "", [], 0.0
    
    try:
        # Retrieve relevant chunks
        retrieved_docs = retriever.get_relevant_documents(query)
        
        if not retrieved_docs:
            return "", [], 0.0
        
        # Simple relevance scoring based on content overlap
        query_words = set(query.lower().split())
        scores = []
        
        for doc in retrieved_docs:
            doc_words = set(doc.page_content.lower().split())
            overlap = len(query_words & doc_words)
            score = overlap / max(len(query_words), 1)
            scores.append(score)
        
        avg_confidence = sum(scores) / len(scores) if scores else 0.0
        
        # Build answer from retrieved chunks
        context = "\n\n".join([f"[Source: {doc.metadata.get('source', 'Unknown')} - "
                               f"Page {doc.metadata.get('page', 'N/A')}]\n{doc.page_content}"
                               for doc in retrieved_docs])
        
        # Generate answer using LLM
        llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0.7)
        
        prompt = PromptTemplate(
            input_variables=["context", "query"],
            template="""Based on the provided context from the PDF, answer the question.
If the context doesn't contain sufficient information, say so clearly.

Context:
{context}

Question: {query}

Answer (keep it concise):"""
        )
        
        formatted_prompt = prompt.format(context=context, query=query)
        answer = llm.predict(text=formatted_prompt)
        
        return answer.strip(), retrieved_docs, avg_confidence
    
    except Exception as e:
        return f"Error retrieving from PDF: {str(e)}", [], 0.0


def get_agent_answer(query: str, pdf_context: str = "") -> str:
    """
    Use external tools to answer question
    """
    try:
        llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0.7)
        
        # Try each tool and combine results
        results = []
        
        # Try web search first
        web_result = tavily_search(query)
        if web_result and "error" not in web_result.lower():
            results.append(f"Web Search:\n{web_result}")
        
        # Try Wikipedia
        wiki_result = wikipedia_search(query)
        if wiki_result and "error" not in wiki_result.lower():
            results.append(f"\nWikipedia:\n{wiki_result}")
        
        combined_context = "\n\n".join(results) if results else "No external sources found"
        
        # Generate final answer with LLM
        prompt = PromptTemplate(
            input_variables=["query", "context"],
            template="""Based on the following information sources, answer the question comprehensively.

Context from external sources:
{context}

Question: {query}

Provide a clear, accurate answer combining the information from sources above:"""
        )
        
        formatted_prompt = prompt.format(context=combined_context, query=query)
        answer = llm.predict(text=formatted_prompt)
        
        return answer.strip()
    
    except Exception as e:
        return f"External search error: {str(e)}"


def agentic_rag_answer(query: str, retriever, confidence_threshold: float = 0.5) -> Dict:
    """
    Main RAG function with intelligent routing:
    1. Try PDF first
    2. If confidence is low, use agent with external tools
    3. Return answer with source information
    """
    
    # Step 1: Try PDF retrieval
    pdf_answer, retrieved_docs, confidence = answer_from_pdf(
        query, 
        retriever, 
        confidence_threshold=confidence_threshold
    )
    
    # Step 2: Decide whether to use external tools
    use_external_tools = confidence < confidence_threshold or not retrieved_docs
    
    if use_external_tools and confidence < 0.8:
        # Use agent for external search
        pdf_context = f"PDF context available but confidence low ({confidence:.2f}). Try external tools."
        agent_answer = get_agent_answer(query, pdf_context)
        
        return {
            "answer": agent_answer,
            "source": "Agent (External Tools)",
            "confidence": confidence,
            "retrieved_docs": retrieved_docs,
            "used_pdf": False,
            "used_agent": True
        }
    else:
        # Use PDF answer
        return {
            "answer": pdf_answer,
            "source": "PDF Document",
            "confidence": confidence,
            "retrieved_docs": retrieved_docs,
            "used_pdf": True,
            "used_agent": False
        }


# ============================================================================
# MAIN STREAMLIT UI
# ============================================================================

def main():
    """Main Streamlit application"""
    
    # Store settings in session state
    st.session_state.chunk_size = st.sidebar.slider(
        "PDF Chunk Size",
        min_value=256,
        max_value=2048,
        value=1024,
        step=256,
        help="Size of text chunks for embedding"
    )
    
    st.session_state.chunk_overlap = st.sidebar.slider(
        "Chunk Overlap",
        min_value=0,
        max_value=256,
        value=128,
        step=32,
        help="Overlap between consecutive chunks"
    )
    
    st.session_state.retrieval_k = st.sidebar.slider(
        "Retrieved Chunks (k)",
        min_value=1,
        max_value=10,
        value=4,
        help="Number of chunks to retrieve from PDF"
    )
    
    st.session_state.confidence_threshold = st.sidebar.slider(
        "PDF Confidence Threshold",
        min_value=0.0,
        max_value=1.0,
        value=0.5,
        step=0.1,
        help="Threshold to determine if PDF has sufficient answer"
    )
    
    # Main content
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("📄 PDF Upload")
        pdf_file = st.file_uploader(
            "Upload a PDF file",
            type="pdf",
            help="The PDF will be processed and indexed for retrieval"
        )
        
        if pdf_file:
            if st.button("🔄 Process PDF", use_container_width=True):
                with st.spinner("Processing PDF..."):
                    success, message, docs = process_pdf_upload(pdf_file)
                    st.session_state.pdf_processed = success
                    st.session_state.pdf_documents = docs
                    
                    if success:
                        # Create vector store
                        embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
                        st.session_state.vector_store = FAISS.from_documents(
                            docs, embeddings
                        )
                    
                    st.info(message)
    
    with col2:
        st.subheader("📊 Stats")
        if st.session_state.pdf_processed and st.session_state.pdf_documents:
            st.metric("Chunks", len(st.session_state.pdf_documents))
            st.metric("Pages", len(set(d.metadata.get("page", 0) 
                                       for d in st.session_state.pdf_documents)))
    
    # Question section
    st.subheader("❓ Ask a Question")
    
    question = st.text_input(
        "Enter your question:",
        placeholder="What is the main topic of this document?",
        help="Ask anything about the uploaded PDF or general knowledge"
    )
    
    if question:
        if not st.session_state.api_keys_set:
            st.error("❌ Please configure OpenAI API key in the sidebar")
        else:
            # Get answer
            with st.spinner("Thinking..."):
                retriever = create_pdf_retriever(
                    st.session_state.vector_store,
                    k=st.session_state.retrieval_k
                )
                
                result = agentic_rag_answer(
                    question,
                    retriever,
                    confidence_threshold=st.session_state.confidence_threshold
                )
            
            # Display answer
            st.markdown("---")
            
            col1, col2 = st.columns([3, 1])
            with col1:
                st.markdown("### 💡 Answer")
                st.write(result["answer"])
            
            with col2:
                st.markdown("### 📍 Source")
                st.info(f"**{result['source']}**\nConfidence: {result['confidence']:.2%}")
            
            # Show retrieved chunks
            if result["retrieved_docs"]:
                with st.expander("📌 Retrieved PDF Chunks"):
                    for i, doc in enumerate(result["retrieved_docs"], 1):
                        st.markdown(f"**Chunk {i}** (Page {doc.metadata.get('page', 'N/A')})")
                        st.text(doc.page_content[:500] + "..." if len(doc.page_content) > 500 
                               else doc.page_content)
                        st.divider()
            
            # Add to chat history
            st.session_state.chat_history.append({
                "timestamp": datetime.now().isoformat(),
                "question": question,
                "answer": result["answer"],
                "source": result["source"],
                "confidence": result["confidence"]
            })
    
    # Chat history
    if st.session_state.chat_history:
        st.markdown("---")
        st.subheader("📚 Chat History")
        
        for i, chat in enumerate(reversed(st.session_state.chat_history), 1):
            with st.expander(f"Q: {chat['question'][:60]}..."):
                st.markdown(f"**Q:** {chat['question']}")
                st.markdown(f"**A:** {chat['answer']}")
                st.caption(f"Source: {chat['source']} | Confidence: {chat['confidence']:.2%}")


if __name__ == "__main__":
    main()
