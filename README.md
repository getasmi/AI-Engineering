# 🤖 Agentic RAG Assistant

A production-quality single-file Agentic Retrieval-Augmented Generation (RAG) application built with **Streamlit**, **LangChain**, and **OpenAI**.

## 📋 Features

- **PDF-First RAG**: Upload a PDF and get answers directly from its content
- **Intelligent Fallback**: When PDF doesn't have the answer, intelligently routes to external tools
- **Multi-Source Retrieval**:
  - 📄 **Tavily Web Search** - Current information, news, pricing
  - 📖 **Wikipedia** - General knowledge, history, definitions
  - 🔬 **arXiv** - Academic papers and research
- **Source Tracking**: Always shows which source was used for the answer
- **Confidence Scoring**: Displays confidence level for retrieved information
- **Chat History**: Keep track of all questions and answers
- **Clean UI**: Intuitive Streamlit interface with expandable sections

## 🛠️ Tech Stack

- **Python 3.8+**
- **Streamlit** - Web UI
- **LangChain** - RAG and agent orchestration
- **OpenAI GPT-3.5-turbo** - Language model
- **FAISS** - Vector database for PDF chunks
- **PyPDF2 / pdfplumber** - PDF processing
- **Tavily** - Web search API
- **Wikipedia API** - Knowledge retrieval
- **arXiv API** - Academic paper search

## 📦 Installation

### 1. Clone or Download the Project
```bash
cd path/to/your/project
```

### 2. Create a Virtual Environment (Recommended)
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS/Linux
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Set Up Environment Variables
```bash
# Copy .env.example to .env
cp .env.example .env

# Edit .env and add your API keys
# OPENAI_API_KEY=your_key_here
# TAVILY_API_KEY=your_key_here (optional)
```

### 5. Get API Keys

#### OpenAI API Key (Required)
1. Go to https://platform.openai.com/api-keys
2. Create a new API key
3. Add it to your `.env` file

#### Tavily API Key (Optional - for web search)
1. Go to https://tavily.com
2. Sign up and create an API key
3. Add it to your `.env` file (optional but recommended)

## 🚀 Running the Application

```bash
# Make sure your virtual environment is activated
streamlit run app.py
```

The application will open in your default browser at `http://localhost:8501`

## 💡 How to Use

### Basic Workflow

1. **Upload a PDF**
   - Click the file uploader in the main area
   - Select a PDF file
   - Click "Process PDF" button
   - Wait for the PDF to be processed (chunked and embedded)

2. **Ask Questions**
   - Type your question in the "Ask a Question" field
   - Press Enter or click the search button
   - The system will:
     - Search the PDF first
     - Evaluate confidence in the answer
     - If confident → return PDF answer
     - If not confident → use external tools (Tavily, Wikipedia, arXiv)

3. **View Results**
   - See the answer and source used
   - Expand "Retrieved PDF Chunks" to see what was extracted
   - Check confidence score
   - View chat history of all interactions

### Configuration (Sidebar)

- **PDF Chunk Size**: Size of text pieces for embedding (default: 1024 tokens)
- **Chunk Overlap**: Overlap between chunks (default: 128 tokens)
- **Retrieved Chunks (k)**: Number of chunks to retrieve (default: 4)
- **PDF Confidence Threshold**: Minimum confidence to use PDF answer (default: 0.5)

## 📊 Example Questions to Test

### PDF-First Questions (assuming you upload a relevant PDF):
- "What are the main topics covered?"
- "Summarize the key points"
- "What is mentioned about [specific topic]?"
- "Who are the authors?"

### External Tool Questions:
- "What is the latest news about [company/topic]?"
- "Define [technical term]"
- "Find recent research about [AI/ML topic]"
- "What happened with [current event]?"

### Mixed Queries:
- "Does the PDF mention [topic]? If not, search online"
- "Compare the PDF content with current information about [topic]"

## 🏗️ Project Structure

```
.
├── app.py                 # Main application (single file - all code here)
├── requirements.txt       # Python dependencies
├── .env.example          # Environment variables template
├── .env                  # Your actual API keys (create this from .env.example)
└── README.md            # This file
```

## ⚙️ How It Works

### 1. PDF Processing Pipeline
```
Upload PDF 
  ↓
Load with PyPDF2/pdfplumber
  ↓
Split into chunks (RecursiveCharacterTextSplitter)
  ↓
Create embeddings (OpenAI text-embedding-3-small)
  ↓
Store in FAISS vector database
  ↓
Ready for retrieval
```

### 2. RAG Answer Flow
```
User Question
  ↓
Retrieve from PDF (top-k chunks)
  ↓
Calculate confidence score
  ↓
IF confidence > threshold:
  └─→ Return PDF answer
  
ELSE:
  └─→ Invoke LangChain Agent
      ├─→ Tool 1: Tavily Web Search
      ├─→ Tool 2: Wikipedia Search
      └─→ Tool 3: arXiv Search
      └─→ Return best result
```

### 3. Confidence Scoring
- Based on word overlap between question and retrieved chunks
- Score ranges from 0.0 to 1.0
- User-configurable threshold in sidebar
- Helps determine whether to rely on PDF or external tools

## 🔧 Troubleshooting

### Issue: "OpenAI API key not configured"
**Solution**: 
- Add your OpenAI API key in the sidebar
- Or set `OPENAI_API_KEY` in your `.env` file

### Issue: PDF processing fails
**Solution**:
- Ensure the PDF is not corrupted
- Check that PDF has readable text (not just images)
- Try a different PDF file
- Check console for detailed error messages

### Issue: Slow responses
**Solution**:
- Reduce "PDF Chunk Size" in sidebar (faster embedding)
- Reduce "Retrieved Chunks (k)" (fewer chunks to process)
- Use `faiss-gpu` instead of `faiss-cpu` if you have a GPU

### Issue: "No results found" from external tools
**Solution**:
- Ensure Tavily API key is configured for web search
- Check internet connection
- Try different search terms
- arXiv search works best for academic topics

### Issue: Module not found errors
**Solution**:
```bash
# Reinstall all dependencies
pip install -r requirements.txt --force-reinstall

# Or install specific package
pip install langchain openai streamlit
```

## 📈 Performance Tips

1. **Optimal Chunk Size**: 512-1024 tokens (depends on document type)
2. **k Value**: 4-6 chunks usually sufficient for good coverage
3. **Confidence Threshold**: 0.4-0.6 for balanced PDF vs. external tools
4. **Overlap**: 10-20% of chunk size (128-256 for 1024 chunks)

## 🔐 Security Notes

- **Never commit `.env` file** with real API keys to version control
- **Keep API keys private** - rotate if accidentally exposed
- `.env` file is in `.gitignore` by default
- Store API keys in environment variables in production

## 📝 Code Quality

The entire application is written in **one file** (`app.py`) with:
- Clear function documentation
- Modular structure with logical sections
- Error handling for edge cases
- Type hints for better code clarity
- Comprehensive comments

## 🚀 Deployment

### Local Development
```bash
streamlit run app.py
```

### Streamlit Cloud
1. Push code to GitHub repository
2. Go to https://share.streamlit.io/
3. Connect your GitHub repo
4. Deploy!

### Docker (Optional)
```dockerfile
FROM python:3.10-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY app.py .
EXPOSE 8501

CMD ["streamlit", "run", "app.py"]
```

Run with: `docker build -t agentic-rag . && docker run -p 8501:8501 agentic-rag`

## 📚 Additional Resources

- [Streamlit Docs](https://docs.streamlit.io)
- [LangChain Documentation](https://python.langchain.com)
- [OpenAI API Reference](https://platform.openai.com/docs)
- [FAISS Documentation](https://github.com/facebookresearch/faiss)
- [Tavily API Docs](https://docs.tavily.com)

## 📄 License

This project is provided as-is for educational and commercial use.

## ✨ Features Highlights

✅ **Single file deployment** - No complex multi-file structure  
✅ **Production-ready** - Proper error handling and validation  
✅ **Easy to customize** - Well-organized, commented code  
✅ **Smart routing** - Automatic PDF vs. external tools decision  
✅ **Source tracking** - Always know where answers come from  
✅ **Modern UI** - Clean, intuitive Streamlit interface  
✅ **Scalable** - Add more tools/sources easily  
✅ **Well-documented** - This comprehensive README  

## 🤝 Contributing

Feel free to extend this project by:
- Adding more tools (Google Search, DuckDuckGo, etc.)
- Implementing different vector stores (Pinecone, Weaviate, etc.)
- Trying different LLMs (Llama, Claude, etc.)
- Improving UI/UX
- Adding database persistence

---

**Built with ❤️ using Streamlit, LangChain, and OpenAI**
