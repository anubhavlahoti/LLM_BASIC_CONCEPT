# Advanced RAG Implementation with Google Gemini

A production-ready implementation of Retrieval-Augmented Generation (RAG) using LlamaIndex and Google Gemini AI. This project demonstrates advanced RAG techniques including custom chunking, semantic search, observability, and secure API key management.

## Overview

This project implements an advanced RAG pipeline that:
1. Loads documents from a local directory
2. Splits documents into semantic chunks with configurable overlap
3. Creates vector embeddings using Google's text-embedding-004 model
4. Stores embeddings in a vector index for fast retrieval
5. Retrieves relevant chunks based on semantic similarity
6. Generates contextual responses using Google Gemini 2.5 Flash
7. Provides detailed logging and observability for debugging

## Features

- **Advanced Chunking**: Semantic chunking with SentenceSplitter (512 tokens, 20 overlap)
- **Custom Retrieval**: Configurable top-k retrieval with similarity scoring
- **Observability**: Built-in debugging and logging using LlamaDebugHandler
- **Metadata Tracking**: Full metadata preservation for source attribution
- **Secure Configuration**: Environment-based API key management with .env support
- **Production-Ready**: Proper error handling, validation, and security practices

## Prerequisites

- Python 3.9+
- Google Gemini API key ([Get one here](https://aistudio.google.com/app/apikey))

## Installation

### 1. Create Virtual Environment

```bash
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 2. Install Dependencies

```bash
# Core dependencies
pip install llama-index-core llama-index-llms-google-genai llama-index-embeddings-google-genai

# Optional: For .env file support (recommended)
pip install python-dotenv
```

Or create a requirements.txt:

```bash
# requirements.txt
llama-index-core>=0.10.0
llama-index-llms-google-genai>=0.1.0
llama-index-embeddings-google-genai>=0.1.0
python-dotenv>=1.0.0
```

Then install:
```bash
pip install -r requirements.txt
```

## Configuration

### Secure API Key Setup (IMPORTANT!)

**Never hardcode API keys in your code!** Use one of these methods:

#### Option 1: Environment Variable (Quick Start)

```bash
export GEMINI_API_KEY="your-api-key-here"
python simple_rag_gemini.py
```

#### Option 2: .env File (Recommended)

1. Copy the example file:
   ```bash
   cp .env.example .env
   ```

2. Edit `.env` and add your API key:
   ```
   GEMINI_API_KEY=your-actual-api-key-here
   ```

3. Install python-dotenv:
   ```bash
   pip install python-dotenv
   ```

4. Run the script:
   ```bash
   python simple_rag_gemini.py
   ```

The `.env` file is automatically ignored by git (see `.gitignore`).

## Project Structure

```
rag_concept/
├── simple_rag_gemini.py    # Main RAG implementation with advanced features
├── data/                    # Document directory
│   └── prd.txt             # Sample PRD document
├── .env.example            # Environment variable template
├── .gitignore              # Git ignore rules (protects secrets)
├── requirements.txt        # Python dependencies (optional)
├── venv/                   # Virtual environment (not tracked)
└── README.md               # This file
```

## Usage

### Running the RAG System

```bash
python simple_rag_gemini.py
```

### Expected Output

```
--- LlamaIndex Debugging Enabled ---

--- 2. Loading Document from ./data/prd.txt ---
Successfully loaded 1 document(s).

--- 3. Creating Nodes/Chunks with SentenceSplitter ---
Document split into 8 chunks.

--- 4. Creating Index from Nodes ---
Index created successfully.

--- 5. Asking Question: 'What is the primary goal of ASP Claim process?' ---

==================================================
FINAL RAG RESPONSE
==================================================
Answer: The primary goal of the ASP Claim process is to create a new ASP
Claim data structure and develop a utility that enables the generation of
Credit Notes (CN) for ASPs based on predefined business logic, validations,
and financial year rules.

--------------------------------------------------
RETRIEVED CONTEXT CHUNKS (Nodes)
--------------------------------------------------
** Chunk 1 (Score: 0.8542) **
Metadata: {'file_name': 'prd.txt', 'file_path': './data/prd.txt'}
[Retrieved document text...]
```

## How It Works

### RAG Pipeline Architecture

```
┌─────────────────────────────────────────────────────────────┐
│ 1. Document Loading                                         │
│    └─> SimpleDirectoryReader loads .txt files               │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│ 2. Chunking (Semantic)                                      │
│    └─> SentenceSplitter: 512 tokens, 20 overlap            │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│ 3. Embedding                                                │
│    └─> text-embedding-004 (Google GenAI)                    │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│ 4. Vector Indexing                                          │
│    └─> VectorStoreIndex (in-memory)                         │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│ 5. Query Processing                                         │
│    └─> User query embedded with same model                  │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│ 6. Retrieval (Top-K)                                        │
│    └─> Retrieve top 4 most similar chunks                   │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│ 7. Generation                                               │
│    └─> Gemini 2.5 Flash generates answer with context       │
└─────────────────────────────────────────────────────────────┘
```

### Key Components

**Advanced Chunking:**
```python
parser = SentenceSplitter(
    chunk_size=512,      # Larger chunks for more context
    chunk_overlap=20     # Overlap to preserve context across boundaries
)
nodes = parser.get_nodes_from_documents(documents, show_progress=True)
```

**Observability Setup:**
```python
debug_handler = LlamaDebugHandler(print_trace_on_end=False)
callback_manager = CallbackManager([debug_handler])
Settings.callback_manager = callback_manager
```

**Custom Query Engine:**
```python
query_engine = index.as_query_engine(similarity_top_k=4)
```

## Customization

### Change LLM Model

```python
Settings.llm = GoogleGenAI(model="gemini-1.5-pro")  # More powerful
# or
Settings.llm = GoogleGenAI(model="gemini-1.5-flash")  # Faster
```

### Adjust Chunk Size and Overlap

```python
parser = SentenceSplitter(
    chunk_size=1024,     # Larger chunks for more context
    chunk_overlap=50     # More overlap for better continuity
)
```

### Modify Retrieval Parameters

```python
query_engine = index.as_query_engine(
    similarity_top_k=5,           # Retrieve more chunks
    response_mode="tree_summarize" # Different synthesis mode
)
```

### Change Embedding Model

```python
Settings.embed_model = GoogleGenAIEmbedding(model_name="text-embedding-005")
```

### Customize Your Query

Edit line 60 in `simple_rag_gemini.py`:
```python
user_query = "Your custom question here?"
```

## Adding Your Own Documents

1. Place `.txt` files in the `data/` directory
2. Update `DOCUMENT_FILE_NAME` or add multiple files
3. Run the script

**Tip:** Structure your documents with clear sections and headings for better chunking:
```
## 1. Objective
[Content here]

## 2. Scope
[Content here]
```

## Security Best Practices

### What We Implemented

✅ **No Hardcoded API Keys**: API keys loaded from environment variables
✅ **.gitignore Protection**: Secrets and credentials excluded from git
✅ **.env.example Template**: Clear instructions for users
✅ **Error Messages**: Helpful guidance when API key is missing
✅ **Optional dotenv**: Graceful fallback if python-dotenv not installed

### Before Pushing to GitHub

Always run these checks:

```bash
# Check for exposed secrets
grep -r "API" . --exclude-dir=venv
grep -r "KEY" . --exclude-dir=venv
grep -r "sk-" . --exclude-dir=venv  # OpenAI keys
grep -r "AIza" . --exclude-dir=venv  # Google keys

# Verify .gitignore is working
git status
# Should NOT show .env file
```

### If You Accidentally Exposed an API Key

1. **Immediately revoke the key** at [Google AI Studio](https://aistudio.google.com/app/apikey)
2. **Generate a new key**
3. **Clear git history** (see GitHub's guide on removing sensitive data)
4. **Update your .env** with the new key

## Supported Models

### LLM Models
- `gemini-2.5-flash` (default) - Fast and efficient
- `gemini-1.5-pro` - Most capable
- `gemini-1.5-flash` - Balanced performance

### Embedding Models
- `text-embedding-004` (default) - Latest model
- `text-embedding-005` - Experimental

## Advanced Features

### 1. Observability & Debugging

The script includes comprehensive logging:

```python
# Event tracking for LLM and embedding calls
llm_events = debug_handler.get_event_pairs("llm")
embed_events = debug_handler.get_event_pairs("embedding")
```

### 2. Metadata Preservation

Each chunk retains full metadata:

```python
for node in response.source_nodes:
    print(f"Metadata: {node.metadata}")
    # Shows: file_name, file_path, chunk_id, etc.
```

### 3. Similarity Scoring

All retrieved chunks include similarity scores:

```python
print(f"Chunk {i+1} (Score: {node.score:.4f})")
```

## Troubleshooting

### API Key Error

```
ERROR: GEMINI_API_KEY environment variable not set!
```

**Solution:**
- Set environment variable: `export GEMINI_API_KEY="your-key"`
- Or create `.env` file with your key
- Get key from: https://aistudio.google.com/app/apikey

### Import Error

```
ModuleNotFoundError: No module named 'llama_index'
```

**Solution:**
```bash
pip install llama-index-core llama-index-llms-google-genai llama-index-embeddings-google-genai
```

### No Documents Found

```
!!! IMPORTANT: Please create a file named 'prd.txt' in the 'data' folder.
```

**Solution:** Add `.txt` files to the `data/` directory

### Authentication Error

```
API key not valid
```

**Solution:**
- Verify your API key is correct
- Check if key has expired
- Ensure no extra spaces or quotes in `.env`

## Performance Optimization

### For Large Documents

1. **Increase chunk size** for better context:
   ```python
   chunk_size=1024
   ```

2. **Adjust retrieval count**:
   ```python
   similarity_top_k=10
   ```

3. **Use persistent storage** (add Chroma/Pinecone)

### For Faster Responses

1. **Use gemini-2.5-flash** (default)
2. **Reduce chunk overlap**:
   ```python
   chunk_overlap=10
   ```
3. **Lower retrieval count**:
   ```python
   similarity_top_k=2
   ```

## Limitations

- In-memory vector storage (not persisted between runs)
- Only processes `.txt` files
- Single document source per query
- No conversation history/multi-turn support

## Future Enhancements

- [ ] Persistent vector storage (Chroma, Pinecone)
- [ ] Multi-format support (PDF, DOCX, CSV, HTML)
- [ ] Conversation history and context management
- [ ] REST API wrapper with FastAPI
- [ ] Streaming responses
- [ ] Query refinement and follow-up questions
- [ ] Hybrid search (keyword + semantic)
- [ ] Re-ranking for better results
- [ ] Document summarization
- [ ] Batch processing for multiple documents

## Resources

- [LlamaIndex Documentation](https://docs.llamaindex.ai/)
- [Google Gemini API](https://ai.google.dev/)
- [RAG Concepts](https://docs.llamaindex.ai/en/stable/getting_started/concepts.html)
- [LlamaIndex Chunking Strategies](https://docs.llamaindex.ai/en/stable/module_guides/loading/node_parsers/)
- [Environment Variable Security](https://12factor.net/config)

## Contributing

Contributions are welcome! Areas for improvement:
- Additional file format support
- Better chunking strategies
- Query optimization
- UI/web interface
- Docker containerization

## License

MIT License

## Security Notice

⚠️ **Never commit API keys or secrets to version control!**

This project includes:
- `.gitignore` to protect sensitive files
- `.env.example` as a template
- Environment-based configuration

Always review your commits before pushing to ensure no secrets are exposed.
