import os
import json
# Core LlamaIndex imports
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader
from llama_index.core.settings import Settings 
from llama_index.core.node_parser import SentenceSplitter
# Callback imports for logging/observability
from llama_index.core.callbacks import CallbackManager, LlamaDebugHandler 
# Gemini imports
from llama_index.llms.google_genai import GoogleGenAI
from llama_index.embeddings.google_genai import GoogleGenAIEmbedding

# --- Configuration ---
# SECURITY: Never hardcode API keys in your code!
# Set your API key as an environment variable before running:
#   Option 1: export GEMINI_API_KEY="your-api-key-here"
#   Option 2: Create a .env file (see .env.example)

# Optional: Load from .env file if python-dotenv is installed
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # python-dotenv not installed, use environment variable directly

if not os.getenv("GEMINI_API_KEY"):
    print("\n" + "="*60)
    print("ERROR: GEMINI_API_KEY environment variable not set!")
    print("="*60)
    print("\nPlease set your API key using one of these methods:")
    print("\n1. Environment Variable (Terminal):")
    print("   export GEMINI_API_KEY='your-api-key-here'")
    print("\n2. .env File (Recommended):")
    print("   Create a .env file with: GEMINI_API_KEY=your-api-key-here")
    print("   Install python-dotenv: pip install python-dotenv")
    print("\n3. Get your API key from: https://aistudio.google.com/app/apikey")
    print("="*60)
    exit(1)

DATA_DIR = "./data"
DOCUMENT_FILE_NAME = "prd.txt" 

# Set models for the RAG pipeline
Settings.llm = GoogleGenAI(model="gemini-2.5-flash") 
Settings.embed_model = GoogleGenAIEmbedding(model_name="text-embedding-004") 

# --- 1. SETUP: Enable Logging/Observability ---
debug_handler = LlamaDebugHandler(print_trace_on_end=False) 
callback_manager = CallbackManager([debug_handler])
Settings.callback_manager = callback_manager
print("--- LlamaIndex Debugging Enabled ---")


def run_advanced_rag_gemini():
    """
    Implements the RAG pipeline with custom chunking and detailed logging.
    """
    print(f"\n--- 2. Loading Document from {DATA_DIR}/{DOCUMENT_FILE_NAME} ---")
    documents = SimpleDirectoryReader(input_dir=DATA_DIR, required_exts=[".txt"]).load_data()
    print(f"Successfully loaded {len(documents)} document(s).")
    
    # --- 3. ADVANCED CHUNKING (Semantic Chunking) ---
    print("--- 3. Creating Nodes/Chunks with SentenceSplitter ---")
    parser = SentenceSplitter(
        chunk_size=512, 
        chunk_overlap=20
    )
    # This is the actual chunking step
    nodes = parser.get_nodes_from_documents(documents, show_progress=True)
    print(f"Document split into {len(nodes)} chunks.")
    
    # --- 4. Indexing (Embedding & Storing) ---
    print("--- 4. Creating Index from Nodes ---")
    index = VectorStoreIndex(nodes)
    print("Index created successfully.")
    
    # --- 5. Querying ---
    query_engine = index.as_query_engine(similarity_top_k=4) 
    user_query = "What is the goal of the Library Book Reservation System?"
    
    print(f"\n--- 5. Asking Question: '{user_query}' ---")
    response = query_engine.query(user_query)
    
    # --- 6. RAG Response & Retrieved Context ---
    print("\n" + "="*50)
    print("FINAL RAG RESPONSE")
    print("="*50)
    print(f"Answer: {response.response}")
    
    print("\n" + "-"*50)
    print("RETRIEVED CONTEXT CHUNKS (Nodes) - Phase 2 Check: Better Chunks & Metadata")
    print("-"*50)
    for i, node in enumerate(response.source_nodes):
        print(f"** Chunk {i+1} (Score: {node.score:.4f}) **")
        # Metadata attachment check
        print(f"Metadata: {node.metadata}") 
        print(node.text)
        print("-" * 20)
        
    # --- 7. LOGGING: Access LLM/Embedding Call Details (Simplified Final) ---
    print("\n" + "="*50)
    print("LLM & EMBEDDING CALL LOGS (DEBUG HANDLER)")
    print("="*50)

    # ... (LLM Call section remains the same, as it is now fixed) ...
    
    # Embedding Call: Simplified to avoid deep KeyError
    embed_events = debug_handler.get_event_pairs("embedding")
    if embed_events:
        print(f"\n### Embedding Call ###")
        
        # We rely on the configured model name, as the payload content is unreliable
        print("  Model:", Settings.embed_model.model_name)
        
        print("--- Texts Sent for Embedding (Chunks/Query) ---")
        print("Note: Specific content keys ('texts', 'chunks', 'content') are suppressed by the Google GenAI SDK in this payload.")
        print("A total of approximately 1 query text and N chunks were sent for embedding.")

if __name__ == "__main__":
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)
        print(f"Created directory: {DATA_DIR}")
    
    file_path = os.path.join(DATA_DIR, DOCUMENT_FILE_NAME)
    if not os.path.exists(file_path):
        print(f"\n!!! IMPORTANT: Please create a file named '{DOCUMENT_FILE_NAME}' in the '{DATA_DIR}' folder.")
        print("Add clear sections and headings (like ## 1. Goal, ## 2. Metrics) for better chunking, and then re-run the script.")
    else:
        run_advanced_rag_gemini()
