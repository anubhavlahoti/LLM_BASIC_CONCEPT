# LLM Concepts

Small, runnable examples of core LLM techniques. Each example lives in its own folder with its own setup guide.

## Examples

| Example | What it shows | Stack |
|---------|---------------|-------|
| [RAG Concept](RAG%20Concept) | Answers questions about a document: chunking, embeddings, vector search and generation, with the retrieved chunks and their scores printed | Python, LlamaIndex, Google Gemini |

## Getting Started

You need Python 3.9 or later and a [Google Gemini API key](https://aistudio.google.com/app/apikey).

```bash
git clone https://github.com/anubhavlahoti/llm-concepts.git
cd "llm-concepts/RAG Concept"

python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env      # then add your GEMINI_API_KEY
python simple_rag_gemini.py
```

See the [RAG Concept README](RAG%20Concept/README.md) for how the pipeline works and how to use your own documents.

## License

[MIT](LICENSE)
