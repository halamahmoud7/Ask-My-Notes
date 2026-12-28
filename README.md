# Ask My Notes 📖

A small Retrieval-Augmented Generation (RAG) project that answers questions from your own study notes, in English or Arabic, and shows the source of each answer.

## The problem

Students collect many lecture notes and files, and finding one specific answer takes time. A general chatbot can answer quickly, but it may invent information or answer from sources that don't match the course.

## The solution

1. **Load** `.txt`, `.md` and `.pdf` files.
2. **Split** them into small overlapping chunks.
3. **Retrieve** the most relevant chunks using TF-IDF and cosine similarity, with light Arabic and English text normalization.
4. **Generate** an answer from those chunks only, with citations, using an LLM (optional).

If no chunk is relevant enough, the app says so without calling the LLM.

Without an LLM configured, the app runs in **retrieval-only mode** and shows the best matching passage.

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
# or from the terminal
python rag.py "What is overfitting?"
# tests
python -m pytest
```

## Add an LLM (optional)

Any OpenAI-compatible API works. Example with [Ollama](https://ollama.com) running locally (macOS / Linux):

```bash
ollama pull llama3.2
export LLM_BASE_URL=http://localhost:11434/v1
export LLM_MODEL=llama3.2
streamlit run app.py
```

For a hosted provider, also set `LLM_API_KEY`. Never commit your key. With a hosted provider, the retrieved passages are sent to that provider.

## Limitations

- Retrieval matches words, not meaning: synonyms and different word forms can be missed.
- A question that shares a word with the notes may retrieve an unrelated passage.
- An Arabic question won't find an answer written in English, and the reverse.
- Scanned PDFs are not supported, and Arabic text extraction from PDFs can be unreliable.

## Next steps

- Semantic search with multilingual embeddings.
- A larger evaluation set to measure retrieval accuracy.

## Author

Hala Mahmoud, Software Engineering Student, Gaza, Palestine
