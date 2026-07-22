# Cost-Efficient RAG Document Q&A

## Overview

This project is a Retrieval-Augmented Generation (RAG) application built to answer questions from a collection of PDF documents. Instead of relying only on the LLM's knowledge, the application retrieves relevant information from the uploaded documents and generates grounded answers with source references.

The main objective was to build a low-cost RAG solution using ChromaDB while evaluating its retrieval quality, response latency, and overall performance.

---

## Features

- Upload and process PDF documents
- Automatic document chunking
- HuggingFace embeddings for semantic search
- ChromaDB as the vector database
- Metadata-based filtering
- Top-K document retrieval
- Grounded responses using Groq LLM
- Source citations for every answer
- Query latency and token usage tracking
- Evaluation script for testing the system

---

## Tech Stack

- Python
- Streamlit
- LangChain
- ChromaDB
- HuggingFace Sentence Transformers
- Groq API
- Pandas

---

## Project Structure

```
RAG Document Q&A
│
├── app.py
├── evaluation.py
├── test_ques.json
├── evaluation_results.csv
├── requirements.txt
├── .env
├── chroma_db/
└── research_papers/
```

---

## Installation

Clone the repository and install the required packages.

```bash
git clone <repository-url>

cd RAG Document Q&A

pip install -r requirements.txt
```

---

## Environment Variables

Create a `.env` file and add your Groq API key.

```
GROQ_API_KEY=your_api_key
```

---

## Running the Application

Start the Streamlit application:

```bash
streamlit run app.py
```

Once the vector database is created, you can ask questions directly from the uploaded documents.

---

## Running Evaluation

To evaluate the system on predefined questions:

```bash
python evaluation.py
```

The evaluation results will be saved as:

```
evaluation_results.csv
```

---

## How it Works

1. PDF documents are loaded.
2. Documents are split into smaller chunks.
3. Embeddings are generated using a HuggingFace model.
4. Chunks are stored in ChromaDB.
5. Relevant chunks are retrieved based on the user's question.
6. The retrieved context is passed to the LLM to generate a grounded answer.
7. The application also displays retrieved sources, latency, and token usage.

---

## Future Improvements

- Hybrid search (BM25 + Vector Search)
- FastAPI deployment
- Better retrieval evaluation metrics
- Multi-document search
- Cloud deployment
