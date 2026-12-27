# FinBase AI Customer Support Assistant (RAG)

An AI-powered FinTech Customer Support Assistant built with FastAPI, ChromaDB, Sentence Transformers, Gemini API, and React. It answers customer queries strictly grounded in FinBase's six financial policy PDFs with document-level citations, conversation memory, and hallucination safeguards.

## System Architecture

```mermaid
flowchart TD
    A[6 FinBase Policy PDFs] --> B[PyMuPDF Extraction & Cleaning]
    B --> C[Rupee Symbol Fix & FAQ Deduplication]
    C --> D[Section-Aware Chunking: 750 chars / 120 overlap]
    D --> E[all-MiniLM-L6-v2 Embeddings]
    E --> F[(ChromaDB Persistent Vector Store)]
    
    G[Customer Query] --> H[Session History Query Rewriter]
    H --> I[Cosine Similarity Retrieval + Threshold]
    F --> I
    I --> J{Relevant Context Found?}
    J -- Yes --> K[Gemini 3.5 Flash-Lite Grounded Prompt]
    J -- No --> L[Safe Abstention Response]
    K --> M[Answer + Verified Source Metadata Citations]