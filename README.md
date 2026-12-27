# FinBase AI Customer Support Assistant (RAG)

An AI-powered FinTech Customer Support Assistant built with FastAPI, ChromaDB, Gemini API (`gemini-embedding-001` & `gemini-3.5-flash-lite`), and React. It answers customer queries strictly grounded in FinBase's six financial policy PDFs with document-level citations, conversation memory, and hallucination safeguards.

## System Architecture

```mermaid
flowchart TD
    A[6 FinBase Policy PDFs] --> B[PyMuPDF Extraction & Cleaning]
    B --> C[Rupee Symbol Fix & Boilerplate/FAQ Deduplication]
    C --> D[Section-Aware Chunking: 850 chars / 120 overlap]
    D --> E[gemini-embedding-001 Embeddings]
    E --> F[(ChromaDB Persistent Vector Store)]
    
    G[Customer Query] --> H[Session History Query Rewriter]
    H --> I[Cosine Similarity Retrieval + Threshold]
    F --> I
    I --> J{Relevant Context Found?}
    J -- Yes --> K[Gemini 3.5 Flash-Lite Grounded Prompt]
    J -- No --> L[Safe Abstention Response]
    K --> M[Answer + Verified Source Metadata Citations]


## Live Deliverables
- **Frontend Live URL: https://finbase-support-assistant.vercel.app
- **Backend API URL: https://finbase-support-api-7k1b.onrender.com
