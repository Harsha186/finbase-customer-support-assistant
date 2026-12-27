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
```

## Key Engineering Highlights
- **Data Cleaning & Normalization:** Fixed PDF font encoding artifacts where `₹` extracted as `■` or `n` (e.g., `n1,00,000` -> `₹1,00,000`) and stripped repeated boilerplate sections (`Sections 7–20`) plus duplicate FAQ entries (`Q011–Q100`) to yield 132 high-signal unique policy chunks.
- **Hallucination Prevention:** Enforced a cosine similarity threshold (`0.58`) alongside strict system-level grounding instructions and backend-constructed citations from actual retrieved metadata.
- **Conversation Memory:** Session-based query rewriting resolves follow-up questions (e.g., *"What if I close it after 26 months?"*) into standalone retrieval queries.

## Project Structure

```text
finbase-customer-support-assistant/
├── backend/
│   ├── app/
│   │   ├── main.py          # FastAPI endpoints & CORS configuration
│   │   ├── ingest.py        # PDF parsing, rupee normalization, deduplication & ChromaDB indexing
│   │   └── rag_engine.py    # Query rewriting, similarity retrieval & grounded Gemini generation
│   ├── data/                # 6 official FinBase policy PDFs (sample_1.pdf - sample_6.pdf)
│   ├── evaluation/
│   │   ├── evaluate.py      # Automated Recall@4, MRR & Answer Accuracy benchmark script
│   │   └── test_questions.json
│   ├── vector_store/        # Pre-built ChromaDB persistent index
│   └── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── App.jsx          # React chat UI with suggested prompts & source badges
│   │   └── index.css
│   └── package.json
├── .gitignore
└── README.md
```

## Evaluation Results (`evaluation/evaluate.py`)
- **Dataset:** 12 test cases across all 6 PDFs (factual, numerical, conditional, and out-of-scope queries)
- **Recall@4:** 91.7% (11/12)
- **MRR:** 0.917
- **Answer Accuracy:** 91.7% (11/12)

## Local Setup & Run Instructions

### 1. Backend (FastAPI)
```bash
cd backend
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
# Create .env with GEMINI_API_KEY=your_key
python -m app.ingest
uvicorn app.main:app --reload
```

### 2. Frontend (React + Vite)
```bash
cd frontend
npm install
# Create .env with VITE_API_URL=http://127.0.0.1:8000
npm run dev
```

## Live Deliverables
- **GitHub Repository:  https://github.com/Harsha186/finbase-customer-support-assistant.git
- **Frontend Live URL:  https://finbase-support-assistant.vercel.app
- **Backend API URL:** https://finbase-support-api-7k1b.onrender.com
- **5-Minute Walkthrough Video:https://www.loom.com/share/f0b83e3d79364adb8b29d56b970c122b
