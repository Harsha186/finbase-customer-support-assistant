import os
import re
import fitz  # PyMuPDF
import chromadb
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
DB_DIR = os.path.join(os.path.dirname(__file__), "..", "vector_store")

CATEGORY_MAP = {
    "sample_1.pdf": "fixed_deposits_wealth",
    "sample_2.pdf": "payments_upi",
    "sample_3.pdf": "credit_cards",
    "sample_4.pdf": "savings_banking",
    "sample_5.pdf": "personal_loans",
    "sample_6.pdf": "kyc_security",
}

def clean_financial_text(text: str) -> str:
    # 1. Fix corrupted Rupee symbols ('■1,000' or 'n1,00,000' -> '₹1,00,000')
    text = re.sub(r"■(\d)", r"₹\1", text)
    text = re.sub(r"\bn(\d[\d,]*)", r"₹\1", text)
    
    # 2. Remove repeated Table of Contents lines
    text = re.sub(r"- \[Section \d+:.*?\]\(#section-\d+\)\n?", "", text)
    
    # 3. Truncate after Q010 in the FAQ directory (Q011-Q100 are exact duplicates of Q001-Q010)
    if "Q011:" in text:
        text = text.split("Q011:")[0]
        
    # 4. Normalize whitespace while preserving paragraph breaks
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()

def extract_section_heading(chunk_text: str, default_section: str) -> str:
    match = re.search(r"(Section \d+(?:\.\d+)?:\s*[^\n]+)", chunk_text)
    return match.group(1).strip() if match else default_section

def run_ingestion():
    print("Loading embedding model (all-MiniLM-L6-v2)...")
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    
    client = chromadb.PersistentClient(path=DB_DIR)
    # Delete existing collection if re-running to avoid duplicates
    try:
        client.delete_collection("finbase_kb")
    except Exception:
        pass
    collection = client.create_collection(name="finbase_kb", metadata={"hnsw:space": "cosine"})

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=750,
        chunk_overlap=120,
        separators=["\nSection ", "\nQ0", "\n\n", "\n", " "]
    )

    all_docs, all_metas, all_ids = [], [], []
    chunk_counter = 1

    for filename, category in CATEGORY_MAP.items():
        filepath = os.path.join(DATA_DIR, filename)
        if not os.path.exists(filepath):
            print(f"WARNING: {filename} not found in {DATA_DIR}")
            continue

        doc = fitz.open(filepath)
        full_text = ""
        page_map = []  # Track approximate character offsets to page numbers

        for page_num, page in enumerate(doc, start=1):
            page_text = page.get_text("text")
            start_idx = len(full_text)
            full_text += f"\n[PAGE_{page_num}]\n" + page_text

        cleaned = clean_financial_text(full_text)
        chunks = splitter.split_text(cleaned)

        current_section = "General Policy"
        current_page = 1

        for chunk in chunks:
            # Update page tracker if page marker is inside chunk
            page_matches = re.findall(r"\[PAGE_(\d+)\]", chunk)
            if page_matches:
                current_page = int(page_matches[-1])
            
            clean_chunk = re.sub(r"\[PAGE_\d+\]\n?", "", chunk).strip()
            if len(clean_chunk) < 40:
                continue

            current_section = extract_section_heading(clean_chunk, current_section)

            all_docs.append(clean_chunk)
            all_metas.append({
                "source": filename,
                "category": category,
                "page": current_page,
                "section": current_section
            })
            all_ids.append(f"chunk_{chunk_counter:04d}")
            chunk_counter += 1

    print(f"Generating embeddings for {len(all_docs)} cleaned chunks...")
    embeddings = embedder.encode(all_docs, show_progress_bar=True).tolist()

    # Insert in batches of 500
    for i in range(0, len(all_docs), 500):
        collection.add(
            ids=all_ids[i:i+500],
            documents=all_docs[i:i+500],
            embeddings=embeddings[i:i+500],
            metadatas=all_metas[i:i+500]
        )

    print(f"Done! Indexed {len(all_docs)} unique chunks into ChromaDB at {DB_DIR}.")

if __name__ == "__main__":
    run_ingestion()