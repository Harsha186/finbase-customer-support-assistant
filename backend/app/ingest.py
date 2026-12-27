import os
import re
import time
import fitz  # PyMuPDF
import chromadb
from dotenv import load_dotenv
from google import genai
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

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
    # 1. Fix corrupted Rupee symbols
    text = re.sub(r"■(\d)", r"₹\1", text)
    text = re.sub(r"\bn(\d[\d,]*)", r"₹\1", text)

    # 2. Remove Table of Contents links
    text = re.sub(r"- \[Section \d+:.*?\]\(#section-\d+\)\n?", "", text)

    # 3. Remove repetitive boilerplate Sections 7-20 (identical copies of Section 6/4)
    text = re.sub(r"Section (?:[7-9]|1\d|20):.*?(?=Section 21:|Section 22:|Section 23:)", "", text, flags=re.DOTALL)

    # 4. Truncate duplicate FAQs after Q010 (Q011-Q100 are exact duplicates)
    if "Q011:" in text:
        text = text.split("Q011:")[0]

    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()

def extract_section_heading(chunk_text: str, default_section: str) -> str:
    match = re.search(r"(Section \d+(?:\.\d+)?:\s*[^\n]+)", chunk_text)
    return match.group(1).strip() if match else default_section

def embed_texts(client: genai.Client, texts: list[str]) -> list[list[float]]:
    embeddings = []
    batch_size = 90
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        res = client.models.embed_content(model="gemini-embedding-001", contents=batch)
        embeddings.extend([e.values for e in res.embeddings])
        if i + batch_size < len(texts):
            print("Embedded 90 chunks. Waiting 65s for Gemini free-tier quota window reset...")
            time.sleep(65)
    return embeddings
def run_ingestion():
    print("Initializing Gemini embedding client...")
    llm_client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

    client = chromadb.PersistentClient(path=DB_DIR)
    try:
        client.delete_collection("finbase_kb")
    except Exception:
        pass
    collection = client.create_collection(name="finbase_kb", metadata={"hnsw:space": "cosine"})

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=850,
        chunk_overlap=120,
        separators=["\nSection ", "\nQ0", "\n\n", "\n", " "]
    )

    all_docs, all_metas, all_ids = [], [], []
    chunk_counter = 1

    for filename, category in CATEGORY_MAP.items():
        filepath = os.path.join(DATA_DIR, filename)
        if not os.path.exists(filepath):
            continue

        doc = fitz.open(filepath)
        full_text = ""
        for page_num, page in enumerate(doc, start=1):
            full_text += f"\n[PAGE_{page_num}]\n" + page.get_text("text")

        cleaned = clean_financial_text(full_text)
        chunks = splitter.split_text(cleaned)

        current_section = "General Policy"
        current_page = 1

        for chunk in chunks:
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

    print(f"Generating Gemini embeddings for {len(all_docs)} deduplicated chunks...")
    embeddings = embed_texts(llm_client, all_docs)

    for i in range(0, len(all_docs), 500):
        collection.add(
            ids=all_ids[i:i+500],
            documents=all_docs[i:i+500],
            embeddings=embeddings[i:i+500],
            metadatas=all_metas[i:i+500]
        )

    print(f"Done! Indexed {len(all_docs)} unique chunks into ChromaDB.")

if __name__ == "__main__":
    run_ingestion()