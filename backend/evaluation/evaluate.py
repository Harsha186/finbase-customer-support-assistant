import json
import os
from app.rag_engine import FinBaseRAG

def run_eval():
    rag = FinBaseRAG()
    eval_path = os.path.join(os.path.dirname(__file__), "test_questions.json")
    with open(eval_path, "r", encoding="utf-8") as f:
        tests = json.load(f)

    total = len(tests)
    retrieval_hits = 0
    mrr_sum = 0.0
    answer_passes = 0

    print(f"{'Question':<55} | {'Src Match':<9} | {'Ans Pass':<8}")
    print("-" * 80)

    for idx, t in enumerate(tests):
        res = rag.ask(t["question"], conversation_id=f"eval_{idx}")
        sources = [s["document"] for s in res["sources"]]
        expected_src = t["expected_source"]

        if expected_src == "NONE":
            src_hit = len(sources) == 0 or not res["grounded"]
            rr = 1.0 if src_hit else 0.0
        else:
            src_hit = expected_src in sources
            rr = 1.0 / (sources.index(expected_src) + 1) if src_hit else 0.0

        if src_hit:
            retrieval_hits += 1
        mrr_sum += rr

        ans_lower = res["answer"].lower()
        kw_hit = all(kw.lower() in ans_lower for kw in t["expected_keywords"])
        if kw_hit:
            answer_passes += 1

        print(f"{t['question'][:53]:<55} | {str(src_hit):<9} | {str(kw_hit):<8}")

    print("-" * 80)
    print(f"Recall@4: {retrieval_hits}/{total} ({retrieval_hits/total:.1%})")
    print(f"MRR:      {mrr_sum/total:.3f}")
    print(f"Answer Accuracy: {answer_passes}/{total} ({answer_passes/total:.1%})")

if __name__ == "__main__":
    run_eval()