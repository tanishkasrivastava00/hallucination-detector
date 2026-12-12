import json
import sys
import time
from pathlib import Path
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from src.retriever import EvidenceRetriever
from src.verifier import ClaimVerifier


def keyword_baseline(claim: str, kb_docs: list) -> str:
    claim_words = set(claim.lower().replace(".", "").split())
    best_overlap = 0.0
    for doc in kb_docs:
        doc_words = set(doc["text"].lower().replace(".", "").split())
        overlap = len(claim_words & doc_words) / max(len(claim_words), 1)
        best_overlap = max(best_overlap, overlap)
    if best_overlap >= 0.55:
        return "SUPPORTED"
    elif best_overlap >= 0.35:
        return "CONTRADICTED"
    return "UNCERTAIN"


def similarity_baseline(claim: str, retriever: EvidenceRetriever) -> str:
    passages = retriever.retrieve(claim, top_k=1, min_similarity=0.0)
    if not passages:
        return "UNCERTAIN"
    sim = passages[0]["similarity"]
    if sim >= 0.65:
        return "SUPPORTED"
    elif sim >= 0.45:
        return "CONTRADICTED"
    return "UNCERTAIN"


def run_evaluation():
    with open(ROOT / "data" / "test_claims.json", "r", encoding="utf-8") as f:
        dataset = json.load(f)

    retriever = EvidenceRetriever(str(ROOT / "data" / "knowledge_base.json"))
    verifier = ClaimVerifier()

    y_true = [item["label"] for item in dataset]
    methods = {
        "Keyword Baseline": lambda c: keyword_baseline(c, retriever.documents),
        "Similarity Baseline": lambda c: similarity_baseline(c, retriever),
        "Retrieval + NLI": lambda c: verifier.verify_claim(
            c, retriever.retrieve(c, top_k=3), use_consistency=False
        )["status"],
        "Combined System (NLI + Checks)": lambda c: verifier.verify_claim(
            c, retriever.retrieve(c, top_k=3), use_consistency=True
        )["status"],
    }

    rows = []
    for name, fn in methods.items():
        preds = []
        t0 = time.perf_counter()
        for item in dataset:
            preds.append(fn(item["claim"]))
        elapsed_ms = ((time.perf_counter() - t0) / len(dataset)) * 1000

        acc = accuracy_score(y_true, preds)
        macro_f1 = f1_score(y_true, preds, average="macro", zero_division=0)
        rows.append({
            "Method": name,
            "Accuracy": f"{acc:.2%}",
            "Macro-F1": f"{macro_f1:.3f}",
            "Avg Latency (ms/claim)": f"{elapsed_ms:.1f}",
        })

    df = pd.DataFrame(rows)
    print("\n=== Evaluation Results on Held-Out Test Claims ===\n")
    print(df.to_string(index=False))


if __name__ == "__main__":
    run_evaluation()