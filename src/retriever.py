import json
from pathlib import Path
from typing import Dict, List
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


class EvidenceRetriever:
    def __init__(self, kb_path: str = "data/knowledge_base.json", model_name: str = "all-MiniLM-L6-v2"):
        self.kb_path = Path(kb_path)
        self.documents: List[Dict] = self._load_kb()
        self.encoder = SentenceTransformer(model_name)
        passages = [doc["text"] for doc in self.documents]
        self.doc_embeddings = self.encoder.encode(passages, convert_to_numpy=True) if passages else np.array([])

    def _load_kb(self) -> List[Dict]:
        if not self.kb_path.exists():
            return []
        with open(self.kb_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def retrieve(self, claim: str, top_k: int = 3, min_similarity: float = 0.28) -> List[Dict]:
        if not self.documents or len(self.doc_embeddings) == 0:
            return []
        claim_vec = self.encoder.encode([claim], convert_to_numpy=True)
        scores = cosine_similarity(claim_vec, self.doc_embeddings)[0]
        ranked_indices = np.argsort(scores)[::-1][:top_k]
        results = []
        for idx in ranked_indices:
            sim_score = float(scores[idx])
            if sim_score >= min_similarity:
                doc = self.documents[idx]
                results.append({
                    "id": doc["id"],
                    "source": doc["source"],
                    "date": doc.get("date", "Unknown"),
                    "text": doc["text"],
                    "similarity": round(sim_score, 4),
                })
        return results
