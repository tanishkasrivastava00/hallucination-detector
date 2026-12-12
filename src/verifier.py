from typing import Dict, List
import numpy as np
from sentence_transformers import CrossEncoder
from src.consistency import check_numerical_consistency


def _softmax(logits: np.ndarray) -> np.ndarray:
    exp = np.exp(logits - np.max(logits))
    return exp / exp.sum()


class ClaimVerifier:
    # cross-encoder/nli-deberta-v3-small outputs logits in order: [contradiction, entailment, neutral]
    LABELS = ["contradiction", "entailment", "neutral"]

    def __init__(self, model_name: str = "cross-encoder/nli-deberta-v3-small"):
        self.nli_model = CrossEncoder(model_name)

    def score_pair(self, evidence_text: str, claim: str) -> Dict[str, float]:
        # Premise = retrieved evidence, Hypothesis = claim (Guide Section 6.4)
        logits = self.nli_model.predict([(evidence_text, claim)])[0]
        probs = _softmax(np.array(logits, dtype=float))
        return {
            "contradiction": round(float(probs[0]), 4),
            "entailment": round(float(probs[1]), 4),
            "neutral": round(float(probs[2]), 4),
        }

    def verify_claim(
        self,
        claim: str,
        passages: List[Dict],
        entailment_threshold: float = 0.65,
        contradiction_threshold: float = 0.65,
        use_consistency: bool = True,
    ) -> Dict:
        if not passages:
            return {
                "claim": claim,
                "status": "UNCERTAIN",
                "confidence": 0.0,
                "evidence": "No relevant passage found in the knowledge base above similarity threshold.",
                "source": "None",
                "date": "-",
                "similarity": 0.0,
                "nli_scores": {"entailment": 0.0, "contradiction": 0.0, "neutral": 1.0},
                "explanation": "Insufficient evidence retrieved; conservative fallback applied (lack of evidence ≠ falsehood).",
            }

        evaluated = []
        for p in passages:
            scores = self.score_pair(p["text"], claim)
            num_check = check_numerical_consistency(claim, p["text"]) if use_consistency else {"conflict": False, "detail": ""}
            evaluated.append((p, scores, num_check))

        # Prioritize passages with strongest decisive NLI signal (entailment or contradiction)
        best_passage, best_scores, best_num = max(
            evaluated,
            key=lambda item: max(item[1]["entailment"], item[1]["contradiction"]),
        )

        ent = best_scores["entailment"]
        con = best_scores["contradiction"]
        neu = best_scores["neutral"]

        # Conservative Decision Logic (Guide Section 5.2)
        if con >= contradiction_threshold or (use_consistency and best_num["conflict"] and ent < 0.80):
            status = "CONTRADICTED"
            confidence = max(con, 0.85 if best_num["conflict"] else con)
            reason = (
                f"Evidence directly conflicts with claim (NLI Contradiction={con:.2f}). "
                f"{best_num['detail']}"
            ).strip()
        elif ent >= entailment_threshold and not (use_consistency and best_num["conflict"]):
            status = "SUPPORTED"
            confidence = ent
            reason = (
                f"Evidence entails the claim with no material conflict (NLI Entailment={ent:.2f}). "
                f"{best_num['detail']}"
            ).strip()
        else:
            status = "UNCERTAIN"
            confidence = neu
            reason = (
                f"NLI signals are inconclusive or neutral (Entailment={ent:.2f}, Contradiction={con:.2f}, Neutral={neu:.2f})."
            )

        return {
            "claim": claim,
            "status": status,
            "confidence": round(confidence, 4),
            "evidence": best_passage["text"],
            "source": best_passage["source"],
            "date": best_passage["date"],
            "similarity": best_passage["similarity"],
            "nli_scores": best_scores,
            "explanation": reason,
        }