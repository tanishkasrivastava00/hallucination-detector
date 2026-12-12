import re
from typing import List


OPINION_PREFIXES = (
    "i think", "i believe", "in my opinion", "arguably", "perhaps", "maybe", "probably"
)


def _extract_subject_phrase(sentence: str) -> str:
    """Extracts a lightweight leading noun phrase before the first verb for pronoun resolution."""
    match = re.match(
        r"^([A-Z][A-Za-z0-9\s\-]{1,45}?)\s+(?:is|was|are|were|has|have|had|became|created|introduced|landed)\b",
        sentence.strip(),
    )
    return match.group(1).strip() if match else ""


def extract_claims(text: str) -> List[str]:
    """
    Splits input text into individual factual claims while preserving entity context
    and filtering out questions or subjective opinions.
    """
    if not text or not text.strip():
        return []

    # Split on sentence boundaries while avoiding decimals (e.g., 24.6)
    raw_sentences = re.split(r"(?<!\d)(?<=[.!?])\s+(?=[A-Z0-9])", text.strip())

    claims: List[str] = []
    last_subject = ""

    for sentence in raw_sentences:
        clean = sentence.strip()
        if not clean or clean.endswith("?"):
            continue

        lower = clean.lower()
        if any(lower.startswith(prefix) for prefix in OPINION_PREFIXES):
            continue

        # Split compound clauses joined by ', and ' or '; ' when both sides look like full clauses
        sub_clauses = re.split(r";\s+|,\s+and\s+(?=[A-Z]|it\b|they\b|he\b|she\b)", clean)

        for clause in sub_clauses:
            clause = clause.strip()
            if len(clause.split()) < 3:
                continue

            # Resolve leading pronoun ("It was completed..." -> "The Eiffel Tower was completed...")
            if last_subject and re.match(r"^(It|They|He|She)\b", clause):
                clause = re.sub(r"^(It|They|He|She)\b", last_subject, clause, count=1)

            detected_subject = _extract_subject_phrase(clause)
            if detected_subject:
                last_subject = detected_subject

            if not clause.endswith("."):
                clause += "."

            claims.append(clause)

    return claims