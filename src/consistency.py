import re
from typing import Dict, List, Set


def _extract_numbers(text: str) -> Set[str]:
    # Extract integers and decimals (removing commas like 299,792 -> 299792)
    cleaned = text.replace(",", "")
    return set(re.findall(r"\b\d+(?:\.\d+)?\b", cleaned))


def check_numerical_consistency(claim: str, evidence: str) -> Dict:
    """
    Compares numbers/years present in the claim against the retrieved evidence passage.
    """
    claim_nums = _extract_numbers(claim)
    evidence_nums = _extract_numbers(evidence)

    if not claim_nums:
        return {"has_numbers": False, "conflict": False, "detail": "No numeric values in claim."}

    matched = claim_nums.intersection(evidence_nums)
    missing = claim_nums - evidence_nums

    if missing and evidence_nums:
        return {
            "has_numbers": True,
            "conflict": True,
            "detail": f"Numeric mismatch: claim states {sorted(missing)}, while evidence contains {sorted(evidence_nums)}.",
        }

    if matched:
        return {
            "has_numbers": True,
            "conflict": False,
            "detail": f"Numeric match confirmed: {sorted(matched)}.",
        }

    return {
        "has_numbers": True,
        "conflict": False,
        "detail": f"Claim numbers {sorted(claim_nums)} not directly comparable in evidence.",
    }