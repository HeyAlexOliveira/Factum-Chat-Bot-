import difflib
import re
import unicodedata

from models import Claim


def _normalize_text(text):
    normalized = unicodedata.normalize('NFKD', str(text or ''))
    normalized = ''.join(char for char in normalized if not unicodedata.combining(char))
    normalized = re.sub(r'[^\w\s]', ' ', normalized.lower())
    return re.sub(r'\s+', ' ', normalized).strip()


def find_similar_local_claim(claim_text):
    query = _normalize_text(claim_text)
    if not query:
        return None

    best_claim = None
    best_score = 0.0

    for claim in Claim.query.all():
        candidate = _normalize_text(claim.claim_text)
        if not candidate:
            continue

        score = difflib.SequenceMatcher(None, query, candidate).ratio()
        if score > best_score:
            best_claim = claim
            best_score = score

    if not best_claim:
        return None

    return best_claim, round(best_score, 4)
