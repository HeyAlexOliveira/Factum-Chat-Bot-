import re
import unicodedata


TRUSTED_FACTS = []


def normalize_text(text):
    normalized = unicodedata.normalize('NFKD', str(text or ''))
    normalized = ''.join(char for char in normalized if not unicodedata.combining(char))
    normalized = re.sub(r'\s+', ' ', normalized).strip().lower()
    return normalized


def find_trusted_fact(claim_text):
    normalized = normalize_text(claim_text)
    for fact in TRUSTED_FACTS:
        for pattern in fact.get('patterns', []):
            if re.search(pattern, normalized):
                return fact
    return None


def is_future_candidacy_question(text):
    normalized = normalize_text(text)
    future_terms = ('2026', 'proxima eleicao', 'proximas eleicoes', 'vai ser candidato')
    return any(term in normalized for term in future_terms)
