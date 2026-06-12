import os
import re
import sys
import difflib
import unicodedata
import requests

FACT_CHECK_API_URL = 'https://factchecktools.googleapis.com/v1alpha1/claims:search'

MIN_API_MATCH_SIMILARITY = 0.80

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.normpath(os.path.join(ROOT_DIR, '..'))
LOCAL_FACTCHECKEXPLORER = os.path.join(PROJECT_DIR, 'factcheckexplorer-main')

STOPWORDS = {
    'a', 'o', 'os', 'as', 'um', 'uma', 'uns', 'umas', 'de', 'do', 'da', 'dos', 'das',
    'em', 'no', 'na', 'nos', 'nas', 'com', 'por', 'para', 'que', 'e', 'é', 'se', 'não',
    'ao', 'à', 'às', 'pelo', 'pela', 'pelos', 'pelas', 'como', 'mais', 'mas', 'ou',
    'via', 'sua', 'seu', 'este', 'esta', 'esse', 'essa', 'aquele', 'aquela', 'entre',
    'sobre', 'ser', 'foi', 'será', 'era', 'tão', 'já', 'ainda', 'sem', 'mesmo',
    'também', 'após', 'contra', 'desde', 'até', 'vezes', 'quanto', 'quem', 'onde',
    'quando', 'porquê', 'por', 'porque', 'há'
}

PERSON_TOKENS = {
    'lula', 'bolsonaro', 'jair', 'haddad', 'dilma', 'temer', 'ciro', 'serra', 'alckmin',
    'brasil', 'brasileiro', 'brasileira', 'tse', 'pt', 'psdb', 'ptb', 'psol', 'pmdb'
}

if os.path.exists(LOCAL_FACTCHECKEXPLORER) and LOCAL_FACTCHECKEXPLORER not in sys.path:
    sys.path.insert(0, LOCAL_FACTCHECKEXPLORER)


def search_fact_check_api(query, language='pt', num_results=5):
    """Consulta a API oficial Google Fact Check Tools."""
    api_key = os.environ.get('FACT_CHECK_API_KEY')
    
    print(f"[API] 🔍 Consultando Google Fact Check API: '{query}'")
    print(f"[API] Chave configurada: {'✅ SIM' if api_key else '❌ NÃO'}")

    official_results = []

    if api_key:
        params = {
            'query': query,
            'languageCode': language,
            'pageSize': num_results,
            'key': api_key,
        }
        try:
            response = requests.get(FACT_CHECK_API_URL, params=params, timeout=12)
            response.raise_for_status()
            payload = response.json()
            official_results = normalize_google_claims(payload.get('claims', []))
            print(f"[API] ✅ Google API retornou {len(official_results)} resultados")
        except requests.RequestException as e:
            print(f"[API] ❌ Erro na Google API: {e}")
            official_results = []
    else:
        print("[API] ⚠️ Nenhuma chave FACT_CHECK_API_KEY encontrada")

    if official_results:
        print("[API] Usando resultados da Google Fact Check API")
        return official_results

    print("[API] API não retornou resultados → usando fallback (factcheckexplorer)")
    try:
        return search_factcheckexplorer(query, language=language, num_results=num_results)
    except Exception:
        return []


def search_factcheckexplorer(query, language='pt', num_results=5):
    try:
        from factcheckexplorer.factcheckexplorer import FactCheckLib
    except ImportError:
        return []

    try:
        fact_check = FactCheckLib(
            query=query,
            language=language,
            num_results=num_results,
        )
        raw_response = fact_check.fetch_data()
        if not raw_response:
            return []
        parsed_response = fact_check.clean_json(raw_response)
        return fact_check.extract_info(parsed_response)
    except Exception:
        return []


def normalize_google_claims(claims):
    normalized = []
    for claim in claims:
        reviews = claim.get('claimReview') or []
        first_review = reviews[0] if reviews else {}
        publisher = first_review.get('publisher') or {}

        normalized.append({
            'Claim': claim.get('text') or '',
            'Source Name': publisher.get('name') or publisher.get('site') or '',
            'Source URL': first_review.get('url') or '',
            'Verdict': first_review.get('textualRating') or first_review.get('title') or '',
            'Review Publication Date': first_review.get('reviewDate') or claim.get('claimDate') or '',
            'Image URL': '',
            'Tags': build_tags(claim, first_review),
        })
    return normalized


def build_tags(claim, review):
    tags = []
    if claim.get('claimant'):
        tags.append(claim['claimant'])
    if claim.get('languageCode'):
        tags.append(claim['languageCode'])
    if review.get('languageCode'):
        tags.append(review['languageCode'])
    return tags


def normalize_text(text):
    normalized = unicodedata.normalize('NFKD', str(text or ''))
    normalized = ''.join(char for char in normalized if not unicodedata.combining(char))
    normalized = re.sub(r'[^\w\s]', ' ', normalized.lower())
    return re.sub(r'\s+', ' ', normalized).strip()


def tokenize(text):
    return [token for token in re.findall(r'\w+', normalize_text(text)) if token not in STOPWORDS]


def claim_similarity(query, claim):
    query_tokens = tokenize(query)
    claim_tokens = tokenize(claim)
    if not query_tokens or not claim_tokens:
        return 0.0

    strong_query = [token for token in query_tokens if token not in PERSON_TOKENS and len(token) > 3 and not token.isdigit()]
    strong_claim = [token for token in claim_tokens if token not in PERSON_TOKENS and len(token) > 3 and not token.isdigit()]

    if strong_query and not set(strong_query) & set(strong_claim):
        return 0.0

    common = set(query_tokens) & set(claim_tokens)
    if not common:
        return 0.0

    if len(common) <= 1 and len(query_tokens) > 2:
        return 0.0

    query_normalized = normalize_text(query)
    claim_normalized = normalize_text(claim)
    sequence_score = difflib.SequenceMatcher(None, query_normalized, claim_normalized).ratio()
    token_score = len(common) / max(len(set(query_tokens) | set(claim_tokens)), 1)

    return max(sequence_score, token_score)


def best_api_match(results, query=None):
    if not results:
        return None

    if query:
        scored = []
        for result in results:
            if not result.get('Claim') or not result.get('Verdict'):
                continue
            score = claim_similarity(query, result.get('Claim', ''))
            scored.append((score, result))

        if not scored:
            return None

        scored.sort(key=lambda item: item[0], reverse=True)
        best_score, best_result = scored[0]

        print(f"[API] Melhor similaridade encontrada: {best_score:.3f}")

        if best_score >= MIN_API_MATCH_SIMILARITY:
            best_result['_match_score'] = round(best_score, 4)
            print(f"[API] ✅ Usando resultado da API (similaridade {best_score:.3f})")
            return best_result
        else:
            print(f"[API] ⚠️ Similaridade baixa ({best_score:.3f}) → Ignorando e usando dataset local")
            return None

    for result in results:
        if result.get('Claim') and result.get('Verdict'):
            return result
    return results[0] if results else None