import os
import re
import json

from models import Claim


ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(ROOT_DIR, 'ml')
MODEL_PATH = os.path.join(MODEL_DIR, 'factum_model.joblib')
METRICS_PATH = os.path.join(MODEL_DIR, 'metrics.json')
MIN_CONFIDENCE_TO_CLASSIFY = 0.65


def _load_json_election_claims():
    dataset_paths = [
        os.path.join(ROOT_DIR, 'data', 'election_claims.json'),
        os.path.join(ROOT_DIR, 'data', 'dataset.json'),
    ]
    dataset_path = next((path for path in dataset_paths if os.path.exists(path)), None)
    if not dataset_path:
        return []

    try:
        with open(dataset_path, encoding='utf-8') as source:
            return json.load(source)
    except Exception:
        return []


def load_training_examples():
    examples = []
    seen_texts = set()

    for row in Claim.query.all():
        text = str(row.claim_text or '').strip()
        label = normalize_training_label(row.verdict)
        if not text or label == 'indeterminado':
            continue
        if text.lower() in seen_texts:
            continue
        seen_texts.add(text.lower())
        examples.append({'text': text, 'label': label})

    for row in _load_json_election_claims():
        text = str(row.get('Claim') or row.get('text') or '').strip()
        label = normalize_training_label(row.get('Verdict') or row.get('label'))
        if not text or label == 'indeterminado' or text.lower() in seen_texts:
            continue
        seen_texts.add(text.lower())
        examples.append({'text': text, 'label': label})

    return examples


def predict_claim_with_ml(claim_text):
    """
    Prediz usando o modelo salvo; se ele não existir, treina em memória.
    
    ✨ NOVO: Suporta múltiplos modelos treinados por train_models_comparison.py
    """
    try:
        from joblib import load
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import Pipeline
    except ImportError:
        return {
            'result': 'indeterminado',
            'confidence': 0.35,
            'details': 'ML indisponível: instale as dependências do requirements.txt.',
        }

    if os.path.exists(MODEL_PATH):
        try:
            model = load(MODEL_PATH)
            prediction = model.predict([claim_text])[0]
            confidence = calculate_confidence(model, claim_text)
            return build_ml_response(prediction, confidence, saved_model=True)
        except Exception as e:
            print(f"⚠️ Erro ao carregar modelo salvo: {e}. Usando fallback...")

    training_examples = load_training_examples()
    texts = [example['text'] for example in training_examples]
    labels = [example['label'] for example in training_examples]
    unique_labels = sorted(set(labels))

    if len(texts) < 4 or len(unique_labels) < 2:
        return {
            'result': 'indeterminado',
            'confidence': 0.35,
            'details': 'Dataset local ainda pequeno para treinar o modelo de ML.',
        }

    model = Pipeline([
        ('tfidf', TfidfVectorizer(ngram_range=(1, 2), max_features=12000)),
        ('classifier', LogisticRegression(max_iter=1000, solver='lbfgs')),
    ])
    model.fit(texts, labels)

    prediction = model.predict([claim_text])[0]
    confidence = calculate_confidence(model, claim_text)

    return build_ml_response(prediction, confidence, saved_model=False)


def calculate_confidence(model, claim_text):
    """Calcula confiança da predição."""
    confidence = 0.55
    classifier = model.named_steps.get('classifier')

    if classifier and hasattr(classifier, 'predict_proba'):
        probabilities = model.predict_proba([claim_text])[0]
        confidence = float(max(probabilities))

    return round(max(confidence, 0.55), 2)


def build_ml_response(prediction, confidence, saved_model):
    """
    Constrói resposta do ML.
    
    ✨ NOVO: Se confiança < 0.60, retorna indeterminado
    """
    origin = 'modelo eleitoral local' if saved_model else 'Machine Learning usando o dataset eleitoral local'

    if confidence < MIN_CONFIDENCE_TO_CLASSIFY:
        return {
            'result': 'indeterminado',
            'confidence': confidence,
            'details': f'Não foi encontrada verificação na API e o {origin} ficou abaixo do limite de confiança ({MIN_CONFIDENCE_TO_CLASSIFY:.0%}). '
                      f'Classe sugerida: {prediction}. Reformule a pergunta ou forneça mais contexto.',
        }

    return {
        'result': normalize_prediction_for_front(prediction),
        'confidence': confidence,
        'details': f'Predição feita pelo {origin}. Classe estimada: {prediction}.',
    }


def normalize_training_label(verdict):
    """Normaliza label para treinamento."""
    if not verdict:
        return 'indeterminado'

    text = re.sub(r'\s+', ' ', str(verdict).strip().lower())

    false_terms = [
        'falso',
        'fake',
        'false',
        'enganoso',
        'misleading',
        'errado',
        'distorcido',
        'fora de contexto',
        'sem contexto',
        'insustentavel',
        'nao e bem assim',
    ]
    true_terms = ['verdadeiro', 'comprovado', 'correto', 'true']
    partial_terms = ['parcialmente', 'impreciso']
    mixed_terms = ['misto', 'inconclusivo', 'inconclusive']

    if any(term in text for term in false_terms):
        return 'falso'
    if text == 'real' or any(term in text for term in true_terms):
        return 'verdadeiro'
    if any(term in text for term in partial_terms):
        return 'parcialmente_verdadeiro'
    if any(term in text for term in mixed_terms):
        return 'misto'

    return 'indeterminado'


def normalize_rating_label(verdict):
    if not verdict:
        return 'indeterminado'

    text = re.sub(r'\s+', ' ', str(verdict).strip().lower())
    text = text.replace('_', ' ')

    if 'fora de contexto' in text or 'sem contexto' in text:
        return 'fora_contexto'
    if 'nao e bem assim' in text or 'não é bem assim' in text:
        return 'nao_e_bem_assim'
    if 'enganoso' in text or 'misleading' in text:
        return 'enganoso'
    if 'distorcido' in text:
        return 'distorcido'
    if 'insustentavel' in text or 'insustentável' in text:
        return 'insustentavel'
    if 'errado' in text:
        return 'errado'
    if 'fake' in text:
        return 'fake'
    if 'falso' in text or 'false' in text:
        return 'falso'
    if 'verdadeiro' in text or 'comprovado' in text or 'correto' in text or text == 'true':
        return 'verdadeiro'
    if 'parcialmente' in text or 'impreciso' in text:
        return 'parcialmente_verdadeiro'
    if 'misto' in text or 'inconclusivo' in text:
        return 'misto'

    return 'indeterminado'


def normalize_prediction_for_front(prediction):
    false_like = {
        'falso',
        'enganoso',
        'distorcido',
        'errado',
        'fake',
        'fora_contexto',
        'sem_contexto',
        'insustentavel',
        'nao_e_bem_assim',
    }

    if prediction == 'verdadeiro':
        return 'verdadeiro'
    if prediction in false_like:
        return 'falso'
    if prediction in {'parcialmente_verdadeiro', 'misto'}:
        return 'falso'
    return 'indeterminado'
