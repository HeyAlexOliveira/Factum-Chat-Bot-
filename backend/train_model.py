import json
import os
from collections import Counter
from joblib import dump
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, 'data', 'dataset.json')

def load_dataset():
    if not os.path.exists(DATASET_PATH):
        raise FileNotFoundError(f"Dataset não encontrado: {DATASET_PATH}\n"
                              f"Verifique se o arquivo está em: {DATASET_PATH}")
    
    with open(DATASET_PATH, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    examples = []
    for item in data:
        text = item.get('text') or item.get('Claim')
        label = item.get('label') or item.get('Verdict')
        if text and label:
            examples.append({
                'text': str(text).strip(), 
                'label': str(label).strip().lower()
            })
    
    texts = [ex['text'] for ex in examples]
    labels = [ex['label'] for ex in examples]
    
    print(f"✅ Carregados {len(texts)} exemplos")
    print("Distribuição de labels:", Counter(labels))
    return texts, labels


def train_and_evaluate():
    texts, labels = load_dataset()
    
    if len(texts) < 20:
        print("❌ Dataset muito pequeno!")
        return
    
    x_train, x_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.25, random_state=42, stratify=labels
    )

    model = Pipeline([
        ('tfidf', TfidfVectorizer(
            ngram_range=(1, 2), 
            max_features=15000, 
            min_df=2,
            stop_words=None 
        )),
        ('classifier', LogisticRegression(
            max_iter=1500, 
            C=1.0, 
            class_weight='balanced'
        ))
    ])
    
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)

    metrics = {
        'algorithm': 'TF-IDF + Logistic Regression',
        'dataset_size': len(texts),
        'accuracy': round(accuracy_score(y_test, predictions), 4),
        'f1_weighted': round(f1_score(y_test, predictions, average='weighted', zero_division=0), 4),
        'classes': sorted(set(labels))
    }

    MODEL_DIR = os.path.join(BASE_DIR, 'models')
    os.makedirs(MODEL_DIR, exist_ok=True)
    
    dump(model, os.path.join(MODEL_DIR, 'claim_classifier.joblib'))
    
    with open(os.path.join(MODEL_DIR, 'metrics.json'), 'w', encoding='utf-8') as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    print("\n🎉 Modelo treinado com sucesso!")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    train_and_evaluate()