import json
import os
import random
from factcheckexplorer.factcheckexplorer import FactCheckLib

os.makedirs("data", exist_ok=True)

TOPICOS = [
    "urna eletrônica TSE", "urna eletrônica UE2022", "urna eletrônica UE2020",
    "Teste Público da Urna", "biometria urna eletrônica", "código fonte urna eletrônica",
    "fraude urna eletrônica", "urna conectada internet", "boletim de urna",
    "auditoria urna eletrônica", "impulsionamento eleitoral"
]

def expand(topicos):
    out = []
    for t in topicos:
        out.append(t)
        out.append(f"{t} falso")
        out.append(f"{t} verdade")
        out.append(f"{t} fraude")
    return list(set(out))

KEYWORDS = expand(TOPICOS)

def normalize_label(text):
    t = (text or "").lower()
    if any(x in t for x in ["falso", "fake", "false", "mentira", "enganoso", "não procede"]):
        return "FAKE"
    if any(x in t for x in ["verdade", "verdadeiro", "real", "correto", "confirmado"]):
        return "REAL"
    return "INCONCLUSIVO"

def get_group(text):
    text_lower = text.lower()
    if any(x in text_lower for x in ["processador", "memória", "ram", "bateria", "teclado", "tela", "hardware"]):
        return "urnas_hardware"
    elif any(x in text_lower for x in ["biometria", "impressão digital"]):
        return "urnas_biometria"
    elif any(x in text_lower for x in ["internet", "wifi", "bluetooth", "conectada", "hack", "remoto"]):
        return "urnas_seguranca"
    elif any(x in text_lower for x in ["fabricante", "positivo", "diebold", "smartmatic"]):
        return "urnas_fabricantes"
    elif any(x in text_lower for x in ["1996", "histórico", "primeira"]):
        return "urnas_historico"
    elif any(x in text_lower for x in ["impulsionamento", "propaganda"]):
        return "campanhas_fake"
    else:
        return "urnas_geral"

def safe_extract(items):
    results = []
    for item in items or []:
        try:
            claim = (item.get("claim") or item.get("Claim") or item.get("text") or "").strip()
            if len(claim) < 25:
                continue
            rating = (item.get("rating") or item.get("label") or item.get("verdict") or "")
            label = normalize_label(rating)
            results.append({
                "text": claim,
                "label": label,
                "group": get_group(claim)
            })
        except:
            continue
    return results

def fetch_all():
    data = []
    for k in KEYWORDS:
        try:
            fc = FactCheckLib(query=k, language="pt", num_results=40)
            raw = fc.fetch_data()
            if raw:
                parsed = fc.clean_json(raw)
                items = fc.extract_info(parsed)
                cleaned = safe_extract(items)
                data.extend(cleaned)
        except:
            continue
    return data

def add_seed():
    return [
        {"text": "A urna eletrônica não possui qualquer mecanismo de conexão com redes de computadores", "label": "REAL", "group": "urnas_seguranca"},
        {"text": "O TSE realiza Teste Público de Segurança das urnas antes de cada eleição", "label": "REAL", "group": "urnas_seguranca"},
        {"text": "Plataformas não precisam manter repositório público com dados sobre impulsionamento político", "label": "FAKE", "group": "campanhas_fake"},
        {"text": "Candidatos podem impulsionar conteúdo atacando adversários desde que paguem pelo impulsionamento", "label": "FAKE", "group": "campanhas_fake"},
        {"text": "As urnas eletrônicas brasileiras ficam conectadas à internet durante a votação", "label": "FAKE", "group": "urnas_seguranca"}
    ]

data = fetch_all()
data.extend(add_seed())

def balance(data, total=400):
    real = [x for x in data if x["label"] == "REAL"]
    fake = [x for x in data if x["label"] == "FAKE"]
    inc = [x for x in data if x["label"] == "INCONCLUSIVO"]

    final = (random.sample(real, min(len(real), int(total*0.45))) +
             random.sample(fake, min(len(fake), int(total*0.45))) +
             random.sample(inc, total - int(total*0.9)))
    random.shuffle(final)
    return final[:total]

final = balance(data, 400)

with open(os.path.join("data", "dataset.json"), "w", encoding="utf-8") as f:
    json.dump(final, f, ensure_ascii=False, indent=2)

print("Finalizado")
print(f"Total: {len(final)}")