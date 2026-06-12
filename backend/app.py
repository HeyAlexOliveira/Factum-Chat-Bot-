import os
import re
import json
from datetime import datetime

from flask import Flask, jsonify, request
from flask_cors import CORS
from dotenv import load_dotenv
from sqlalchemy import func, or_

from fact_check_service import best_api_match, search_fact_check_api
from local_search_service_advanced import find_similar_local_claim
from ml_service import predict_claim_with_ml
from models import Claim, db, Feedback
from trusted_facts import find_trusted_fact
from trusted_facts import TRUSTED_FACTS, normalize_text as normalize_trusted_text


ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
MIN_VERIFIED_TEXT_SIMILARITY = 0.94
MIN_ML_CONFIDENCE_TO_SAVE = 0.60


def normalize_claim_text(text):
    normalized = str(text or '').strip()
    normalized = re.sub(r'\s+', ' ', normalized)
    normalized = normalized.strip(' ?!.')
    return normalized


def _load_json_claims():
    json_paths = [
        os.path.join(ROOT_DIR, 'data', 'election_claims.json'),
        os.path.join(ROOT_DIR, 'data', 'dataset.json'),
    ]
    json_path = next((path for path in json_paths if os.path.exists(path)), None)
    if not json_path:
        return []

    try:
        with open(json_path, encoding='utf-8') as f:
            return json.load(f)
    except Exception:
        return []


def _seed_dataset_if_needed(app):
    json_rows = _load_json_claims()
    if not json_rows:
        return

    existing_texts = {
        claim_text.strip().lower()
        for (claim_text,) in Claim.query.with_entities(Claim.claim_text).all()
        if claim_text
    }

    missing_rows = []
    for row in json_rows:
        claim_text = str(row.get('Claim') or row.get('text') or '').strip()
        if not claim_text or claim_text.lower() in existing_texts:
            continue

        existing_texts.add(claim_text.lower())
        tags = row.get('Tags', [])
        if isinstance(tags, list):
            tags = ', '.join(tags)
        else:
            tags = str(tags or '')

        missing_rows.append(Claim(
            claim_text=claim_text,
            source_name=row.get('Source Name') or row.get('publisher') or '',
            source_url=row.get('Source URL') or row.get('url') or '',
            verdict=row.get('Verdict') or row.get('label') or row.get('textualRating') or row.get('title') or '',
            review_date=row.get('Review Publication Date') or row.get('reviewDate') or '',
            image_url=row.get('Image URL') or '',
            tags=tags,
        ))

    if missing_rows:
        db.session.bulk_save_objects(missing_rows)
        db.session.commit()
        app.logger.info(f"Seed automático: inseridos {len(missing_rows)} claims do JSON no banco local.")




def append_claim_to_dataset(claim_data):
    dataset_path = os.path.join(ROOT_DIR, 'data', 'dataset.json')
    try:
        data = []
        if os.path.exists(dataset_path):
            with open(dataset_path, 'r', encoding='utf-8') as f:
                data = json.load(f)

        claim_text = str(claim_data.get('Claim') or '').strip()
        if claim_text and not any(str(x.get('Claim','')).strip().lower() == claim_text.lower() for x in data):
            data.append(claim_data)
            with open(dataset_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
    except Exception:
        pass


def create_app():
    load_dotenv()

    app = Flask(__name__)
    database_path = os.environ.get('DATABASE_URL') or f"sqlite:///{os.path.join(ROOT_DIR, 'factum.db').replace('\\', '/') }"
    app.config['SQLALCHEMY_DATABASE_URI'] = database_path
    app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

    db.init_app(app)
    CORS(app)

    with app.app_context():
        db.create_all()
        _register_search_route(app)
        _seed_dataset_if_needed(app)

    @app.route('/api/feedback', methods=['POST'])
    def receive_feedback():
        """✨ NOVO: Registra feedback do usuário sobre a verificação."""
        try:
            payload = request.get_json(silent=True)
            if not payload:
                return jsonify({'error': 'Corpo JSON vazio'}), 400

            claim_text = (payload.get('claim_text') or payload.get('claim') or payload.get('question') or '').strip()
            if not claim_text:
                return jsonify({'error': 'claim_text ou claim é obrigatório'}), 400

            user_feedback = payload.get('user_feedback') or payload.get('feedback')
            if user_feedback == 'positive':
                user_feedback = 'thumbs_up'
            elif user_feedback == 'negative':
                user_feedback = 'thumbs_down'
            elif user_feedback == 'report':
                user_feedback = 'report_error'

            feedback = Feedback(
                claim_text=claim_text,
                system_result=payload.get('system_result') or payload.get('result'),
                system_confidence=payload.get('system_confidence') or payload.get('confidence'),
                user_feedback=user_feedback,
                user_comment=payload.get('user_comment'),
                correct_result=payload.get('correct_result'),
                ip_address=request.remote_addr,
            )

            db.session.add(feedback)
            db.session.commit()

            # Log para análise
            app.logger.info(f"Feedback recebido: {feedback.user_feedback} para '{claim_text[:50]}...'")

            return jsonify({
                'success': True,
                'message': 'Feedback registrado com sucesso',
                'feedback_id': feedback.id,
            }), 201

        except Exception as e:
            app.logger.exception('Erro ao registrar feedback')
            db.session.rollback()
            return jsonify({'error': 'Erro ao registrar feedback'}), 500

    @app.route('/api/health')
    def health():
        return jsonify({'status': 'ok'})

    @app.route('/api/verify/claim', methods=['POST'])
    def verify_claim():
        try:
            payload = request.get_json(silent=True)
            if not payload or 'claim' not in payload:
                return jsonify({'error': 'Corpo JSON precisa conter claim.'}), 400

            raw_claim_text = str(payload['claim'])
            claim_text = normalize_claim_text(raw_claim_text)
            if not claim_text:
                return jsonify({'error': 'Claim nao pode ser vazio.'}), 400

            trusted_fact = find_trusted_fact(claim_text)
            if trusted_fact:
                save_trusted_fact(claim_text, trusted_fact)
                return build_response(
                    result=trusted_fact['result'],
                    confidence=trusted_fact['confidence'],
                    message=trusted_fact['message'],
                    source=trusted_fact['source'],
                    publisher=trusted_fact['publisher'],
                    verification_path=['Base de Fatos Confiáveis'],
                    explanation=f"Fato verificado na base de dados confiáveis do Factum. {trusted_fact['message']}"
                )

        

            try:
                api_results = search_fact_check_api(claim_text)
            except Exception:
                app.logger.exception('Erro ao consultar a API de fact-check')
                api_results = []

            if not isinstance(api_results, list):
                api_results = []

            api_match = best_api_match(api_results, claim_text)
            if api_match:
                saved_claim = save_api_claim(api_match)
                match_score = api_match.get('_match_score', MIN_VERIFIED_TEXT_SIMILARITY)
                return build_response(
                    result=normalize_verdict(saved_claim.verdict),
                    confidence=max(0.94, min(0.98, match_score)),
                    message='Verificação encontrada na Google Fact Check API.',
                    source=saved_claim.source_url or saved_claim.source_name or 'Google Fact Check API',
                    publisher=saved_claim.source_name or '',
                    verification_path=['Google Fact Check API'],
                    explanation=f'Esta afirmação foi verificada pela Google Fact Check API através de {saved_claim.source_name}.'
                )

            local_match = find_similar_local_claim(claim_text)
            if local_match:
                matched_claim, score = local_match
                if score >= MIN_VERIFIED_TEXT_SIMILARITY:
                    return build_response(
                        result=normalize_verdict(matched_claim.verdict),
                        confidence=max(0.94, min(0.98, score)),
                        message=f'Verificação similar encontrada no dataset eleitoral local.',
                        source=matched_claim.source_url or matched_claim.source_name or 'Dataset eleitoral local',
                        publisher=matched_claim.source_name or 'Dataset eleitoral local',
                        verification_path=['Busca por Similaridade Local'],
                        explanation=f'Encontramos uma afirmação similar no dataset: "{matched_claim.claim_text}" '
                                     f'com similaridade {score:.0%} e resultado "{normalize_verdict(matched_claim.verdict)}".'
                    )
                if False and score >= 0.40:
                    return build_response(
                        result='indeterminado',
                        confidence=0.52,
                        message='Não foi possível verificar com certeza, mas há uma afirmação similar no dataset eleitoral.',
                        source=matched_claim.source_url or matched_claim.source_name or 'Dataset eleitoral local',
                        publisher=matched_claim.source_name or 'Dataset eleitoral local',
                        verification_path=['Busca por Similaridade Local'],
                        explanation=(
                            f'Não há verificação direta, mas encontrei uma afirmação similar no dataset: "{matched_claim.claim_text}" '
                            f'com similaridade {score:.0%} e resultado "{normalize_verdict(matched_claim.verdict)}".'
                        )
                    )

            ml_result = predict_claim_with_ml(claim_text)
            
            if ml_result['confidence'] >= MIN_ML_CONFIDENCE_TO_SAVE and ml_result.get('result') != 'indeterminado':
                save_ml_prediction(claim_text, ml_result)
                return build_response(
                    result=ml_result['result'],
                    confidence=ml_result['confidence'],
                    message=ml_result['details'],
                    source='Modelo de Machine Learning local',
                    publisher='Factum ML',
                    verification_path=['Modelo de ML (Fallback)'],
                    explanation=f'Não foi encontrada verificação direta. O modelo de Machine Learning '
                                 f'classificou como "{ml_result["result"]}" com confiança {ml_result["confidence"]:.0%}.'
                )
            if False and looks_like_question(raw_claim_text):
                question_result = {
                    'result': 'indeterminado',
                    'confidence': 0.45,
                    'details': 'A API de fact-check não encontrou verificação direta e não há regra local confiável para essa pergunta. Reformule como uma afirmação verificável ou informe mais contexto.',
                }
                return build_response(
                    result=question_result['result'],
                    confidence=question_result['confidence'],
                    message=question_result['details'],
                    source='Sistema Factum',
                    publisher='Factum',
                    verification_path=['Análise Completa'],
                    explanation=f'Consulta original: "{raw_claim_text}". {question_result["details"]}'
                )

            return build_response(
                result=ml_result['result'],
                confidence=ml_result['confidence'],
                message=ml_result['details'],
                source='Modelo de Machine Learning local',
                publisher='Factum ML',
                verification_path=['Modelo de ML Local'],
                explanation=f'Nenhuma fonte confiável foi encontrada para verificar esta afirmação. '
                             f'O modelo de ML sugeriu "{ml_result["result"]}" com confiança {ml_result["confidence"]:.0%}, '
                             f'mas abaixo do limiar mínimo (75%). Reformule a frase ou forneça mais contexto.'
            )
        except Exception as exc:
            app.logger.exception('Erro inesperado ao processar a requisicao de verificacao')
            return jsonify({'error': 'Erro interno do servidor. Tente novamente mais tarde.'}), 500

    return app


def build_confidence_text(confidence, result):
    """Gera texto explicativo sobre o nível de confiança."""
    if confidence >= 0.90:
        return f"Altamente confiável ({confidence:.0%}) - Verificado por múltiplas fontes"
    elif confidence >= 0.75:
        return f"Confiável ({confidence:.0%}) - Baseado em análise sólida"
    elif confidence >= 0.60:
        return f"Moderado ({confidence:.0%}) - Possível variação na interpretação"
    elif result == 'indeterminado':
        return f"Baixa confiança ({confidence:.0%}) - Insuficiente informação disponível"
    else:
        return f"Confiança limitada ({confidence:.0%})"



def _register_search_route(app):
    @app.route('/api/search', methods=['GET', 'POST'])
    def api_search():
        """Busca agregada: pesquisa no banco de dados `Claim` e nas `TRUSTED_FACTS`.

        Parâmetros:
        - q (GET query param) ou JSON {"q": "texto"}
        - limit (opcional)
        """
        try:
            if request.method == 'POST':
                payload = request.get_json(silent=True) or {}
                q = str(payload.get('q', '')).strip()
                limit = int(payload.get('limit', 50) or 50)
            else:
                q = str(request.args.get('q', '')).strip()
                limit = int(request.args.get('limit', 50) or 50)

            if not q:
                return jsonify({'error': 'Parâmetro de busca `q` é obrigatório.'}), 400

            normalized_q = normalize_trusted_text(q)
            db_matches = []
            like_expr = f"%{q}%"
            rows = Claim.query.filter(
                or_(
                    Claim.claim_text.ilike(like_expr),
                    Claim.source_name.ilike(like_expr),
                    Claim.tags.ilike(like_expr),
                )
            ).limit(limit).all()
            db_texts = set()
            for r in rows:
                db_texts.add(r.claim_text.strip().lower())
                db_matches.append({
                    'id': r.id,
                    'claim_text': r.claim_text,
                    'verdict': r.verdict,
                    'source_name': r.source_name,
                    'source_url': r.source_url,
                    'review_date': r.review_date,
                    'tags': r.tags,
                    'created_at': r.created_at.isoformat() if r.created_at else None,
                })

            json_matches = []
            for row in _load_json_claims():
                claim_text = str(row.get('Claim') or row.get('text') or '').strip()
                if not claim_text or claim_text.strip().lower() in db_texts:
                    continue

                source_name = str(row.get('Source Name') or row.get('publisher') or '')
                tags = row.get('Tags', [])
                if isinstance(tags, list):
                    tags = ', '.join(tags)
                else:
                    tags = str(tags or '')

                if (q.lower() in claim_text.lower()
                        or q.lower() in source_name.lower()
                        or q.lower() in tags.lower()):
                    json_matches.append({
                        'claim_text': claim_text,
                        'verdict': row.get('Verdict') or row.get('label') or row.get('textualRating') or row.get('title') or '',
                        'source_name': source_name,
                        'source_url': row.get('Source URL') or row.get('url') or '',
                        'review_date': row.get('Review Publication Date') or row.get('reviewDate') or '',
                        'tags': tags,
                    })
                if len(json_matches) >= limit:
                    break

            trusted_matches = []
            for fact in TRUSTED_FACTS:
                for pattern in fact.get('patterns', []):
                    try:
                        if re.search(pattern, normalized_q):
                            trusted_matches.append({
                                'result': fact.get('result'),
                                'confidence': fact.get('confidence'),
                                'message': fact.get('message'),
                                'source': fact.get('source'),
                                'publisher': fact.get('publisher'),
                                'matching_pattern': pattern,
                            })
                            break
                    except re.error:
                        continue

            return jsonify({
                'query': q,
                'db_results': db_matches,
                'trusted_facts_matches': trusted_matches,
                'counts': {
                    'db': len(db_matches),
                    'trusted': len(trusted_matches),
                }
            })
        except Exception:
            app.logger.exception('Erro na rota /api/search')
            return jsonify({'error': 'Erro interno ao processar a busca.'}), 500


def build_response(result, confidence, message, source, publisher, verification_path=None, explanation=None):
    """
    Constrói resposta estruturada com explicabilidade.
    
    Args:
        result: verdadeiro/falso/indeterminado/parcialmente_verdadeiro
        confidence: confiança (0-1)
        message: mensagem descritiva
        source: URL da fonte
        publisher: nome da organização verificadora
        verification_path: lista de passos na verificação (ex: ['Google API', 'Trusted Facts'])
        explanation: explicação detalhada do por quê
    """
    if verification_path is None:
        verification_path = [source or publisher]

    explanation_text = explanation or message

    return jsonify({
        'result': result,
        'confidence': round(confidence, 2),
        'message': message,
        'source': source,
        'publisher': publisher,
        'explanation': explanation_text,
        'verification_path': verification_path,
        'confidence_explanation': build_confidence_text(confidence, result),
    })


def looks_like_question(text):
    normalized = normalize_text(text)
    question_starts = (
        'quem ',
        'quando ',
        'onde ',
        'qual ',
        'quais ',
        'como ',
        'por que ',
        'porque ',
        'lula e ',
        'lula eh ',
        'bolsonaro esta ',
        'bolsonaro esta ',
        'as urnas sao ',
        'as urnas são ',
    )

    return '?' in text or normalized.startswith(question_starts)


def save_api_claim(api_claim):
    from trusted_facts import is_future_candidacy_question, normalize_text
    
    claim_text = str(api_claim.get('Claim') or '').strip()
    if not claim_text:
        claim_text = 'Registro sem texto'

    if is_future_candidacy_question(normalize_text(claim_text)):
        return None

    normalized_claim_text = claim_text.strip()
    existing = Claim.query.filter(func.lower(Claim.claim_text) == normalized_claim_text.lower()).first()
    if existing:
        return existing

    claim = Claim(
        claim_text=normalized_claim_text,
        source_name=api_claim.get('Source Name') or '',
        source_url=api_claim.get('Source URL') or '',
        verdict=api_claim.get('Verdict') or '',
        review_date=api_claim.get('Review Publication Date') or '',
        image_url=api_claim.get('Image URL') or '',
        tags=', '.join(api_claim.get('Tags', [])) if isinstance(api_claim.get('Tags'), list) else str(api_claim.get('Tags') or ''),
    )
    db.session.add(claim)
    try:
        db.session.commit()
    except Exception:
        db.session.rollback()
        existing = Claim.query.filter(func.lower(Claim.claim_text) == normalized_claim_text.lower()).first()
        if existing:
            return existing
        raise

    append_claim_to_dataset({'Claim': claim.claim_text,'Source Name': claim.source_name,'Verdict': claim.verdict,'Tags':['api_auto_saved']})
    return claim


def save_ml_prediction(claim_text, ml_result):
    from trusted_facts import is_future_candidacy_question, normalize_text
    
    if ml_result.get('result') == 'indeterminado':
        return None

    # Não salvar perguntas sobre candidatura futura
    if is_future_candidacy_question(normalize_text(claim_text)):
        return None

    normalized_claim_text = claim_text.strip()
    existing = Claim.query.filter(func.lower(Claim.claim_text) == normalized_claim_text.lower()).first()
    if existing:
        return existing

    claim = Claim(
        claim_text=normalized_claim_text,
        source_name='Factum ML',
        source_url='',
        verdict=ml_result.get('result', 'indeterminado'),
        review_date='',
        image_url='',
        tags='ml, consulta_usuario',
    )
    db.session.add(claim)
    try:
        db.session.commit()
    except Exception:
        db.session.rollback()
        existing = Claim.query.filter(func.lower(Claim.claim_text) == normalized_claim_text.lower()).first()
        if existing:
            return existing
        raise

    append_claim_to_dataset({'Claim': claim.claim_text,'Source Name': 'Factum ML','Verdict': claim.verdict,'Tags':['ml']})
    return claim


def save_trusted_fact(claim_text, trusted_fact):
    normalized_claim_text = claim_text.strip()
    existing = Claim.query.filter(func.lower(Claim.claim_text) == normalized_claim_text.lower()).first()
    if existing:
        return existing

    claim = Claim(
        claim_text=normalized_claim_text,
        source_name=trusted_fact['publisher'],
        source_url=trusted_fact['source'],
        verdict=trusted_fact['result'],
        review_date='',
        image_url='',
        tags='base_confiavel, regra_local',
    )
    db.session.add(claim)
    try:
        db.session.commit()
    except Exception:
        db.session.rollback()
        existing = Claim.query.filter(func.lower(Claim.claim_text) == normalized_claim_text.lower()).first()
        if existing:
            return existing
        raise

    append_claim_to_dataset({'Claim': claim.claim_text,'Source Name': claim.source_name,'Source URL': claim.source_url,'Verdict': claim.verdict,'Tags':['trusted_fact']})
    return claim


def normalize_text(text):
    return re.sub(r'\s+', ' ', str(text)).strip().lower()


def normalize_verdict(verdict):
    if not verdict:
        return 'indeterminado'

    text = normalize_text(verdict)
    if 'verdadeiro' in text or 'comprovado' in text or 'contextualizando' in text or text in {'true', 'real'}:
        return 'verdadeiro'
    if 'falso' in text or 'false' in text or 'enganoso' in text or 'misleading' in text or 'errado' in text or 'fake' in text:
        return 'falso'
    if 'parcialmente' in text or 'meio' in text:
        return 'parcialmente_verdadeiro'
    if 'misto' in text or 'confuso' in text or 'inconclusivo' in text:
        return 'misto'
    return 'indeterminado'


if __name__ == '__main__':
    app = create_app()
    app.run(host='0.0.0.0', port=5000, debug=True, use_reloader=False)
