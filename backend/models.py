from flask_sqlalchemy import SQLAlchemy
from sqlalchemy.sql import func


db = SQLAlchemy()


class Claim(db.Model):
    __tablename__ = 'claims'

    id = db.Column(db.Integer, primary_key=True)
    claim_text = db.Column(db.Text, nullable=False, unique=True)
    source_name = db.Column(db.String(255), nullable=True)
    source_url = db.Column(db.Text, nullable=True)
    verdict = db.Column(db.String(80), nullable=True)
    review_date = db.Column(db.String(80), nullable=True)
    image_url = db.Column(db.Text, nullable=True)
    tags = db.Column(db.Text, nullable=True)
    created_at = db.Column(db.DateTime(timezone=True), server_default=func.now())

    def as_dict(self):
        return {
            'id': self.id,
            'claim_text': self.claim_text,
            'source_name': self.source_name,
            'source_url': self.source_url,
            'verdict': self.verdict,
            'review_date': self.review_date,
            'image_url': self.image_url,
            'tags': self.tags,
        }


class Feedback(db.Model):
    """✨ NOVO: Modelo para armazenar feedback do usuário."""
    __tablename__ = 'feedbacks'

    id = db.Column(db.Integer, primary_key=True)
    claim_text = db.Column(db.Text, nullable=False)
    system_result = db.Column(db.String(50), nullable=True)  # verdadeiro/falso/indeterminado
    system_confidence = db.Column(db.Float, nullable=True)
    user_feedback = db.Column(db.String(20), nullable=True)  # thumbs_up/thumbs_down/report_error
    user_comment = db.Column(db.Text, nullable=True)
    correct_result = db.Column(db.String(50), nullable=True)  # O que usuário acha que é correto
    created_at = db.Column(db.DateTime(timezone=True), server_default=func.now())
    ip_address = db.Column(db.String(50), nullable=True)

    def as_dict(self):
        return {
            'id': self.id,
            'claim_text': self.claim_text,
            'system_result': self.system_result,
            'system_confidence': self.system_confidence,
            'user_feedback': self.user_feedback,
            'user_comment': self.user_comment,
            'correct_result': self.correct_result,
            'created_at': self.created_at.isoformat() if self.created_at else None,
        }

