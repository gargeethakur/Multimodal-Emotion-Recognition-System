import sys
sys.path.append("D:/emotion-detection-app/backend")

from flask import Blueprint, request, jsonify
from services.text_sentiment_service import TextSentimentService

text_bp = Blueprint('text', __name__)
text_service = TextSentimentService()

@text_bp.route('/predict', methods=['POST'])
def predict_text():
    try:
        data = request.get_json()
        if 'text' not in data:
            return jsonify({'error': 'No text provided'}), 400

        result = text_service.predict(data['text'])
        return jsonify(result)

    except Exception as e:
        return jsonify({'error': str(e)}), 500