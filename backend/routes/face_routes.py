import sys
sys.path.append("D:/emotion-detection-app/backend")

from flask import Blueprint, request, jsonify
from services.face_emotion_service import FaceEmotionService

face_bp = Blueprint('face', __name__)
face_service = FaceEmotionService()

@face_bp.route('/predict', methods=['POST'])
def predict_face():
    try:
        data = request.get_json()
        if 'image' not in data:
            return jsonify({'error': 'No image provided'}), 400

        result = face_service.predict(data['image'])
        return jsonify(result)

    except Exception as e:
        return jsonify({'error': str(e)}), 500