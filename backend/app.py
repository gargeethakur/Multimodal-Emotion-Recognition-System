from flask import Flask
from flask_cors import CORS
from routes.face_routes import face_bp
from routes.text_routes import text_bp

app = Flask(__name__)
CORS(app)

# Register blueprints
app.register_blueprint(face_bp, url_prefix='/api/face')
app.register_blueprint(text_bp, url_prefix='/api/text')

@app.route('/api/health')
def health():
    return {'status': 'ok', 'message': 'EmotionAI backend is running'}

if __name__ == '__main__':
    app.run(debug=True, port=5000)