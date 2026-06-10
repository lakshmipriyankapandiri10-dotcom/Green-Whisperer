from flask import Flask, request, jsonify, session, Response
from flask_cors import CORS
import numpy as np
from PIL import Image
import io
import os
import json

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import tensorflow as tf

app = Flask(__name__)
app.secret_key = 'green-whisperer-secret-2024'

# ── FIX 1: Enable CORS for all routes ──
CORS(app, supports_credentials=True, origins=["http://localhost:5000", "http://127.0.0.1:5000", "*"])

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models', 'plant_disease_model.h5')
LABELS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models', 'class_labels.json')

print("Loading model...")
model = None
CLASS_LABELS = []

if os.path.exists(MODEL_PATH):
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    print(f"  ✅ Model loaded!")
else:
    print(f"  ❌ Model NOT found at {MODEL_PATH}")

if os.path.exists(LABELS_PATH):
    with open(LABELS_PATH, 'r') as f:
        CLASS_LABELS = json.load(f)['class_labels']
    print(f"  ✅ Classes: {CLASS_LABELS}")
else:
    print(f"  ❌ class_labels.json NOT found at {LABELS_PATH}")

DISEASE_META = {
    'Tomato___Bacterial_spot': {
        'severity': 'Moderate',
        'symptoms': ['Dark water-soaked spots on leaves', 'Yellow halos around spots', 'Premature leaf drop', 'Spots on fruit surface'],
        'treatment': ['Apply copper-based bactericide', 'Remove infected plant parts', 'Avoid overhead watering', 'Use disease-free seeds'],
        'prevention': ['Use certified disease-free seeds', 'Practice crop rotation', 'Avoid working in wet fields', 'Apply preventive copper sprays']
    },
    'Tomato___Early_blight': {
        'severity': 'Moderate',
        'symptoms': ['Dark brown concentric ring spots', 'Yellow tissue surrounding spots', 'Lower leaves affected first', 'Stem lesions near soil'],
        'treatment': ['Apply chlorothalonil or mancozeb fungicide', 'Remove infected lower leaves', 'Improve air circulation', 'Water at soil level only'],
        'prevention': ['Use resistant varieties', 'Maintain proper plant spacing', 'Rotate crops annually', 'Mulch around plants']
    },
    'Tomato___healthy': {
        'severity': 'None',
        'symptoms': ['No visible symptoms', 'Uniform green color', 'Firm leaf texture', 'Normal growth pattern'],
        'treatment': ['No treatment required', 'Continue regular care', 'Monitor for early signs'],
        'prevention': ['Regular watering schedule', 'Balanced fertilization', 'Periodic inspection', 'Good air circulation']
    },
    'Tomato___Late_blight': {
        'severity': 'Critical',
        'symptoms': ['Water-soaked lesions turning brown', 'White mold on leaf undersides', 'Rapid plant collapse', 'Brown rotting fruit'],
        'treatment': ['Apply mancozeb or cymoxanil immediately', 'Remove and destroy infected plants', 'Avoid overhead irrigation', 'Apply systemic fungicide'],
        'prevention': ['Plant resistant varieties', 'Ensure good drainage', 'Monitor weather conditions', 'Apply preventive fungicide in humid weather']
    },
    'Tomato___Leaf_Mold': {
        'severity': 'Moderate',
        'symptoms': ['Yellow patches on upper leaf surface', 'Olive-gray mold on leaf underside', 'Older leaves affected first', 'Leaves curl and drop'],
        'treatment': ['Improve greenhouse ventilation', 'Apply copper fungicide', 'Reduce humidity below 85%', 'Remove infected foliage'],
        'prevention': ['Maintain low humidity', 'Ensure proper spacing', 'Use resistant varieties', 'Avoid wetting foliage']
    },
    'Tomato___Septoria_leaf_spot': {
        'severity': 'High',
        'symptoms': ['Small circular spots with dark borders', 'Tan or gray spot centers', 'Tiny black dots in center of spots', 'Severe defoliation'],
        'treatment': ['Apply chlorothalonil fungicide', 'Remove infected leaves immediately', 'Avoid wetting foliage', 'Improve air circulation'],
        'prevention': ['Rotate crops every 3 years', 'Use mulch to prevent soil splash', 'Stake plants for airflow', 'Sanitize garden tools']
    },
    'Tomato___Spider_mites Two-spotted_spider_mite': {
        'severity': 'High',
        'symptoms': ['Tiny yellow or white spots on leaves', 'Fine webbing on undersides', 'Leaves turn bronze or yellow', 'Severe leaf drop'],
        'treatment': ['Apply miticide or neem oil', 'Spray with strong water jet', 'Introduce predatory mites', 'Remove heavily infested leaves'],
        'prevention': ['Maintain adequate humidity', 'Avoid dusty conditions', 'Monitor plants regularly', 'Avoid excess nitrogen']
    },
    'Tomato___Target_Spot': {
        'severity': 'Moderate',
        'symptoms': ['Brown spots with concentric rings', 'Yellow halo around spots', 'Spots on leaves stems and fruit', 'Premature defoliation'],
        'treatment': ['Apply azoxystrobin fungicide', 'Remove infected plant material', 'Improve air circulation', 'Avoid overhead watering'],
        'prevention': ['Use resistant varieties', 'Crop rotation', 'Proper plant spacing', 'Avoid leaf wetness']
    },
    'Tomato___Tomato_mosaic_virus': {
        'severity': 'High',
        'symptoms': ['Mosaic pattern of light and dark green', 'Leaf distortion and curling', 'Stunted plant growth', 'Reduced fruit quality'],
        'treatment': ['Remove and destroy infected plants', 'No chemical cure available', 'Control aphid populations', 'Sanitize all tools'],
        'prevention': ['Use virus-free seeds', 'Control insect vectors', 'Wash hands before handling', 'Use resistant varieties']
    },
    'Tomato___Tomato_Yellow_Leaf_Curl_Virus': {
        'severity': 'Critical',
        'symptoms': ['Yellowing and curling of leaves', 'Stunted plant growth', 'Small distorted leaves', 'Severe yield reduction'],
        'treatment': ['Remove infected plants immediately', 'Control whitefly populations', 'Apply insecticide for vector control', 'No direct cure available'],
        'prevention': ['Use resistant varieties', 'Control whitefly with insecticides', 'Use reflective mulches', 'Install insect-proof nets']
    },
    'Rose__Black_spot': {
        'severity': 'High',
        'symptoms': ['Circular black spots on leaves', 'Yellow halos around spots', 'Premature defoliation', 'Weakened plant overall'],
        'treatment': ['Apply fungicide with myclobutanil', 'Remove all fallen leaves', 'Avoid overhead watering', 'Prune affected canes'],
        'prevention': ['Plant resistant rose varieties', 'Water at the base only', 'Apply mulch to prevent splash', 'Spray preventive fungicide weekly']
    }
}

def get_display_name(label):
    name = label.replace('Tomato___', '').replace('Rose__', '').replace('Apple___', '').replace('_', ' ')
    return name

def get_category(label):
    if 'Rose' in label:
        return 'rose'
    elif 'Apple' in label:
        return 'apple'
    return 'tomato'

def preprocess_image(file_bytes):
    img = Image.open(io.BytesIO(file_bytes)).convert('RGB')
    img = img.resize((224, 224))
    arr = np.array(img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)

@app.route('/')
def index():
    html_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'index.html')
    with open(html_path, 'r', encoding='utf-8') as f:
        content = f.read()
    return Response(content, mimetype='text/html')

# ── FIX 2: Handle OPTIONS preflight requests ──
@app.after_request
def after_request(response):
    response.headers.add('Access-Control-Allow-Headers', 'Content-Type,Authorization')
    response.headers.add('Access-Control-Allow-Methods', 'GET,PUT,POST,DELETE,OPTIONS')
    response.headers.add('Access-Control-Allow-Credentials', 'true')
    return response

@app.route('/api/me')
def me():
    if 'user' in session:
        return jsonify({'logged_in': True, 'name': session['user']['name'], 'email': session['user']['email']})
    return jsonify({'logged_in': False})

@app.route('/api/login', methods=['POST', 'OPTIONS'])
def login():
    if request.method == 'OPTIONS':
        return jsonify({'ok': True})
    data = request.get_json()
    email = data.get('email', '').strip()
    password = data.get('password', '').strip()
    if not email or not password:
        return jsonify({'error': 'Email and password required'}), 400
    name = email.split('@')[0].capitalize()
    session['user'] = {'name': name, 'email': email}
    return jsonify({'name': name, 'email': email})

@app.route('/api/register', methods=['POST', 'OPTIONS'])
def register():
    if request.method == 'OPTIONS':
        return jsonify({'ok': True})
    data = request.get_json()
    name = data.get('name', '').strip()
    email = data.get('email', '').strip()
    if not name or not email:
        return jsonify({'error': 'All fields required'}), 400
    session['user'] = {'name': name, 'email': email}
    return jsonify({'name': name, 'email': email})

@app.route('/api/logout', methods=['POST'])
def logout():
    session.clear()
    return jsonify({'ok': True})

@app.route('/api/predict', methods=['POST', 'OPTIONS'])
def predict():
    if request.method == 'OPTIONS':
        return jsonify({'ok': True})

    if model is None:
        return jsonify({'error': 'Model not loaded. Check models/ folder.'}), 500

    if 'image' not in request.files:
        return jsonify({'error': 'No image uploaded'}), 400

    file_bytes = request.files['image'].read()

    try:
        img_array = preprocess_image(file_bytes)
    except Exception as e:
        return jsonify({'error': f'Invalid image: {str(e)}'}), 400

    preds = model.predict(img_array, verbose=0)[0]
    top_indices = np.argsort(preds)[::-1][:3]

    top_label = CLASS_LABELS[top_indices[0]]
    top_conf = round(float(preds[top_indices[0]]) * 100, 1)

    meta = DISEASE_META.get(top_label, {
        'severity': 'Moderate',
        'symptoms': ['Discoloration on leaves', 'Unusual spots or patterns', 'Leaf deformation', 'Abnormal growth'],
        'treatment': ['Remove infected leaves', 'Apply appropriate fungicide', 'Improve air circulation', 'Consult a plant expert'],
        'prevention': ['Regular inspection', 'Proper watering', 'Good air circulation', 'Balanced fertilization']
    })

    is_healthy = 'healthy' in top_label.lower()
    spread = 'Low' if is_healthy or top_conf < 65 else ('High' if top_conf > 85 else 'Medium')

    return jsonify({
        'top_prediction': {
            'display_name': get_display_name(top_label),
            'raw_label': top_label,
            'category': get_category(top_label),
            'confidence': top_conf,
            'severity': 'None' if is_healthy else meta['severity'],
            'spread': spread,
            'symptoms': meta['symptoms'],
            'treatment': meta['treatment'],
            'prevention': meta['prevention']
        },
        'top3': [
            {
                'name': get_display_name(CLASS_LABELS[i]),
                'confidence': round(float(preds[i]) * 100, 1)
            }
            for i in top_indices
        ]
    })

if __name__ == '__main__':
    # ── FIX 3: host='0.0.0.0' so it's reachable from browser ──
    app.run(debug=True, host='0.0.0.0', port=5000)