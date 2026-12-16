from flask import Flask, render_template, request, jsonify
from pathlib import Path
from io import BytesIO
import numpy as np
import pandas as pd
import cv2
import joblib
from PIL import Image, UnidentifiedImageError
from skimage.feature import graycomatrix, graycoprops

BASE = Path(__file__).resolve().parent
app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 8 * 1024 * 1024
model = joblib.load(BASE / 'fruit_freshness_model.pkl')
feature_names = joblib.load(BASE / 'feature_names.pkl')

NUTRITION = {r['fruit_name'].capitalize(): r for r in pd.read_csv(BASE / 'fruit_nqi_results.csv').to_dict('records')}

# Independent open-vocabulary fruit detector. Loaded once on first request.
from functools import lru_cache
@lru_cache(maxsize=1)
def detector():
    from transformers import pipeline
    return pipeline('zero-shot-image-classification', model='openai/clip-vit-base-patch32', device=-1)

def validate_fruit(raw, fruit):
    image = Image.open(BytesIO(raw)).convert('RGB')
    groups = {
        'Banana': ['a fresh yellow banana', 'a green unripe banana', 'a rotten black shrivelled banana with its peel and stem', 'a brown overripe decaying banana'],
        'Tomato': ['a fresh red tomato', 'a green unripe tomato', 'a rotten moldy tomato', 'a shrivelled decaying tomato'],
        'Other': ['another fruit or vegetable', 'a non-food object', 'multiple different fruits', 'a background with no fruit']
    }
    labels = [label for group in groups.values() for label in group]
    scores = detector()(image, candidate_labels=labels)
    by_label = {item['label']: float(item['score']) for item in scores}
    totals = {name: sum(by_label[label] for label in group) for name, group in groups.items()}
    ranked = sorted(totals, key=totals.get, reverse=True)
    if ranked[0] != fruit or totals[fruit] < 0.45 or totals[fruit] - totals[ranked[1]] < 0.10:
        raise ValueError('Image does not clearly match the selected fruit. Please upload one clear photo of a ' + fruit.lower() + '.')
    return round(totals[fruit] * 100, 1)

def extract_features(image_bytes, fruit):
    try:
        pil = Image.open(BytesIO(image_bytes))
        pil.verify()
        pil = Image.open(BytesIO(image_bytes)).convert('RGB')
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError('Please upload a valid JPG, PNG or WEBP image.') from exc
    if pil.width * pil.height > 20_000_000:
        raise ValueError('Image dimensions are too large.')
    rgb = np.asarray(pil)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (128, 128))
    glcm = graycomatrix(gray, distances=[1], angles=[0], levels=256, symmetric=True, normed=True)
    values = {'mean_hue': float(np.mean(h)), 'mean_saturation': float(np.mean(s)),
              'mean_brightness': float(np.mean(v)), 'contrast': float(graycoprops(glcm, 'contrast')[0, 0]),
              'homogeneity': float(graycoprops(glcm, 'homogeneity')[0, 0]),
              'fruit_Tomato': int(fruit == 'Tomato')}
    return pd.DataFrame([values], columns=feature_names)

@app.get('/')
def index():
    return render_template('index.html')

@app.post('/api/analyze')
def analyze():
    fruit = request.form.get('fruit', '').strip().capitalize()
    if fruit not in NUTRITION:
        return jsonify(error='Please choose Banana or Tomato.'), 400
    upload = request.files.get('image')
    if not upload or not upload.filename:
        return jsonify(error='Please select or capture a fruit photo.'), 400
    try:
        raw = upload.read()
        features = extract_features(raw, fruit)
        match = validate_fruit(raw, fruit)
        prediction = int(model.predict(features)[0])
        status = 'Rotten' if prediction == 1 else 'Fresh'
        confidence = None
        if hasattr(model, 'predict_proba'):
            probabilities = model.predict_proba(features)[0]
            classes = list(model.classes_)
            confidence = round(float(probabilities[classes.index(prediction)]) * 100, 1)
        return jsonify(fruit=fruit, status=status, confidence=confidence, nutrition=NUTRITION[fruit], match=match)
    except ValueError as exc:
        return jsonify(error=str(exc)), 400
    except Exception:
        app.logger.exception('Prediction failed')
        return jsonify(error='Could not analyze this image. Please try another photo.'), 500

@app.errorhandler(413)
def too_large(_):
    return jsonify(error='Photo is too large. Please use an image under 8 MB.'), 413

if __name__ == '__main__':
    app.run(host="0.0.0.0", port=5000, debug=False)
