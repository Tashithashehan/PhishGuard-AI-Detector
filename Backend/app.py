from flask import Flask, request, jsonify
from flask_cors import CORS
import pickle
import re
import nltk
from nltk.stem import PorterStemmer

# Initialize Flask app
app = Flask(__name__)
CORS(app) # Allows your frontend (React/Vue/HTML) to talk to the backend

# --- LOAD SAVED ML COMPONENTS ---
try:
    with open('phishing_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('tfidf_vectorizer.pkl', 'rb') as f:
        tfidf = pickle.load(f)
    # We don't strictly need the encoder for binary output, 
    # but we load it for pipeline completeness
    with open('encoder.pkl', 'rb') as f:
        encoder = pickle.load(f)
    print("Model and Preprocessors loaded successfully!")
except Exception as e:
    print(f"Error loading model files: {e}")

# --- PREPROCESSING LOGIC ---
ps = PorterStemmer()

def clean_text(text):
    # This MUST match the cleaning logic used in your Colab training
    text = re.sub('[^a-zA-Z]', ' ', text).lower()
    words = text.split()
    # Note: Ensure you have nltk stopwords if you used them in training
    # For simplicity here, we use basic cleaning
    return ' '.join(words)

# --- API ROUTES ---

@app.route('/', methods=['GET'])
def home():
    return "Phishing Detection API is Running!"

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get data from request
        data = request.get_json()
        email_content = data.get('email_text', '')

        if not email_content:
            return jsonify({'error': 'No text provided'}), 400

        # 1. Preprocess
        cleaned = clean_text(email_content)

        # 2. Vectorize (Use transform, NOT fit_transform)
        vectorized = tfidf.transform([cleaned]).toarray()

        # 3. Predict
        prediction = model.predict(vectorized)[0]
        
        # 4. Map result (1 = Spam, 0 = Ham)
        result = "PHISHING" if prediction == 0 else "SAFE"
        
        print(f"Result: {result} (Code: {prediction})")
        return jsonify({
            'prediction': result,
            'status': 'success'
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5000)