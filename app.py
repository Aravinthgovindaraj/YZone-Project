from flask import Flask, render_template, request, jsonify
import os
from news_bias_classifier import NewsBiasClassifier

app = Flask(__name__)

# Initialize the classifier
classifier = NewsBiasClassifier()
model_path = 'news_bias_model.pkl'

# Load the trained model
if os.path.exists(model_path):
    classifier.load_model(model_path)
else:
    raise FileNotFoundError("Model file not found. Please train the model first.")

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/analyze', methods=['POST'])
def analyze_bias():
    try:
        data = request.get_json()
        text = data.get('text', '')
        
        if not text:
            return jsonify({'error': 'No text provided'}), 400
        
        # Predict bias
        result = classifier.predict_bias(text)
        
        return jsonify(result)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)