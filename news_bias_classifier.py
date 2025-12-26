import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score
from sklearn.pipeline import Pipeline
import re
import pickle
import os

class NewsBiasClassifier:
    def __init__(self):
        self.pipeline = None
        self.bias_mapping = {
            'left': 'Left',
            'leaning-left': 'Left',
            'center': 'Neutral',
            'leaning-right': 'Right',
            'right': 'Right'
        }
        self.reverse_bias_mapping = {
            'Left': 'left',
            'Neutral': 'center',
            'Right': 'right'
        }
    
    def load_and_preprocess_data(self, csv_path):
        """Load and preprocess the news bias dataset"""
        print("Loading dataset...")
        df = pd.read_csv(csv_path)
        
        # Map bias labels to simplified categories
        df['simplified_bias'] = df['bias'].map(self.bias_mapping)
        
        # Remove rows with NaN values in text or bias
        df = df.dropna(subset=['page_text', 'simplified_bias'])
        
        # Clean text data
        df['cleaned_text'] = df['page_text'].apply(self.clean_text)
        
        print(f"Dataset loaded with {len(df)} samples")
        print(f"Bias distribution:\n{df['simplified_bias'].value_counts()}")
        
        return df
    
    def clean_text(self, text):
        """Clean and preprocess text data"""
        if pd.isna(text):
            return ""
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Strip leading/trailing whitespace
        text = text.strip()
        
        return text
    
    def train_model(self, df):
        """Train the bias classification model"""
        print("Training model...")
        
        # Split data
        X = df['cleaned_text']
        y = df['simplified_bias']
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Create pipeline with TF-IDF and Logistic Regression
        self.pipeline = Pipeline([
            ('tfidf', TfidfVectorizer(max_features=10000, stop_words='english', ngram_range=(1, 2))),
            ('classifier', LogisticRegression(random_state=42, max_iter=1000))
        ])
        
        # Train the model
        self.pipeline.fit(X_train, y_train)
        
        # Evaluate on test set
        y_pred = self.pipeline.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        
        print(f"Model accuracy: {accuracy:.4f}")
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred))
        
        return X_test, y_test, y_pred
    
    def get_feature_importance(self, top_n=20):
        """Get the most important features for each class"""
        if self.pipeline is None:
            raise ValueError("Model not trained yet")
        
        # Get feature names
        feature_names = self.pipeline.named_steps['tfidf'].get_feature_names_out()
        
        # Get coefficients from the logistic regression model
        coefficients = self.pipeline.named_steps['classifier'].coef_
        
        # Create feature importance for each class
        feature_importance = {}
        classes = self.pipeline.classes_
        
        for i, class_name in enumerate(classes):
            # Get top features for this class
            coef = coefficients[i]
            top_indices = np.argsort(np.abs(coef))[::-1][:top_n]
            top_features = [(feature_names[idx], coef[idx]) for idx in top_indices]
            feature_importance[class_name] = top_features
        
        return feature_importance
    
    def predict_bias(self, text):
        """Predict bias for a given text"""
        if self.pipeline is None:
            raise ValueError("Model not trained yet")
        
        # Clean the input text
        cleaned_text = self.clean_text(text)
        
        # Make prediction
        prediction = self.pipeline.predict([cleaned_text])[0]
        probabilities = self.pipeline.predict_proba([cleaned_text])[0]
        
        # Get class probabilities
        classes = self.pipeline.classes_
        prob_dict = dict(zip(classes, probabilities))
        
        # Get feature importance for explanation
        feature_importance = self.get_top_features_for_prediction(cleaned_text)
        
        return {
            'predicted_bias': prediction,
            'confidence': prob_dict[prediction],
            'probabilities': prob_dict,
            'important_features': feature_importance
        }
    
    def get_top_features_for_prediction(self, text, top_n=10):
        """Get top features that contributed to the prediction"""
        if self.pipeline is None:
            raise ValueError("Model not trained yet")
        
        # Transform text using the same vectorizer
        tfidf_matrix = self.pipeline.named_steps['tfidf'].transform([text])
        
        # Get feature names
        feature_names = self.pipeline.named_steps['tfidf'].get_feature_names_out()
        
        # Get non-zero features
        feature_indices = tfidf_matrix.nonzero()[1]
        feature_scores = tfidf_matrix.data
        
        # Create list of (feature, score) tuples
        features_with_scores = [(feature_names[i], score) for i, score in zip(feature_indices, feature_scores)]
        
        # Sort by score and get top N
        features_with_scores.sort(key=lambda x: x[1], reverse=True)
        
        return features_with_scores[:top_n]
    
    def save_model(self, filepath):
        """Save the trained model to disk"""
        if self.pipeline is None:
            raise ValueError("Model not trained yet")
        
        with open(filepath, 'wb') as f:
            pickle.dump({
                'pipeline': self.pipeline,
                'bias_mapping': self.bias_mapping,
                'reverse_bias_mapping': self.reverse_bias_mapping
            }, f)
        
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath):
        """Load a trained model from disk"""
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        
        self.pipeline = model_data['pipeline']
        self.bias_mapping = model_data['bias_mapping']
        self.reverse_bias_mapping = model_data['reverse_bias_mapping']
        
        print(f"Model loaded from {filepath}")

def main():
    # Initialize classifier
    classifier = NewsBiasClassifier()
    
    # Check if model already exists
    model_path = 'news_bias_model.pkl'
    
    if os.path.exists(model_path):
        print("Loading existing model...")
        classifier.load_model(model_path)
    else:
        # Load and preprocess data
        csv_path = 'DATA/bias_clean.csv'
        df = classifier.load_and_preprocess_data(csv_path)
        
        # Train model
        X_test, y_test, y_pred = classifier.train_model(df)
        
        # Save model
        classifier.save_model(model_path)
        
        # Show feature importance
        print("\nTop features for each class:")
        feature_importance = classifier.get_feature_importance()
        for class_name, features in feature_importance.items():
            print(f"\n{class_name}:")
            for feature, coef in features[:10]:
                print(f"  {feature}: {coef:.4f}")
    
    # Test with sample texts
    sample_texts = [
        "The government should increase spending on social programs to help those in need.",
        "Free markets and limited government are the keys to economic prosperity.",
        "The weather today is sunny and warm."
    ]
    
    print("\nSample predictions:")
    for text in sample_texts:
        result = classifier.predict_bias(text)
        print(f"\nText: {text}")
        print(f"Predicted bias: {result['predicted_bias']} (Confidence: {result['confidence']:.4f})")
        print("Probabilities:", result['probabilities'])

if __name__ == "__main__":
    main()