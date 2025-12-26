# News Bias Indicator

An application that determines the ideological leaning of news articles using machine learning, distinguishing between Left, Neutral, and Right bias.

## Features

- **Bias Classification**: Automatically classifies news articles as Left-leaning, Neutral, or Right-leaning
- **Interpretable Indicators**: Shows key terms that influenced the classification decision
- **Confidence Levels**: Provides confidence scores for each bias category
- **Web Interface**: Simple web UI for easy text input and result visualization
- **Uncertainty Acknowledgment**: Includes proper disclaimer about limitations of automated bias detection

## Requirements

- Python 3.7+
- Flask
- scikit-learn
- pandas
- numpy

## Installation

1. Clone or download this repository
2. Install required packages:
   ```
   pip install flask scikit-learn pandas numpy
   ```

## Usage

1. Run the application:
   ```
   python app.py
   ```

2. Open your web browser and navigate to `http://localhost:5000`

3. Paste a news article text into the input field

4. Click "Analyze Bias" to get the classification result

## How It Works

The application uses a machine learning model trained on a dataset of news articles with known bias labels. The model uses TF-IDF vectorization and logistic regression to classify articles based on their textual content.

### Bias Categories

- **Left**: Articles with progressive/liberal viewpoints
- **Neutral**: Articles with balanced, centrist viewpoints
- **Right**: Articles with conservative viewpoints

### Interpretable Indicators

The application shows the key terms that most influenced the classification decision, helping users understand why a particular bias was detected.

## Disclaimer

This tool provides an automated assessment of ideological bias based on machine learning algorithms. Results should be interpreted with caution as algorithmic classifications may contain inaccuracies. This tool does not capture the full complexity of journalistic bias and should not be used as the sole determinant of a news source's credibility. Human judgment and critical thinking are essential when evaluating news sources.

## Files

- `news_bias_classifier.py`: Core machine learning model and classifier
- `app.py`: Flask web application
- `templates/index.html`: Web interface
- `DATA/bias_clean.csv`: Training dataset (not included in this repo due to size)
- `news_bias_model.pkl`: Pre-trained model (generated after first run)

## Model Training

The model is automatically trained on first run if `news_bias_model.pkl` doesn't exist. It uses a dataset of news articles with bias labels to train a logistic regression classifier on TF-IDF features.

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

This project is licensed under the MIT License - see the LICENSE file for details.