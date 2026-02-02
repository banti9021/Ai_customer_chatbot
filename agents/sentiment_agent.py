# sentiment_agent.py
"""
SentimentAgent for iPhone Customer Reviews
Author: Devra AI
"""

import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
import re

from nltk.corpus import stopwords
from nltk.tokenize.toktok import ToktokTokenizer
from nltk.stem import LancasterStemmer

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score, precision_score, recall_score, f1_score
from sklearn.ensemble import ExtraTreesClassifier

from imblearn.over_sampling import SMOTE

class SentimentAgent:
    def __init__(self, data_path):
        """
        Initialize the SentimentAgent
        :param data_path: CSV path to review dataset
        """
        self.data_path = data_path
        self.df = None
        self.vectorizer = TfidfVectorizer()
        self.label_encoder = LabelEncoder()
        self.model = None

        # Initialize tokenizer and stemmer
        self.tokenizer = ToktokTokenizer()
        self.stemmer = LancasterStemmer()
        self.stopwords = stopwords.words('english')

        # Load and preprocess data
        self.load_data()
        self.preprocess_text()
        self.prepare_features()

    def load_data(self):
        """Load CSV and basic cleaning"""
        self.df = pd.read_csv(self.data_path)
        self.df.drop_duplicates(inplace=True)
        self.df.dropna(subset=['reviewDescription'], inplace=True)
        # create sentiment label
        self.df['review'] = self.df['ratingScore'].apply(lambda x: 'Positive' if x > 3 else 'Negative')

    # ----------------------------
    # Text preprocessing
    # ----------------------------
    def lower_text(self, text):
        return text.lower()
    
    def remove_special_characters(self, text):
        pattern = r'[^a-zA-Z0-9\s]'
        return re.sub(pattern, '', text)

    def remove_stopwords(self, text):
        tokens = self.tokenizer.tokenize(text)
        filtered_tokens = [word for word in tokens if word.lower() not in self.stopwords]
        return ' '.join(filtered_tokens)

    def stem_text(self, text):
        return ' '.join([self.stemmer.stem(word) for word in text.split()])

    def process_text(self, text):
        text = self.lower_text(text)
        text = self.remove_special_characters(text)
        text = self.remove_stopwords(text)
        text = self.stem_text(text)
        return text

    def preprocess_text(self):
        """Apply preprocessing to all reviewDescription"""
        self.df['reviewDescription'] = self.df['reviewDescription'].apply(self.process_text)

    # ----------------------------
    # Feature preparation
    # ----------------------------
    def prepare_features(self):
        """Convert text to TF-IDF vectors and encode labels"""
        self.X = self.vectorizer.fit_transform(self.df['reviewDescription'])
        self.y = self.label_encoder.fit_transform(self.df['review'])

    # ----------------------------
    # Train-Test Split with SMOTE
    # ----------------------------
    def split_data(self, test_size=0.2, random_state=42):
        X_train, X_test, y_train, y_test = train_test_split(
            self.X, self.y, test_size=test_size, random_state=random_state
        )
        smote = SMOTE(random_state=random_state)
        self.X_train, self.y_train = smote.fit_resample(X_train, y_train)
        self.X_test, self.y_test = X_test, y_test

    # ----------------------------
    # Train model with hyperparameter tuning
    # ----------------------------
    def train_model(self):
        """Train ExtraTreesClassifier with RandomizedSearchCV"""
        model = ExtraTreesClassifier(random_state=42)
        param_dist = {
            'n_estimators': [50, 100, 150],
            'min_samples_leaf': np.arange(1, 10)
        }
        random_search = RandomizedSearchCV(
            estimator=model,
            param_distributions=param_dist,
            n_iter=50,
            cv=2,
            random_state=42,
            verbose=2
        )
        random_search.fit(self.X_train, self.y_train)
        self.model = random_search.best_estimator_
        # Fit best model on all training data
        self.model.fit(self.X_train, self.y_train)

        print("Best Parameters:", random_search.best_params_)
        print("Best Model:", self.model)

    # ----------------------------
    # Evaluate model
    # ----------------------------
    def evaluate_model(self):
        y_pred = self.model.predict(self.X_test)
        print("Classification Report:\n", classification_report(self.y_test, y_pred))
        cm = confusion_matrix(self.y_test, y_pred)
        print("Confusion Matrix:\n", cm)
        return cm

    # ----------------------------
    # Predict new text
    # ----------------------------
    def predict(self, texts):
        processed_texts = [self.process_text(text) for text in texts]
        X_vect = self.vectorizer.transform(processed_texts)
        preds = self.model.predict(X_vect)
        return self.label_encoder.inverse_transform(preds)
from agents.sentiment_agent import SentimentAgent

# Initialize agent with CSV path
agent = SentimentAgent(r"E:\New folder (12)\ai_customer_intelligence\data\iphone.csv")

# Split data and train model
agent.split_data()
agent.train_model()

# Evaluate model
agent.evaluate_model()

# Predict on new reviews
reviews = ["The iPhone battery is amazing!", "I hate the camera quality"]
print(agent.predict(reviews))
