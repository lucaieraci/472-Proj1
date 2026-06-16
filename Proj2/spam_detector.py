import os
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns


class SpamDetector:
    def __init__(self):
        self.vectorizer = TfidfVectorizer(stop_words='english', max_features=5000)
        self.model = LogisticRegression(max_iter=1000, class_weight='balanced')
        self.is_trained = False

    def load_data(self, filepath):
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Dataset not found: {filepath}")
        df = pd.read_csv(filepath, encoding='latin-1')
        df = df[['lable', 'message']].copy()
        df.columns = ['label', 'message']
        df.dropna(subset=['label', 'message'], inplace=True)
        return df

    def visualize_distribution(self, df):
        counts = df['label'].value_counts()
        colors = ['#e74c3c' if lbl == 'spam' else '#2ecc71' for lbl in counts.index]
        plt.figure(figsize=(6, 5))
        bars = plt.bar(counts.index.str.upper(), counts.values, color=colors, edgecolor='black', width=0.5)
        for bar, count in zip(bars, counts.values):
            plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 30,
                     str(count), ha='center', va='bottom', fontsize=12, fontweight='bold')
        plt.title('Email Distribution: Spam vs Ham', fontsize=14, fontweight='bold')
        plt.xlabel('Label', fontsize=12)
        plt.ylabel('Number of Messages', fontsize=12)
        plt.tight_layout()
        output_path = os.path.join(os.path.dirname(__file__), 'spam_distribution.png')
        plt.savefig(output_path)
        plt.show()
        print(f"  Spam: {counts.get('spam', 0)}")
        print(f"  Ham:  {counts.get('ham', 0)}")

    def train(self, df):
        X = self.vectorizer.fit_transform(df['message'])
        y = df['label']
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        self.model.fit(X_train, y_train)
        self.is_trained = True
        return X_test, y_test

    def evaluate(self, X_test, y_test):
        y_pred = self.model.predict(X_test)
        acc = accuracy_score(y_test, y_pred) * 100
        cm = confusion_matrix(y_test, y_pred, labels=['spam', 'ham'])
        return acc, cm

    def display_confusion_matrix(self, cm, accuracy):
        print(f"\nAccuracy: {accuracy:.1f}%")
        print("\nConfusion Matrix:")
        print(f"{'':18}{'Predicted':>20}")
        print(f"{'':18}{'Spam':>10}{'Ham':>10}")
        print(f"{'Actual Spam':<18}{cm[0][0]:>10}{cm[0][1]:>10}")
        print(f"{'Actual Ham':<18}{cm[1][0]:>10}{cm[1][1]:>10}")

        plt.figure(figsize=(5, 4))
        sns.heatmap(
            cm,
            annot=True,
            fmt='d',
            cmap='Blues',
            xticklabels=['Spam', 'Ham'],
            yticklabels=['Spam', 'Ham']
        )
        plt.title('Confusion Matrix', fontsize=13, fontweight='bold')
        plt.xlabel('Predicted', fontsize=11)
        plt.ylabel('Actual', fontsize=11)
        plt.tight_layout()
        output_path = os.path.join(os.path.dirname(__file__), 'confusion_matrix.png')
        plt.savefig(output_path)
        plt.show()

    def predict(self, message):
        if not self.is_trained:
            raise RuntimeError("Model has not been trained yet.")
        X = self.vectorizer.transform([message])
        label = self.model.predict(X)[0]
        proba = self.model.predict_proba(X)[0]
        classes = list(self.model.classes_)
        confidence = proba[classes.index(label)] * 100
        return label, confidence


def run_interactive_loop(detector):
    print("\nType 'quit' to exit.")
    while True:
        try:
            message = input("\nEnter message: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break
        if message.lower() == 'quit':
            print("Goodbye!")
            break
        if not message:
            print("Please enter a message.")
            continue
        try:
            label, confidence = detector.predict(message)
            print(f"Prediction: {label.upper()}")
            print(f"Confidence: {confidence:.1f}%")
        except Exception as e:
            print(f"Prediction error: {e}")


def main():
    print("=" * 45)
    print("      Welcome to Spam Detection AI")
    print("=" * 45)

    dataset_path = os.path.join(os.path.dirname(__file__), '..', 'spam.csv')
    dataset_path = os.path.abspath(dataset_path)

    detector = SpamDetector()

    try:
        print("\nLoading dataset...")
        df = detector.load_data(dataset_path)
        print(f"  Loaded {len(df)} messages.")

        print("\nData distribution:")
        detector.visualize_distribution(df)

        print("\nTraining model...")
        X_test, y_test = detector.train(df)
        print("  Training complete.")

        acc, cm = detector.evaluate(X_test, y_test)
        detector.display_confusion_matrix(cm, acc)

        run_interactive_loop(detector)

    except FileNotFoundError as e:
        print(f"Error: {e}")
    except Exception as e:
        print(f"Unexpected error: {e}")


if __name__ == '__main__':
    main()
