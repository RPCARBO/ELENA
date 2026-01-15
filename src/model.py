from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from joblib import dump, load
import matplotlib.pyplot as plt
import seaborn as sns

def initialize_model():
    return Pipeline([
        ('tfidf', TfidfVectorizer()),
        ('clf', LogisticRegression(max_iter=1000, n_jobs=-1))
    ])

def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    plt.figure(figsize=(12,10))
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=model.classes_,
                yticklabels=model.classes_)
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.tight_layout()
    plt.savefig('confusion_matrix.png')
    plt.close()

    accuracy = accuracy_score(y_test, y_pred)
    print(f"Overall Accuracy: {accuracy:.2%}")

def train_and_evaluate(data):
    X_train, X_test, y_train, y_test = train_test_split(
        data['processed_text'],
        data['emotion'],
        test_size=0.2,
        random_state=42,
        stratify=data['emotion']
    )

    model = initialize_model()
    print("Training initial model...")
    model.fit(X_train, y_train)

    print("\nModel Evaluation Results:")
    evaluate_model(model, X_test, y_test)

    print("\nFinal training on full dataset...")
    model.fit(data['processed_text'], data['emotion'])

    dump(model, 'models/emotion_classifier.joblib')

    return model
