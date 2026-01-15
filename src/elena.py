import pandas as pd
import time
import string
import random
import nltk
import matplotlib.pyplot as plt
import seaborn as sns
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import warnings
from joblib.externals.loky.backend.resource_tracker import ResourceTracker
from collections import deque
from typing import List

# Suppress the error for resourcetracker
warnings.filterwarnings("ignore", category=UserWarning, module="resource_tracker")
warnings.filterwarnings("ignore", category=ResourceWarning)

def _patched_del(self):
    try:
        if self._fd is not None:
            self.send(0)
    except AttributeError:
        pass
ResourceTracker.__del__ = _patched_del

# Download NLTK resources
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')

# Initialize NLP components globally
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

# Add emotion mapping
emotion_mapping = {
    'sad': 'sadness',
    'happy': 'joy',
    'angry': 'anger',
    'scared': 'fear',
    'loving': 'love',
    'surprised': 'surprise'
}

def normalize_emotion(emotion: str) -> str:
    """Normalize emotion to match our predefined categories"""
    emotion = emotion.lower()
    return emotion_mapping.get(emotion, emotion)

def load_data():
    """Load full dataset with timing"""
    print("Loading dataset...")
    start_time = time.time()
    
    data = pd.read_csv('data/combined_emotion.csv')
    
    load_time = time.time() - start_time
    print(f"Dataset loaded in {load_time:.2f} seconds")
    print(f"Total samples: {len(data):,}")
    return data

def preprocess_text(text):
    """Clean and tokenize text"""
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    tokens = word_tokenize(text)
    tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words]
    return ' '.join(tokens)

def preprocess_data(data):
    """Preprocess data with timing"""
    print("Preprocessing text...")
    start_time = time.time()
    
    data['processed_text'] = data['sentence'].apply(preprocess_text)
    
    prep_time = time.time() - start_time
    print(f"Text preprocessed in {prep_time:.2f} seconds")
    return data

def visualize_emotion_distribution(data):
    """Visualize class distribution"""
    plt.figure(figsize=(12,6))
    ax = sns.countplot(x='emotion', data=data)
    plt.title('Emotion Distribution in Dataset')
    plt.xlabel('Emotion Categories')
    plt.ylabel('Count')
    
    # Add value labels
    for p in ax.patches:
        ax.annotate(f'{p.get_height():,}', 
                    (p.get_x() + p.get_width() / 2., p.get_height()),
                    ha='center', va='center', 
                    xytext=(0, 5), 
                    textcoords='offset points')
    
    plt.tight_layout()
    plt.savefig('emotion_distribution.png')
    plt.close()

def visualize_sentence_lengths(data):
    """Visualize sentence lengths by emotion"""
    data['sentence_length'] = data['sentence'].apply(lambda x: len(x.split()))
    
    plt.figure(figsize=(12,6))
    sns.boxplot(x='emotion', y='sentence_length', data=data)
    plt.title('Sentence Length Distribution by Emotion')
    plt.xlabel('Emotion')
    plt.ylabel('Number of Words')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig('sentence_lengths.png')
    plt.close()

def initialize_model():
    """Create ML pipeline"""
    return Pipeline([
        ('tfidf', TfidfVectorizer()),
        ('clf', LogisticRegression(max_iter=1000, n_jobs=-1))
    ])

def evaluate_model(model, X_test, y_test):
    """Generate evaluation metrics and visualizations"""
    # Predictions
    y_pred = model.predict(X_test)
    
    # Classification Report
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    # Confusion Matrix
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
    
    # Accuracy Score
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Overall Accuracy: {accuracy:.2%}")

def train_and_evaluate(data):
    """Full training and evaluation workflow"""
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        data['processed_text'],
        data['emotion'],
        test_size=0.2,
        random_state=42,
        stratify=data['emotion']
    )
    
    # Initialize and train model
    model = initialize_model()
    print("Training initial model...")
    model.fit(X_train, y_train)
    
    # Evaluate
    print("\nModel Evaluation Results:")
    evaluate_model(model, X_test, y_test)
    
    # Final training on full dataset
    print("\nFinal training on full dataset...")
    model.fit(data['processed_text'], data['emotion'])
    
    return model

# Response templates
response_templates = {
    'joy': [
        "The joy in your words is uplifting! ",
        "It's wonderful to sense this joy. ",
        "Im happy that you are happy! ",
        "Your positive energy shines through. "
    ],
    'sadness': [
        "I hear the sadness in your words.",
        "This sadness sounds important. I'm here to listen .",
        "Thank you for sharing this heavy feeling. Sadness is a complex emotion"
    ],
    'anger': [
        "I sense frustration here",
        "Anger can be a powerful emotion",
        "Let's try to understand this anger together"
    ],
    'fear': [
        "Fear can feel overwhelming",
        "Let's explore this anxiety together",
        "I sense some apprehension"
    ],
    'love': [
        "Love is such a powerful emotion",
        "This feeling of connection sounds meaningful",
        "Must be nice to feel this way"
    ],
    'surprise': [
        "Surprise can be complex",
        "This surprise sounds significant",
        "Let's unpack this together"
    ]
}

transition_phrases = {
    'joy_to_sadness': "I notice a shift from joy to sadness",
    'sadness_to_joy': "It's heartening to see this positive shift",
    'anger_to_calm': "I sense the intensity has decreased. How are you feeling now?",
    'fear_to_confidence': "You seem more confident now.",
}

class ConversationContext:
    def __init__(self, max_history: int = 5):
        self.history = deque(maxlen=max_history)
        self.emotion_history = deque(maxlen=max_history)
        self.name = ""
        self.session_start_time = None
        self.emotion_counts = {
            'joy': 0, 'sadness': 0, 'anger': 0,
            'fear': 0, 'love': 0, 'surprise': 0
        }

    def add_interaction(self, user_input: str, emotion: str, response: str):
        self.history.append((user_input, response))
        self.emotion_history.append(emotion)
        self.emotion_counts[emotion] = self.emotion_counts.get(emotion, 0) + 1

    def get_dominant_emotion(self) -> str:
        return max(self.emotion_counts.items(), key=lambda x: x[1])[0]

    def get_recent_emotions(self, n: int = 3) -> List[str]:
        return list(self.emotion_history)[-n:]

def get_contextual_response(emotion: str, context: ConversationContext) -> str:
    # Normalize the emotion
    emotion = normalize_emotion(emotion)
    
    # Get recent emotions
    recent_emotions = context.get_recent_emotions(2)
    
    # Check for emotion transitions
    if len(recent_emotions) >= 2:
        transition_key = f"{recent_emotions[-2]}_to_{recent_emotions[-1]}"
        if transition_key in transition_phrases:
            return transition_phrases[transition_key]
    
    # Check for repeated emotions - only if we have at least 2 instances of the same emotion
    if len(recent_emotions) >= 2 and recent_emotions[-1] == recent_emotions[-2] and context.emotion_counts[emotion] >= 2:
        return f"I notice you've been expressing {emotion} consistently"
    
    # Default to emotion-specific response
    return random.choice(response_templates.get(emotion, [
        "Thank you for sharing that",
        "I appreciate you opening up about this"
    ]))

def chat_interface(model):
    """Run terminal chat session with context awareness"""
    context = ConversationContext()
    
    print("\nElena: Hello! I'm Elena, your emotional health companion.")
    context.name = input("Elena: Before we begin, how would you like me to address you? ")
    print(f"\nElena: Thank you, {context.name}. Let's create a safe space for our conversation.")
    print("Elena: You can type 'quit' at any time to end our session.\n")

    while True:
        user_input = input(f"{context.name}: ")

        if user_input.lower() == 'quit':
            print("\nElena: Thank you for sharing with me today. Remember, your experiences matter.")
            # Provide session summary
            dominant_emotion = context.get_dominant_emotion()
            print(f"\nElena: Throughout our conversation, I noticed {dominant_emotion} was a significant theme.")
            break

        processed_text = preprocess_text(user_input)
        raw_emotion = model.predict([processed_text])[0].lower()
        emotion = normalize_emotion(raw_emotion)
        
        response = get_contextual_response(emotion, context)
        print(f"\nElena: {response}\n")
        
        context.add_interaction(user_input, emotion, response)

if __name__ == "__main__":
    from multiprocessing import freeze_support
    freeze_support()
    
    full_start = time.time()
    
    # Data processing pipeline
    data = load_data()
    data = preprocess_data(data)
    
    # Visualizations
    visualize_emotion_distribution(data)
    visualize_sentence_lengths(data)
    
    # Model training and evaluation
    model = train_and_evaluate(data)
    
    total_time = time.time() - full_start
    print(f"\nTotal initialization time: {total_time/60:.2f} minutes")
    
    # Start chat interface
    chat_interface(model)
