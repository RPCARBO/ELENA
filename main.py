from multiprocessing import freeze_support
import time
import os
import joblib
from src.utils import patch_resource_tracker, download_nltk_resources
from src.data_loader import load_data
from src.preprocess import preprocess_data
from src.visualization import visualize_emotion_distribution, visualize_sentence_lengths
from src.model import train_and_evaluate
from src.chat_interface import chat_interface

if __name__ == "__main__":
    freeze_support()
    patch_resource_tracker()
    download_nltk_resources()

    full_start = time.time()

    model_path = 'models/emotion_classifier.joblib'

    if os.path.exists(model_path):
        print("Loading existing model from disk...")
        model = joblib.load(model_path)
    else:
        print("No saved model found. Starting training...")
        data = load_data()
        data = preprocess_data(data)

        visualize_emotion_distribution(data)
        visualize_sentence_lengths(data)

        model = train_and_evaluate(data)

        print("Saving the trained model...")
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        joblib.dump(model, model_path)

    total_time = time.time() - full_start
    print(f"\nTotal initialization time: {total_time/60:.2f} minutes")

    chat_interface(model)
