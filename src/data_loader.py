import pandas as pd
import time

def load_data():
    print("Loading dataset...")
    start_time = time.time()
    
    data = pd.read_csv('data/combined_emotion.csv')
    
    load_time = time.time() - start_time
    print(f"Dataset loaded in {load_time:.2f} seconds")
    print(f"Total samples: {len(data):,}")
    return data
