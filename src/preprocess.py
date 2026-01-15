import string
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import time

# Initialize NLP components
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def preprocess_text(text):
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    tokens = word_tokenize(text)
    tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words]
    return ' '.join(tokens)

def preprocess_data(data):
    print("Preprocessing text...")
    start_time = time.time()
    
    data['processed_text'] = data['sentence'].apply(preprocess_text)
    
    prep_time = time.time() - start_time
    print(f"Text preprocessed in {prep_time:.2f} seconds")
    return data
