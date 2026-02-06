import streamlit as st
import pandas as pd
import string
import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder

# --- SETUP ---
st.set_page_config(page_title="Emotion Analyzer")
st.title("🎭 Emotion Sentiment Analyzer")

@st.cache_resource
def load_and_train_model():
    # Using the absolute path from your notebook to prevent "File Not Found" errors
    data_path = r'C:\Users\my\Downloads\train.txt' 
    df = pd.read_csv(data_path, sep=';', header=None, names=['text', 'emotions'])
    
    # Label Encoding
    le = LabelEncoder()
    df['emotions_encoded'] = le.fit_transform(df['emotions'])
    label_map = dict(zip(range(len(le.classes_)), le.classes_))
    
    # Preprocessing
    nltk.download('stopwords')
    stop_words = set(stopwords.words('english'))
    
    def clean_text(txt):
        txt = txt.lower() #
        txt = txt.translate(str.maketrans('', '', string.punctuation)) #
        txt = ''.join([i for i in txt if i.isascii()]) # remove emojis
        words = txt.split()
        cleaned = [w for w in words if w not in stop_words] #
        return " ".join(cleaned)

    df['text_cleaned'] = df['text'].apply(clean_text)
    
    # TF-IDF & Logistic Regression
    tfidf = TfidfVectorizer()
    X = tfidf.fit_transform(df['text_cleaned'])
    y = df['emotions_encoded']
    
    model = LogisticRegression(max_iter=1000)
    model.fit(X, y)
    
    return tfidf, model, label_map, clean_text

# Load everything
tfidf, model, label_map, clean_text = load_and_train_model()

# --- UI ---
user_input = st.text_input("How are you feeling today?", "i feel very happy")

if st.button("Analyze"):
    cleaned = clean_text(user_input)
    vec = tfidf.transform([cleaned])
    prediction = model.predict(vec)[0]
    st.header(f"Result: {label_map[prediction].upper()}")