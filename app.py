from pathlib import Path
import pickle
import re
import tempfile

import nltk
import streamlit as st
from nltk.stem import WordNetLemmatizer

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "model.pkl"

st.set_page_config(page_title="IMDB Review Sentiment", page_icon="🎬")

@st.cache_resource
def load_bundle():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Could not find {MODEL_PATH.name}. Keep it in the same folder as app.py."
        )

    with MODEL_PATH.open("rb") as file:
        bundle = pickle.load(file)

    # The WordNet corpus is bundled in model.pkl so deployment does not need
    # to download NLTK data at startup.
    nltk_data_dir = Path(tempfile.gettempdir()) / "imdb_sentiment_nltk_data"
    corpus_dir = nltk_data_dir / "corpora"
    corpus_dir.mkdir(parents=True, exist_ok=True)
    wordnet_zip_path = corpus_dir / "wordnet.zip"
    if not wordnet_zip_path.exists():
        wordnet_zip_path.write_bytes(bundle["wordnet_zip"])
    if str(nltk_data_dir) not in nltk.data.path:
        nltk.data.path.insert(0, str(nltk_data_dir))

    return bundle


def preprocess_text(text, stop_words, lemmatizer):
    text = text.lower()
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    words = text.split()
    words = [word for word in words if word not in stop_words]
    words = [lemmatizer.lemmatize(word) for word in words]
    return " ".join(words)


st.title("IMDB Review Sentiment")
st.write("Enter a movie review to classify it as positive or negative.")
st.caption("The notebook reported 61.95% accuracy on its held-out test split.")

review = st.text_area("Movie review", height=180, placeholder="Type or paste a review...")

if st.button("Predict sentiment", type="primary"):
    if not review.strip():
        st.warning("Enter a review first.")
    else:
        try:
            bundle = load_bundle()
            cleaned_review = preprocess_text(
                review, bundle["stop_words"], WordNetLemmatizer()
            )
            features = bundle["vectorizer"].transform([cleaned_review])
            prediction = bundle["model"].predict(features)[0]
            st.success(f"Predicted sentiment: **{str(prediction).title()}**")
        except Exception as exc:
            st.error(f"Could not make a prediction: {exc}")
