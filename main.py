
import streamlit as st
import tensorflow as tf
import json
import math

from pathlib import Path
from tensorflow.keras.utils import pad_sequences
from tensorflow.keras.preprocessing.text import text_to_word_sequence

BASE_DIR = Path(__file__).resolve().parent

MAX_FEATURES = 10000
MAX_LEN = 500

st.set_page_config(
    page_title="IMDb Sentiment Analysis",
    page_icon="🎬",
    layout="centered"
)


# Load model and vocabulary only once
@st.cache_resource
def load_resources():

    model = tf.keras.models.load_model(
        BASE_DIR / "simple_rnn_imdb.keras",
        compile=False
    )

    with open(
        BASE_DIR / "word_index.json",
        "r",
        encoding="utf-8"
    ) as file:
        word_index = json.load(file)

    return model, word_index


model, word_index = load_resources()


# Preprocess the movie review
def preprocess_text(text):

    words = text_to_word_sequence(text)
    encoded_review = [1]

    for word in words:
        index = word_index.get(word)

        if index is not None and index + 3 < MAX_FEATURES:
            encoded_review.append(index + 3)
        else:
            encoded_review.append(2)

    padded_review = pad_sequences(
        [encoded_review],
        maxlen=MAX_LEN,
        padding="pre",
        truncating="pre"
    )

    return padded_review


# Predict the sentiment
def predict_sentiment(review):

    processed_input = preprocess_text(review)

    prediction = model.predict(
        processed_input,
        verbose=0
    )

    score = float(prediction[0][0])

    if not math.isfinite(score) or not 0 <= score <= 1:
        raise ValueError("Invalid prediction score.")

    sentiment = "Positive" if score > 0.5 else "Negative"

    return sentiment, score


# Streamlit user interface
st.title("🎬 IMDb Movie Review Sentiment Analysis")

st.write(
    "Enter a movie review and classify its sentiment "
    "using a trained Simple RNN model."
)

user_input = st.text_area(
    "Enter your movie review",
    placeholder="The movie was absolutely fantastic...",
    height=180
)

if st.button("Analyze Sentiment", use_container_width=True):

    if not user_input.strip():
        st.warning("Please enter a movie review.")

    elif not text_to_word_sequence(user_input):
        st.warning("Please enter a review containing words.")

    else:
        with st.spinner("Analyzing your review..."):
            sentiment, score = predict_sentiment(user_input)

        st.subheader("Prediction Result")

        if sentiment == "Positive":
            st.success("😊 Positive Sentiment")
        else:
            st.error("😞 Negative Sentiment")

        col1, col2 = st.columns(2)

        col1.metric(
            "Positive Score",
            f"{score:.2%}"
        )

        col2.metric(
            "Negative Score",
            f"{1 - score:.2%}"
        )

        st.progress(score)

        st.caption(
            "The displayed scores are model outputs, "
            "not calibrated certainty estimates."
        )


st.divider()

with st.expander("About this model"):

    st.write("""
    - Architecture: Simple Recurrent Neural Network
    - Dataset: IMDb Movie Reviews
    - Vocabulary Size: 10,000
    - Maximum Sequence Length: 500
    - Embedding Dimension: 128
    - RNN Units: 128
    - Output: Binary Sentiment Classification
    """)

st.caption("Built with TensorFlow, Keras and Streamlit.")
