import streamlit as st
import pickle
import string
from nltk.corpus import stopwords
import nltk
from nltk.stem.porter import PorterStemmer

ps = PorterStemmer()


def transform_text(text):
    text = text.lower()
    text = nltk.word_tokenize(text)

    y = []
    for i in text:
        if i.isalnum():
            y.append(i)

    text = y[:]
    y.clear()

    for i in text:
        if i not in stopwords.words("english") and i not in string.punctuation:
            y.append(i)

    text = y[:]
    y.clear()

    for i in text:
        y.append(ps.stem(i))

    return " ".join(y)


if __name__ == "__main__":
    tfidf = pickle.load(open("vectorizer.pkl", "rb"))
    model = pickle.load(open("model.pkl", "rb"))

    # Custom animated gradient background + some basic theming
    st.markdown(
        """
        <style>
        .stApp {
            background: linear-gradient(135deg, #0f172a, #1e293b, #22c55e);
            background-size: 400% 400%;
            animation: gradientMove 18s ease infinite;
            color: #e5e7eb;
            font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
        }

        @keyframes gradientMove {
            0% {background-position: 0% 50%;}
            50% {background-position: 100% 50%;}
            100% {background-position: 0% 50%;}
        }

        .main-title {
            text-align: center;
            color: #f9fafb;
            padding-top: 0.5rem;
            padding-bottom: 0.25rem;
        }

        .subtitle {
            text-align: center;
            color: #d1d5db;
            font-size: 0.9rem;
            margin-bottom: 1.5rem;
        }

        textarea {
            border-radius: 0.75rem !important;
        }

        button[kind="primary"] {
            border-radius: 999px !important;
            background: linear-gradient(90deg, #22c55e, #16a34a) !important;
            border: none !important;
            color: #f9fafb !important;
            font-weight: 600 !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        "<h1 class='main-title'>Email / SMS Spam Classifier</h1>",
        unsafe_allow_html=True,
    )
    st.markdown(
        "<p class='subtitle'>Type a message below and let the model predict whether it is Spam or Not Spam.</p>",
        unsafe_allow_html=True,
    )

    input_sms = st.text_area("Enter the message")

    if st.button("Predict"):
        # 1. preprocess
        transformed_sms = transform_text(input_sms)
        # 2. vectorize
        vector_input = tfidf.transform([transformed_sms])
        # 3. predict
        result = model.predict(vector_input)[0]
        # 4. Display
        if result == 1:
            st.header("Spam")
        else:
            st.header("Not Spam")