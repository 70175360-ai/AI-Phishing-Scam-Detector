
import streamlit as st
import joblib

import re
import nltk
from nltk.corpus import stopwords

nltk.download("stopwords", quiet=True)

stop_words = set(stopwords.words("english"))

def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    words = text.split()
    words = [word for word in words if word not in stop_words]
    return " ".join(words)


st.set_page_config(
    page_title="AI Scam Detector",
    page_icon="🛡️",
    layout="centered"
)

@st.cache_resource
def load_models():
    return joblib.load("all_models_compressed.pkl")

models = load_models()

st.title("🛡️ AI-Powered Scam & Phishing Detector")
st.write("Detect suspicious emails, SMS messages and website URLs.")

option = st.selectbox(
    "Choose Detection Type",
    ["Email Scanner", "SMS Scanner", "URL Scanner"]
)

if option == "Email Scanner":
    user_text = st.text_area("Enter Email Text")

    if st.button("Check Email"):
        if user_text.strip():
            cleaned = clean_text(user_text)
            vector = models["email_vectorizer"].transform([cleaned])
            prediction = models["email_model"].predict(vector)[0]

            st.write("Prediction:", prediction)
        else:
            st.warning("Please enter email text.")

elif option == "SMS Scanner":
    user_text = st.text_area("Enter SMS Message")

    if st.button("Check SMS"):
        if user_text.strip():
            cleaned = clean_text(user_text)
            vector = models["sms_vectorizer"].transform([cleaned])
            prediction = models["sms_model"].predict(vector)[0]

            st.write("Prediction:", prediction)
        else:
            st.warning("Please enter SMS text.")

elif option == "URL Scanner":
    st.info("URL scanner feature will be connected after feature extraction is added.")
