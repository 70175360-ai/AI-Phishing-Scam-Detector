
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import re
import os
from urllib.parse import urlparse

# PAGE SETTINGS
st.set_page_config(
    page_title="AI Scam & Phishing Detector",
    page_icon="🛡️",
    layout="centered"
)

# DESIGN
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #fff9c4, #dcfce7, #f0fdf4);
}

h1, h2, h3 {
    color: #14532d !important;
}

p, label, .stMarkdown {
    color: #14532d;
}

.stButton > button {
    background-color: #15803d;
    color: white;
    border-radius: 12px;
    border: none;
    padding: 10px 22px;
    font-weight: bold;
}

.stButton > button:hover {
    background-color: #ca8a04;
    color: white;
}

.stTextArea textarea, .stTextInput input {
    border: 2px solid #86b98c;
    border-radius: 10px;
}

.result-box {
    padding: 18px;
    border-radius: 14px;
    text-align: center;
    font-size: 20px;
    font-weight: bold;
    margin-top: 15px;
}

.safe {
    background-color: #bbf7d0;
    color: #14532d;
}

.danger {
    background-color: #fecaca;
    color: #991b1b;
}
</style>
""", unsafe_allow_html=True)


# LOAD MODELS
@st.cache_resource
def load_models():
    model_path = "all_models_compressed.pkl"

    if not os.path.exists(model_path):
        return None

    return joblib.load(model_path)


try:
    models = load_models()

    if models is None:
        st.error("Model file not found. Please check all_models_compressed.pkl.")
        st.stop()

except Exception as e:
    st.error("Models could not be loaded.")
    st.code(str(e))
    st.stop()


email_model = models["email_model"]
sms_model = models["sms_model"]
url_model = models["url_model"]

email_vectorizer = models["email_vectorizer"]
sms_vectorizer = models["sms_vectorizer"]


# TEXT CLEANING
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    words = text.split()

    try:
        from nltk.corpus import stopwords
        stop_words = set(stopwords.words("english"))
        words = [word for word in words if word not in stop_words]
    except Exception:
        pass

    return " ".join(words)


def show_text_result(prediction):
    value = str(prediction).strip().lower()

    if value in ["spam", "phishing", "1", "true"]:
        st.markdown(
            '<div class="result-box danger">⚠️ WARNING: Spam / Suspicious</div>',
            unsafe_allow_html=True
        )

    elif value in ["ham", "legitimate", "0", "false"]:
        st.markdown(
            '<div class="result-box safe">✅ No Spam Detected</div>',
            unsafe_allow_html=True
        )

    else:
        st.info("Model prediction: " + str(prediction))


# URL FEATURE EXTRACTION
URL_FEATURES = [
    "having_IPhaving_IP_Address",
    "URLURL_Length",
    "Shortining_Service",
    "having_At_Symbol",
    "double_slash_redirecting",
    "Prefix_Suffix",
    "having_Sub_Domain",
    "SSLfinal_State",
    "Domain_registeration_length",
    "Favicon",
    "port",
    "HTTPS_token",
    "Request_URL",
    "URL_of_Anchor",
    "Links_in_tags",
    "SFH",
    "Submitting_to_email",
    "Abnormal_URL",
    "Redirect",
    "on_mouseover",
    "RightClick",
    "popUpWidnow",
    "Iframe",
    "age_of_domain",
    "DNSRecord",
    "web_traffic",
    "Page_Rank",
    "Google_Index",
    "Links_pointing_to_page",
    "Statistical_report"
]


def extract_basic_features(url):

    if not url.startswith(("http://", "https://")):
        url = "http://" + url

    parsed = urlparse(url)
    domain = parsed.netloc.lower()

    features = {}

    features["having_IPhaving_IP_Address"] = (
        -1 if re.match(r"^\d{1,3}(\.\d{1,3}){3}$", domain.split(":")[0]) else 1
    )

    features["URLURL_Length"] = 1 if len(url) < 54 else -1

    features["Shortining_Service"] = (
        -1 if re.search(r"bit\.ly|tinyurl|goo\.gl|t\.co|ow\.ly|is\.gd", domain) else 1
    )

    features["having_At_Symbol"] = -1 if "@" in url else 1
    features["double_slash_redirecting"] = -1 if url.rfind("//") > 7 else 1
    features["Prefix_Suffix"] = -1 if "-" in domain else 1
    features["having_Sub_Domain"] = -1 if len(domain.split(".")) > 2 else 1
    features["SSLfinal_State"] = 1 if parsed.scheme == "https" else -1
    features["Domain_registeration_length"] = 0
    features["Favicon"] = 1
    features["port"] = -1 if parsed.port else 1
    features["HTTPS_token"] = -1 if "https" in domain else 1
    features["Request_URL"] = 0
    features["URL_of_Anchor"] = 0
    features["Links_in_tags"] = 0
    features["SFH"] = 0
    features["Submitting_to_email"] = -1 if "mailto:" in url.lower() else 1
    features["Abnormal_URL"] = -1 if domain not in url else 1
    features["Redirect"] = 0
    features["on_mouseover"] = 1
    features["RightClick"] = 1
    features["popUpWidnow"] = 1
    features["Iframe"] = 1
    features["age_of_domain"] = 0
    features["DNSRecord"] = 0
    features["web_traffic"] = 0
    features["Page_Rank"] = 0
    features["Google_Index"] = 1
    features["Links_pointing_to_page"] = 0
    features["Statistical_report"] = 0

    return features


# HEADER
st.markdown(
    "<h1 style='text-align:center;'>🛡️ AI-Powered Digital Scam & Phishing Detector</h1>",
    unsafe_allow_html=True
)

st.markdown(
    "<p style='text-align:center; font-size:17px;'>Detect suspicious Emails, SMS Messages and URLs</p>",
    unsafe_allow_html=True
)

st.divider()


# SCANNER TABS
email_tab, sms_tab, url_tab = st.tabs(
    ["📧 Email Scanner", "📱 SMS Scanner", "🌐 URL Scanner"]
)


# EMAIL SCANNER
with email_tab:

    st.subheader("📧 Email Phishing Detection")
    st.write("Paste an email message below to check whether it looks suspicious.")

    email_input = st.text_area(
        "Enter Email Text",
        height=180,
        placeholder="Paste your email message here..."
    )

    if st.button("Check Email", key="email_button"):

        if email_input.strip():

            cleaned = clean_text(email_input)
            email_vector = email_vectorizer.transform([cleaned])
            email_prediction = email_model.predict(email_vector)[0]

            show_text_result(email_prediction)

        else:
            st.warning("Please enter an email message first.")


# SMS SCANNER
with sms_tab:

    st.subheader("📱 SMS Spam Detection")
    st.write("Enter an SMS message to check whether it is spam or normal.")

    sms_input = st.text_area(
        "Enter SMS Message",
        height=180,
        placeholder="Type your SMS message here..."
    )

    if st.button("Check SMS", key="sms_button"):

        if sms_input.strip():

            cleaned = clean_text(sms_input)
            sms_vector = sms_vectorizer.transform([cleaned])
            sms_prediction = sms_model.predict(sms_vector)[0]

            show_text_result(sms_prediction)

        else:
            st.warning("Please enter an SMS message first.")


# URL SCANNER
with url_tab:

    st.subheader("🌐 Website / URL Phishing Detection")
    st.write("Enter a website link to check its basic URL features.")

    url_input = st.text_input(
        "Enter Website URL",
        placeholder="https://example.com"
    )

    if st.button("Check URL", key="url_button"):

        if url_input.strip():

            try:
                features = extract_basic_features(url_input.strip())
                test_df = pd.DataFrame([features], columns=URL_FEATURES)

                url_prediction = url_model.predict(test_df)[0]

                if str(url_prediction) == "1":

                    st.markdown(
                        '<div class="result-box danger">⚠️ WARNING: Potential Phishing Website</div>',
                        unsafe_allow_html=True
                    )

                else:

                    st.markdown(
                        '<div class="result-box safe">✅ URL Classified as Legitimate</div>',
                        unsafe_allow_html=True
                    )

                st.caption(
                    "Note: This is a preliminary ML prediction based on available URL features. "
                    "It is not a guarantee that a website is safe."
                )

            except Exception as e:
                st.error("Could not analyze this URL.")
                st.code(str(e))

        else:
            st.warning("Please enter a website URL first.")


# DISCLAIMER
st.divider()

st.warning(
    "⚠️ Disclaimer: This application provides machine-learning-based preliminary "
    "predictions for educational purposes. Do not share passwords, OTPs or "
    "personal information with suspicious websites or messages."
)


# CREDITS
st.markdown("""
<p style="text-align:center; font-size:18px; color:#14532d;">
Created by
</p>

<h3 style="text-align:center; color:#14532d;">
Mehwish Safdar
</h3>

<p style="text-align:center; font-size:18px; color:#14532d;">
And
</p>

<h3 style="text-align:center; color:#14532d;">
Mehras Fatima
</h3>
""", unsafe_allow_html=True)
