
import streamlit as st
import joblib
import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from urllib.parse import urlparse

# ---------------- PAGE SETTINGS ----------------

st.set_page_config(
    page_title="AI Scam & Phishing Detector",
    page_icon="🛡️",
    layout="centered"
)

# ---------------- DESIGN / THEME ----------------

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #fff9c4, #dcfce7, #f0fdf4);
}

[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

h1, h2, h3 {
    color: #166534 !important;
}

p, label {
    color: #365c42;
}

div.stButton > button {
    background: linear-gradient(90deg, #15803d, #22c55e);
    color: white;
    border: none;
    border-radius: 12px;
    font-weight: bold;
    min-height: 45px;
}

div.stButton > button:hover {
    background: #eab308;
    color: #14532d;
    border: none;
}

[data-testid="stTextInput"] input,
[data-testid="stTextArea"] textarea {
    border: 2px solid #86b94b;
    border-radius: 12px;
    background: white;
}

[data-testid="stSelectbox"] {
    background: #fef9c3;
    border-radius: 12px;
}

div[data-testid="stAlert"] {
    border-radius: 12px;
}

</style>
""", unsafe_allow_html=True)

# ---------------- LOAD MODELS ----------------

@st.cache_resource
def load_models():
    return joblib.load("all_models_compressed.pkl")

models = load_models()

# ---------------- TEXT CLEANING ----------------

nltk.download("stopwords", quiet=True)

try:
    stop_words = set(stopwords.words("english"))
except LookupError:
    stop_words = set()

def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    words = text.split()
    words = [word for word in words if word not in stop_words]
    return " ".join(words)

# ---------------- URL FEATURES ----------------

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
    domain = parsed.netloc.lower().split(":")[0]

    features = {}

    features["having_IPhaving_IP_Address"] = (
        -1 if re.match(r"^\d{1,3}(\.\d{1,3}){3}$", domain) else 1
    )

    features["URLURL_Length"] = 1 if len(url) < 54 else -1

    features["Shortining_Service"] = (
        -1 if re.search(
            r"bit\.ly|tinyurl|goo\.gl|t\.co|ow\.ly|is\.gd",
            domain
        ) else 1
    )

    features["having_At_Symbol"] = -1 if "@" in url else 1
    features["double_slash_redirecting"] = -1 if url.rfind("//") > 7 else 1
    features["Prefix_Suffix"] = -1 if "-" in domain else 1
    features["having_Sub_Domain"] = -1 if len(domain.split(".")) > 2 else 1
    features["SSLfinal_State"] = 1 if parsed.scheme == "https" else -1

    features["Domain_registeration_length"] = 0
    features["Favicon"] = 1

    try:
        features["port"] = -1 if parsed.port else 1
    except ValueError:
        features["port"] = -1

    features["HTTPS_token"] = -1 if "https" in domain else 1
    features["Request_URL"] = 0
    features["URL_of_Anchor"] = 0
    features["Links_in_tags"] = 0
    features["SFH"] = 0
    features["Submitting_to_email"] = -1 if "mailto:" in url.lower() else 1
    features["Abnormal_URL"] = 1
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

# ---------------- APP HEADER ----------------

st.markdown("""
<div style="
    background: linear-gradient(120deg, #166534, #22c55e);
    padding: 25px;
    border-radius: 20px;
    text-align: center;
    margin-bottom: 20px;
">
    <div style="font-size: 48px;">🛡️</div>
    <h1 style="color: #ffffff !important; margin: 5px;">
        AI Scam Detector
    </h1>
    <p style="color: #fef9c3 !important; font-size: 16px;">
        Smart Protection Against Digital Threats
    </p>
</div>
""", unsafe_allow_html=True)

st.write(
    "Welcome! Scan suspicious emails, SMS messages "
    "and website URLs using Machine Learning."
)

# ---------------- SCANNER SELECTION ----------------

option = st.selectbox(
    "🔍 Choose Your Scanner",
    ["Email Scanner", "SMS Scanner", "URL Scanner"]
)

# ---------------- EMAIL SCANNER ----------------

if option == "Email Scanner":

    st.subheader("📧 Email Security Scanner")
    st.write("Paste an email message below.")

    user_text = st.text_area(
        "Enter Email Text",
        height=180,
        placeholder="Paste your email message here..."
    )

    if st.button("🔍 Check Email", use_container_width=True):

        if user_text.strip():

            cleaned = clean_text(user_text)

            vector = models["email_vectorizer"].transform([cleaned])

            prediction = models["email_model"].predict(vector)[0]

            st.subheader("Scan Result")
            st.write("Prediction:", prediction)

            if str(prediction).lower() in ["spam", "phishing", "1"]:
                st.error("⚠️ Suspicious email prediction!")
            elif str(prediction).lower() in ["ham", "legitimate", "0"]:
                st.success("✅ Normal email prediction!")
            else:
                st.info("Model prediction: " + str(prediction))

        else:
            st.warning("Please enter email text.")

# ---------------- SMS SCANNER ----------------

elif option == "SMS Scanner":

    st.subheader("💬 SMS Security Scanner")
    st.write("Check whether an SMS message is spam or normal.")

    user_text = st.text_area(
        "Enter SMS Message",
        height=150,
        placeholder="Paste your SMS message here..."
    )

    if st.button("🔍 Check SMS", use_container_width=True):

        if user_text.strip():

            cleaned = clean_text(user_text)

            vector = models["sms_vectorizer"].transform([cleaned])

            prediction = models["sms_model"].predict(vector)[0]

            st.subheader("Scan Result")

            if str(prediction).lower() == "spam":
                st.error("⚠️ SPAM MESSAGE DETECTED!")
            elif str(prediction).lower() == "ham":
                st.success("✅ HAM - Normal Message")
            else:
                st.write("Prediction:", prediction)

        else:
            st.warning("Please enter SMS text.")

# ---------------- URL SCANNER ----------------

elif option == "URL Scanner":

    st.subheader("🌐 Website Security Scanner")
    st.write("Enter a website address to analyze its URL.")

    user_url = st.text_input(
        "Enter Website URL",
        placeholder="https://www.example.com"
    )

    if st.button("🔍 Check Website", use_container_width=True):

        if user_url.strip():

            try:

                features = extract_basic_features(user_url)

                test_df = pd.DataFrame(
                    [features],
                    columns=URL_FEATURES
                )

                prediction = models["url_model"].predict(test_df)[0]

                st.subheader("Website Scan Result")

                if prediction == 1:
                    st.error("⚠️ PHISHING PREDICTION!")
                    st.write("The model identifies this URL as suspicious.")
                else:
                    st.success("✅ LEGITIMATE PREDICTION")
                    st.write("The model identifies this URL as legitimate.")

            except Exception as e:

                st.error("Unable to analyze this URL.")
                st.write(str(e))

        else:
            st.warning("Please enter a website URL.")

# ---------------- DISCLAIMER ----------------

st.markdown("""
<div style="
    background-color: #fef3c7;
    padding: 12px;
    border-radius: 12px;
    margin-top: 20px;
">
    <p style="color: #854d0e; margin: 0;">
        ⚠️ This application provides preliminary machine learning
        predictions. Results do not guarantee website or message safety.
    </p>
</div>
""", unsafe_allow_html=True)

# ---------------- FOOTER ----------------

st.markdown("""
<div style="
    background: linear-gradient(120deg, #14532d, #15803d);
    padding: 25px;
    border-radius: 20px;
    text-align: center;
    margin-top: 30px;
">
    <p style="color: #fef08a; font-size: 16px; margin-bottom: 8px;">
        ✨ App Designed By ✨
    </p>

    <h2 style="
        color: #ffffff !important;
        font-size: 23px;
        margin: 5px;
    ">
        Mehwish Safdar & Mehras Fatima
    </h2>

    <p style="color: #dcfce7; font-size: 13px; margin-top: 10px;">
        AI-Powered Scam & Phishing Detector
    </p>
</div>
""", unsafe_allow_html=True)
