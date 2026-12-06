
import streamlit as st
import joblib
import pandas as pd
import re
from urllib.parse import urlparse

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
        -1 if re.search(r"bit\.ly|tinyurl|goo\.gl|t\.co|ow\.ly|is\.gd", domain) else 1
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


option = st.selectbox(
    "Choose Detection Type",
    ["Email Scanner", "SMS Scanner", "URL Scanner"]
)

if option == "Email Scanner":
    user_text = st.text_area("Enter Email Text")

    if st.button("Check Email"):
        if user_text.strip():
            st.info("Email scanner is being checked.")
            cleaned = user_text.lower()
            cleaned = re.sub(r"http\S+|www\S+", "", cleaned)
            cleaned = re.sub(r"[^a-z\s]", " ", cleaned)
            vector = models["email_vectorizer"].transform([cleaned])
            prediction = models["email_model"].predict(vector)[0]
            st.write("Prediction:", prediction)
        else:
            st.warning("Please enter email text.")

elif option == "SMS Scanner":
    user_text = st.text_area("Enter SMS Message")

    if st.button("Check SMS"):
        if user_text.strip():
            cleaned = user_text.lower()
            cleaned = re.sub(r"http\S+|www\S+", "", cleaned)
            cleaned = re.sub(r"[^a-z\s]", " ", cleaned)
            vector = models["sms_vectorizer"].transform([cleaned])
            prediction = models["sms_model"].predict(vector)[0]
            st.write("Prediction:", prediction)
        else:
            st.warning("Please enter SMS text.")

elif option == "URL Scanner":
    user_url = st.text_input("Enter Website URL")

    if st.button("Check Website"):
        if user_url.strip():
            try:
                features = extract_basic_features(user_url)
                test_df = pd.DataFrame(
                    [features],
                    columns=URL_FEATURES
                )

                prediction = models["url_model"].predict(test_df)[0]

                if prediction == 1:
                    st.error("⚠️ This website appears to be PHISHING!")
                else:
                    st.success("This website appears LEGITIMATE.")

                st.caption(
                    "This is a preliminary prediction based on basic URL features. "
                    "It is not a guarantee that the website is safe."
                )

            except Exception as e:
                st.error(f"Could not analyze URL: {e}")
        else:
            st.warning("Please enter a website URL.")
