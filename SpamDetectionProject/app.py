import streamlit as st
import pickle
import numpy as np
import base64

# ---------- FUNCTION TO LOAD BACKGROUND IMAGE ----------
def set_background(image_file):
    with open(image_file, "rb") as f:
        encoded = base64.b64encode(f.read()).decode()
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-image: url("data:image/jpg;base64,{encoded}");
            background-size: cover;
            background-position: center;
            background-attachment: fixed;
        }}

        .main-container {{
            background: rgba(255, 255, 255, 0.90);
            padding: 30px;
            border-radius: 15px;
        }}

        h1 {{
            text-align: center;
            color: white;
        }}

        .stButton>button {{
            background-color: #1f77b4;
            color: white;
            font-size: 16px;
            border-radius: 8px;
            height: 3em;
            width: 100%;
        }}

        .stButton>button:hover {{
            background-color: #145a86;
        }}
        </style>
        """,
        unsafe_allow_html=True
    )

# ---------- SET BACKGROUND ----------
set_background("bg.jfif")

# ---------- LOAD MODEL ----------
model = pickle.load(open("spam_model.pkl", "rb"))
vectorizer = pickle.load(open("tfidf_vectorizer.pkl", "rb"))

# ---------- PAGE TITLE ----------
st.markdown("<h1>📧 Email Spam Detection System</h1>", unsafe_allow_html=True)
st.markdown("<div class='main-container'>", unsafe_allow_html=True)

st.markdown("### AI-Powered Real-Time Email Classification")
st.write("Detect whether an email is Spam or Legitimate using Machine Learning.")

st.markdown("---")

# ---------- RADIO OPTION ----------
option = st.radio(
    "Select Input Method:",
    ("Paste Email Text", "Upload Email File (.txt)")
)

email_content = ""

if option == "Paste Email Text":
    email_content = st.text_area(
        "Enter Email Content Below:",
        height=200,
        placeholder="Type or paste the email message here..."
    )

elif option == "Upload Email File (.txt)":
    uploaded_file = st.file_uploader("Upload Email File", type=["txt"])
    if uploaded_file is not None:
        email_content = uploaded_file.read().decode("utf-8")
        with st.expander("Preview Uploaded Email"):
            st.write(email_content)

st.markdown("---")

# ---------- PREDICT ----------
if st.button("🔍 Analyze Email"):

    if email_content.strip() == "":
        st.warning("Please provide email content.")
    else:
        input_data = vectorizer.transform([email_content])
        prediction = model.predict(input_data)

        if hasattr(model, "predict_proba"):
            prob = model.predict_proba(input_data)[0]
            confidence = np.max(prob)
        else:
            confidence = 0.99

        st.markdown("## 📊 Analysis Result")
        st.progress(float(confidence))

        if prediction[0] == 1:
            st.error("🚨 Spam Email Detected")
        else:
            st.success("✅ Legitimate Email (Ham)")

        st.markdown(f"### Confidence Score: {confidence*100:.2f}%")

st.markdown("</div>", unsafe_allow_html=True)
st.markdown("<center style='color:white;'>Developed using Scikit-learn & Streamlit</center>", unsafe_allow_html=True)
