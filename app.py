import streamlit as st
import pandas as pd
import joblib
import base64
import streamlit.components.v1 as components

# =========================================================
# LOAD BASE64 IMAGE FUNCTION
# =========================================================
def get_base64(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()


# =========================================================
# PAGE CONFIG
# =========================================================
st.set_page_config(page_title="Credit Risk Prediction", layout="wide")

st.markdown("""
<style>
    body { background-color: #f0f2f6; }
    .card {
        background: white;
        padding: 28px;
        border-radius: 16px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.08);
        margin-top: 20px;
    }
    .title {
        font-size: 40px;
        font-weight: 800;
        color: #1a3c57;
        text-align: center;
    }
    .subtitle {
        text-align: center;
        font-size: 18px;
        color: #444;
    }
</style>
""", unsafe_allow_html=True)

# =========================================================
# TITLE
# =========================================================
st.markdown("<div class='title'>💳 Credit Risk Prediction</div>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>Masukkan detail peminjam untuk memprediksi risiko kredit.</div>", unsafe_allow_html=True)


# =========================================================
# CAROUSEL IMAGES
# =========================================================
with st.container():
    st.markdown("<div class='card'>", unsafe_allow_html=True)

    img1 = get_base64("credit01.jpg")
    img2 = get_base64("credit02.jpg")
    img3 = get_base64("credit03.jpeg")

    html_code = f"""
    <style>
        .carousel-container {{
            width: 100%;
            max-width: 900px;
            margin: auto;
            position: relative;
        }}
        .carousel-image {{
            width: 100%;
            border-radius: 14px;
            display: none;
        }}
        .carousel-image.active {{
            display: block;
        }}
        .carousel-button {{
            position: absolute;
            top: 50%;
            transform: translateY(-50%);
            background-color: rgba(0,0,0,0.45);
            color: white;
            padding: 10px 16px;
            cursor: pointer;
            border-radius: 8px;
            font-size: 24px;
            user-select: none;
        }}
        .carousel-button.left {{ left: 12px; }}
        .carousel-button.right {{ right: 12px; }}
    </style>

    <div class="carousel-container">
        <img class="carousel-image active" src="data:image/jpeg;base64,{img1}">
        <img class="carousel-image" src="data:image/jpeg;base64,{img2}">
        <img class="carousel-image" src="data:image/jpeg;base64,{img3}">

        <div class="carousel-button left" onclick="prevImage()">❮</div>
        <div class="carousel-button right" onclick="nextImage()">❯</div>
    </div>

    <script>
        let index = 0;
        const imgs = document.getElementsByClassName('carousel-image');

        function show(i) {{
            for (let x = 0; x < imgs.length; x++) {{
                imgs[x].classList.remove('active');
            }}
            imgs[i].classList.add('active');
        }}

        function nextImage() {{
            index = (index + 1) % imgs.length;
            show(index);
        }}

        function prevImage() {{
            index = (index - 1 + imgs.length) % imgs.length;
            show(index);
        }}
    </script>
    """

    components.html(html_code, height=450)
    st.markdown("</div>", unsafe_allow_html=True)


# =========================================================
# LOAD MODEL + ENCODERS
# =========================================================
model = joblib.load("extra_trees_credit_model.pkl")
encoders = {
    col: joblib.load(f"{col}_encoder.pkl")
    for col in ["Sex", "Housing", "Saving accounts", "Checking account"]
}

# =========================================================
# INPUT FORM
# =========================================================
with st.container():
    st.markdown("<div class='card'>", unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)

    with col1:
        age = st.number_input("👤 Age", 18, 80, 30)
        job = st.number_input("💼 Job (0-3)", 0, 3, 1)

    with col2:
        sex = st.selectbox("🧬 Sex", ["male", "female"])
        housing = st.selectbox("🏠 Housing", ["own", "rent", "free"])

    with col3:
        saving_accounts = st.selectbox("💰 Saving Accounts", ["little", "moderate", "rich", "quite rich"])
        checking_account = st.selectbox("🏦 Checking Account", ["little", "moderate", "rich"])

    credit_amount = st.number_input("💳 Credit Amount", min_value=0, value=1000)
    duration = st.number_input("⏳ Duration (months)", min_value=1, value=12)

    st.markdown("</div>", unsafe_allow_html=True)


# =========================================================
# PREDICTION
# =========================================================
with st.container():
    st.markdown("<div class='card'>", unsafe_allow_html=True)

    if st.button("🔍 Predict Risk", use_container_width=True):

        input_df = pd.DataFrame([{
            "Age": age,
            "Job": job,
            "Sex": encoders["Sex"].transform([sex])[0],
            "Housing": encoders["Housing"].transform([housing])[0],
            "Saving accounts": encoders["Saving accounts"].transform([saving_accounts])[0],
            "Checking account": encoders["Checking account"].transform([checking_account])[0],
            "Credit amount": credit_amount,
            "Duration": duration
        }])

        prediction = model.predict(input_df)[0]

        if prediction == 1:
            st.success("✅ The predicted credit risk is: **GOOD**")
        else:
            st.error("❌ The predicted credit risk is: **BAD**")

        st.balloons()

    st.markdown("</div>", unsafe_allow_html=True)
