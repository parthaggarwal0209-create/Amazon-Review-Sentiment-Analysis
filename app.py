import streamlit as st
import pickle
from pathlib import Path

st.set_page_config(
    page_title="Sentiment Analysis",
    page_icon="💬",
    layout="centered",
)

BASE_DIR = Path(__file__).resolve().parent

@st.cache_resource
def load_artifacts():
    with open(BASE_DIR / "countVectorizer.pkl", "rb") as f:
        vectorizer = pickle.load(f)
    with open(BASE_DIR / "scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    with open(BASE_DIR / "model_xgb.pkl", "rb") as f:
        model = pickle.load(f)
    return vectorizer, scaler, model

st.title("💬 Sentiment Analysis")
st.write("Enter a product review and let the trained XGBoost model classify its sentiment.")

try:
    vectorizer, scaler, model = load_artifacts()
except Exception as exc:
    st.error("Could not load the model files. Check that all three .pkl files are in the same folder as app.py.")
    st.exception(exc)
    st.stop()

review = st.text_area(
    "Enter your review",
    placeholder="Example: I love this product. It works perfectly!",
    height=150,
)

if st.button("Analyze Sentiment", type="primary", use_container_width=True):
    if not review.strip():
        st.warning("Please enter a review before analyzing.")
    else:
        try:
            # Keep preprocessing consistent with the supplied training artifacts.
            text_features = vectorizer.transform([review.strip()]).toarray()
            scaled_features = scaler.transform(text_features)

            prediction = int(model.predict(scaled_features)[0])
            probabilities = model.predict_proba(scaled_features)[0]
            confidence = float(probabilities[prediction]) * 100

            st.subheader("Prediction")
            if prediction == 1:
                st.success("😊 Positive Sentiment")
            else:
                st.error("☹️ Negative Sentiment")

            st.metric("Model confidence", f"{confidence:.1f}%")
            st.caption(
                "Confidence is the model's predicted class probability; "
                "it is not a guarantee that the prediction is correct."
            )

            with st.expander("View class probabilities"):
                class_labels = {0: "Negative", 1: "Positive"}
                for class_id, probability in zip(model.classes_, probabilities):
                    label = class_labels.get(int(class_id), str(class_id))
                    st.write(f"{label}: {probability * 100:.2f}%")
                    st.progress(float(probability))
        except Exception as exc:
            st.error("Prediction failed. Check the dependency versions and that the model artifacts match.")
            st.exception(exc)

st.divider()
st.caption("Demo application • Amazon Alexa review sentiment • XGBoost")
