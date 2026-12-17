import pandas as pd
import streamlit as st

from showroom_app.config import ARABIC_MODEL_DIR, IMAGE_MODEL_DIR, NUMERIC_MODEL_DIR, PROJECT_ROOT, SPAM_MODEL_DIR


def render() -> None:
    st.markdown(
        """
        <div class="section-header">
            <h2 style="margin:0;">ℹ️ About MULTI-MODAL ML PLATFORM</h2>
            <p style="margin:4px 0 0 0; color:#94a3b8;">
                Inference architecture and saved model inventory across all four university project tracks.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
        <div class="info-callout">
            <b>Project Root:</b> <code>{PROJECT_ROOT}</code><br>
            <b>Execution Mode:</b> Live inference using pre-trained artifacts only. Original training CSV/image datasets are not required at runtime, and no synthetic or fabricated evaluation metrics are displayed.
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.write("")

    inventory_df = pd.DataFrame(
        [
            {
                "Project": "1. Flower Image Classification",
                "Models": "KNN, Logistic Regression, K-Means",
                "Artifact Path": str(IMAGE_MODEL_DIR),
            },
            {
                "Project": "2. Car Price Prediction",
                "Models": "KNN Regressor (scikit-learn), Linear Regression (Scratch), Linear Regression (scikit-learn)",
                "Artifact Path": str(NUMERIC_MODEL_DIR),
            },
            {
                "Project": "3. English Spam Detection",
                "Models": "Linear SVM, Logistic Regression + TF-IDF Vectorizer",
                "Artifact Path": str(SPAM_MODEL_DIR),
            },
            {
                "Project": "4. Arabic Sentiment Analysis",
                "Models": "Linear SVM + TF-IDF Vectorizer",
                "Artifact Path": str(ARABIC_MODEL_DIR),
            },
        ]
    )
    st.dataframe(inventory_df, width="stretch", hide_index=True)
