import streamlit as st
import plotly.graph_objects as go
from PIL import Image

from showroom_app.config import MAX_IMAGE_PIXELS, MAX_IMAGE_UPLOAD_BYTES
from showroom_app.utils.artifacts import load_flower_artifacts
from showroom_app.utils.image import predict_flower_all_models


def render() -> None:
    st.markdown(
        """
        <div class="section-header">
            <h2 style="margin:0;">🌸 Flower Image Classification</h2>
            <p style="margin:4px 0 0 0; color:#94a3b8;">
                64×64 RGB resize → [0, 1] normalization → center-crop HSV + RGB histograms (96 features) → model-specific scaling &amp; PCA.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    flower_art = load_flower_artifacts()
    for err in flower_art["errors"]:
        st.warning(err)

    uploaded_file = st.file_uploader(
        "Upload a flower image",
        type=["jpg", "jpeg", "png", "webp", "bmp"],
    )

    if uploaded_file is not None:
        uploaded_size = getattr(uploaded_file, "size", 0)
        if uploaded_size and uploaded_size > MAX_IMAGE_UPLOAD_BYTES:
            st.error("The uploaded image exceeds the 10 MB limit.")
            pil_img = None
        else:
            try:
                pil_img = Image.open(uploaded_file)
                width, height = pil_img.size
                if width * height > MAX_IMAGE_PIXELS:
                    st.error("The uploaded image resolution is too large.")
                    pil_img = None
                else:
                    pil_img = pil_img.convert("RGB")
            except Exception as exc:
                st.error(f"Could not read uploaded image: {type(exc).__name__}")
                pil_img = None

        if pil_img is not None:
            left_col, right_col = st.columns([1, 1.5])
            with left_col:
                st.image(pil_img, caption=f"Uploaded Image ({pil_img.size[0]}×{pil_img.size[1]} px)", width="stretch")

            with right_col:
                res = predict_flower_all_models(pil_img, flower_art)
                st.markdown(f"**Extracted Feature Vector Shape:** `{res['raw_shape']}` (16-bin HSV + 16-bin RGB on center crop)")

                knn_r = res["knn"]
                if knn_r and knn_r["status"] == "ok":
                    conf_str = (
                        f"Probability Confidence: <b>{knn_r['confidence']*100:.2f}%</b>"
                        if knn_r["confidence"] is not None
                        else "Probability estimates unavailable"
                    )
                    st.markdown(
                        f"""
                        <div class="result-card">
                            <div class="result-model-name">{knn_r['model_name']}</div>
                            <div class="result-value">{knn_r['label']}</div>
                            <div class="result-meta">{conf_str} • PCA components: {knn_r['pca_dims']}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                elif knn_r:
                    st.error(knn_r["message"])

                lr_r = res["lr"]
                if lr_r and lr_r["status"] == "ok":
                    conf_str = (
                        f"Probability Confidence: <b>{lr_r['confidence']*100:.2f}%</b>"
                        if lr_r["confidence"] is not None
                        else "Probability estimates unavailable"
                    )
                    st.markdown(
                        f"""
                        <div class="result-card">
                            <div class="result-model-name">{lr_r['model_name']}</div>
                            <div class="result-value">{lr_r['label']}</div>
                            <div class="result-meta">{conf_str} • PCA components: {lr_r['pca_dims']}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                elif lr_r:
                    st.error(lr_r["message"])

                km_r = res["kmeans"]
                if km_r and km_r["status"] == "ok":
                    mapped_txt = (
                        f" • Mapped Class (majority cluster assignment): <b>{km_r['mapped_label']}</b>"
                        if km_r["mapped_label"] is not None
                        else " • No class label mapping available for this cluster"
                    )
                    st.markdown(
                        f"""
                        <div class="result-card">
                            <div class="result-model-name">{km_r['model_name']}</div>
                            <div class="result-value">Cluster #{km_r['cluster']}</div>
                            <div class="result-meta">Unsupervised cluster assignment (not a supervised classifier){mapped_txt}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                elif km_r:
                    st.error(km_r["message"])

            all_classes = set()
            for m_key in ("knn", "lr"):
                item = res.get(m_key)
                if item and item.get("status") == "ok" and item.get("probs"):
                    all_classes.update(item["probs"].keys())

            if all_classes:
                classes_sorted = sorted(all_classes)
                fig = go.Figure()
                for m_key, m_label, color in [
                    ("knn", "KNN", "#3b82f6"),
                    ("lr", "Logistic Regression", "#8b5cf6"),
                ]:
                    item = res.get(m_key)
                    if item and item.get("status") == "ok" and item.get("probs"):
                        vals = [item["probs"].get(c, 0.0) * 100.0 for c in classes_sorted]
                        fig.add_trace(
                            go.Bar(
                                name=m_label,
                                x=classes_sorted,
                                y=vals,
                                marker_color=color,
                                text=[f"{v:.1f}%" for v in vals],
                                textposition="outside",
                            )
                        )
                fig.update_layout(
                    title="Predicted Class Probabilities (KNN vs. Logistic Regression)",
                    xaxis_title="Flower Class",
                    yaxis_title="Probability (%)",
                    yaxis=dict(range=[0, 112]),
                    barmode="group",
                    template="plotly_white",
                    paper_bgcolor="#ffffff",
                    plot_bgcolor="#ffffff",
                    height=380,
                )
                st.plotly_chart(fig, width="stretch")
