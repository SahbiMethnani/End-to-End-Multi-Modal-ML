import streamlit as st

from showroom_app.utils.artifacts import load_spam_artifacts
from showroom_app.utils.text import predict_spam_all_models


def render() -> None:
    st.markdown(
        """
        <div class="section-header">
            <h2 style="margin:0;">✉️ English Spam Detection</h2>
            <p style="margin:4px 0 0 0; color:#94a3b8;">
                HTML unescape → lowercase → semantic tokens (urltoken, moneytoken, datetoken, phonetoken, numtoken) → contraction expansion → stopword filter (keeps call, no, not) → TF-IDF.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    spam_art = load_spam_artifacts()
    for err in spam_art["errors"]:
        st.warning(err)

    spam_input = st.text_area(
        "Paste an English SMS or email message to analyze",
        height=140,
        placeholder="Example: URGENT! You have won a £1,000 cash prize. Call 08001234567 today to claim!",
    )

    if st.button("Classify Message", key="btn_classify_spam", type="primary"):
        if not spam_input.strip():
            st.warning("Please enter a non-empty English message.")
        else:
            s_res = predict_spam_all_models(spam_input, spam_art)
            st.markdown(f"**Preprocessed Text:** `{s_res['cleaned_text'] or '(empty after cleaning)'}`")
            st.write("")

            c_svm, c_lr = st.columns(2)

            svm_r = s_res["svm"]
            with c_svm:
                if svm_r and svm_r["status"] == "ok":
                    badge_cls = "pill-negative" if svm_r["label"] == "SPAM" else "pill-positive"
                    if svm_r["has_probability"] and svm_r["probability"] is not None:
                        extra_line = f"SPAM Probability: <b>{svm_r['probability']*100:.2f}%</b>"
                    elif svm_r["decision_score"] is not None:
                        extra_line = (
                            f"Decision Function Score: <b>{svm_r['decision_score']:+.4f}</b> "
                            f"(LinearSVC does not output calibrated class probabilities)"
                        )
                    else:
                        extra_line = "Class prediction only (probability unavailable)"

                    st.markdown(
                        f"""
                        <div class="result-card">
                            <div class="result-model-name">{svm_r['model_name']}</div>
                            <div class="result-value"><span class="{badge_cls}">{svm_r['label']}</span></div>
                            <div class="result-meta">{extra_line}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                elif svm_r:
                    st.error(svm_r["message"])

            lr_r = s_res["lr"]
            with c_lr:
                if lr_r and lr_r["status"] == "ok":
                    badge_cls = "pill-negative" if lr_r["label"] == "SPAM" else "pill-positive"
                    if lr_r["has_probability"] and lr_r["probability"] is not None:
                        extra_line = f"SPAM Probability: <b>{lr_r['probability']*100:.2f}%</b>"
                    else:
                        extra_line = "Probability unavailable"

                    st.markdown(
                        f"""
                        <div class="result-card">
                            <div class="result-model-name">{lr_r['model_name']}</div>
                            <div class="result-value"><span class="{badge_cls}">{lr_r['label']}</span></div>
                            <div class="result-meta">{extra_line}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                elif lr_r:
                    st.error(lr_r["message"])

            if (
                svm_r
                and lr_r
                and svm_r.get("status") == "ok"
                and lr_r.get("status") == "ok"
                and svm_r["label"] != lr_r["label"]
            ):
                st.info(
                    f"Model disagreement detected: **Linear SVM** predicted **{svm_r['label']}**, "
                    f"whereas **Logistic Regression** predicted **{lr_r['label']}**."
                )
