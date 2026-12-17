import streamlit as st

from showroom_app.utils.artifacts import load_arabic_artifacts
from showroom_app.utils.text import predict_arabic_sentiment


def render() -> None:
    st.markdown(
        """
        <div class="section-header">
            <h2 style="margin:0;">🗣️ Arabic Sentiment Analysis</h2>
            <p style="margin:4px 0 0 0; color:#94a3b8;">
                Arabic normalization, diacritic/tatweel removal, negation preservation (لا، ليس، لم، لن، ما، غير، بدون), and TF-IDF + Linear SVM.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    ar_art = load_arabic_artifacts()
    for err in ar_art["errors"]:
        st.warning(err)

    st.markdown('<div class="rtl-box">', unsafe_allow_html=True)
    arabic_input = st.text_area(
        "أدخل مراجعة أو نصاً باللغة العربية لتحليل المشاعر",
        height=140,
        placeholder="مثال: المنتج ممتاز جداً وجودته عالية، لكن التوصيل تأخر قليلاً.",
    )
    st.markdown("</div>", unsafe_allow_html=True)

    if st.button("Analyze Arabic Sentiment", key="btn_analyze_arabic", type="primary"):
        if not arabic_input.strip():
            st.warning("يرجى إدخال نص عربي غير فارغ قبل التحليل.")
        else:
            ar_res = predict_arabic_sentiment(arabic_input, ar_art)
            if ar_res["status"] == "ok":
                is_pos = ar_res["sentiment"] == "Positive"
                pill_cls = "pill-positive" if is_pos else "pill-negative"
                ar_label_display = "إيجابي (Positive)" if is_pos else "سلبي (Negative)"

                if ar_res["has_probability"] and ar_res["probability"] is not None:
                    score_line = f"Positive Sentiment Probability: <b>{ar_res['probability']*100:.2f}%</b>"
                elif ar_res["decision_score"] is not None:
                    score_line = (
                        f"SVM Decision Score: <b>{ar_res['decision_score']:+.4f}</b> "
                        f"(Positive margin when &gt; 0, Negative when &lt; 0)"
                    )
                else:
                    score_line = "Sentiment label prediction only"

                st.markdown(
                    f"""
                    <div class="result-card rtl-box">
                        <div class="result-model-name">{ar_res['model_name']} • النموذج الوحيد المعتمد</div>
                        <div class="result-value"><span class="{pill_cls}">{ar_label_display}</span></div>
                        <div class="result-meta">{score_line}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.markdown(
                    f'<div class="info-callout rtl-box"><b>النص بعد المعالجة العربية:</b> <code>{ar_res["cleaned_text"] or "(فارغ)"}</code></div>',
                    unsafe_allow_html=True,
                )
            else:
                st.error(ar_res["message"])
