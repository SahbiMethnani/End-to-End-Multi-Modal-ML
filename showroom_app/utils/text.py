import html
import re
import unicodedata

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from showroom_app.utils.artifacts import _safe_predict_classifier

_SPAM_MONTHS_PAT = (
    r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec|"
    r"january|february|march|april|june|july|august|september|october|november|december)"
)


_SPAM_CONTRACTIONS = [
    (re.compile(r"\bwon't\b"), "will not"),
    (re.compile(r"\bcan't\b"), "cannot"),
    (re.compile(r"\bi'm\b"), "i am"),
    (re.compile(r"\bit's\b"), "it is"),
    (re.compile(r"\bthat's\b"), "that is"),
    (re.compile(r"\bwhat's\b"), "what is"),
    (re.compile(r"\bwhere's\b"), "where is"),
    (re.compile(r"\bhe's\b"), "he is"),
    (re.compile(r"\bshe's\b"), "she is"),
    (re.compile(r"\bthere's\b"), "there is"),
    (re.compile(r"\blet's\b"), "let us"),
    (re.compile(r"n't\b"), " not"),
    (re.compile(r"'re\b"), " are"),
    (re.compile(r"'ve\b"), " have"),
    (re.compile(r"'ll\b"), " will"),
    (re.compile(r"'d\b"), " would"),
    (re.compile(r"'s\b"), ""),
    (re.compile(r"&"), " and "),
]


_SPAM_STOPWORDS = set(ENGLISH_STOP_WORDS) - {"call", "no", "not"}


_ARABIC_STOPWORDS = {
    "في", "من", "الى", "إلى", "على", "عن", "مع", "هذا", "هذه", "ذلك", "تلك", "الذي", "التي",
    "ان", "إن", "أن", "كان", "كانت", "يكون", "تكون", "هو", "هي", "هم", "هن", "انا", "أنت",
    "انت", "نحن", "كما", "لكن", "او", "أو", "ثم", "قد", "لقد", "ماذا", "كل", "اي", "أي",
    "اى", "حتى", "بعد", "قبل", "بين", "عند", "علي", "لها", "له", "لهم", "فيه", "منه",
    "بها", "به", "وهو", "وهي", "تم", "يتم", "تمت", "هناك", "هنا", "جدا", "أيضا", "ايضا",
    "بشكل", "حول", "عبر", "خلال", "مثل", "اكثر", "أكثر", "معه", "عنه",
}


_ARABIC_NEGATIONS = {"لا", "ليس", "لم", "لن", "ما", "غير", "بدون"}


_ARABIC_DIACRITICS = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")


_DIGIT_TRANSLATION = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")


def preprocess_english_spam(text: str) -> str:
    cleaned = re.sub(r"<[^>]+>", " ", html.unescape(str(text)))
    cleaned = cleaned.lower()
    cleaned = re.sub(
        r"(?:https?://|www\.)\S+|\b\S+\.(?:com|co\.uk|net|org|uk)\b", " urltoken ", cleaned
    )
    cleaned = re.sub(
        r"(?:å)?[£$€]\s*\d+(?:[.,]\d+)?|\b\d+(?:[.,]\d+)?\s*(?:p|ppm|ppw|pence|pounds?)\b",
        " moneytoken ",
        cleaned,
    )
    cleaned = re.sub(
        rf"\b\d{{1,2}}[/-]\d{{1,2}}[/-]\d{{2,4}}\b|\b\d{{1,2}}(?:st|nd|rd|th)?\s+{_SPAM_MONTHS_PAT}(?:\s+\d{{2,4}})?\b",
        " datetoken ",
        cleaned,
    )
    cleaned = re.sub(r"\d{5,}", " phonetoken ", cleaned)
    cleaned = re.sub(r"\b\d+\b", " numtoken ", cleaned)
    for pat, repl in _SPAM_CONTRACTIONS:
        cleaned = pat.sub(repl, cleaned)
    cleaned = re.sub(r"[^a-z0-9\s]", " ", cleaned)
    tokens = [
        w for w in cleaned.split() if w not in _SPAM_STOPWORDS and len(w) > 1
    ]
    return " ".join(tokens)


def predict_spam_all_models(raw_text: str, spam_artifacts: dict) -> dict:
    cleaned = preprocess_english_spam(raw_text)
    vec = spam_artifacts.get("vectorizer")
    svm = spam_artifacts.get("svm")
    lr = spam_artifacts.get("lr")

    out = {"cleaned_text": cleaned, "svm": None, "lr": None}
    if vec is None:
        out["svm"] = {"status": "error", "message": "TF-IDF vectorizer (`tfidf_vectorizer.joblib`) missing."}
        out["lr"] = {"status": "error", "message": "TF-IDF vectorizer (`tfidf_vectorizer.joblib`) missing."}
        return out

    x_tfidf = vec.transform([cleaned])

    if svm is None:
        out["svm"] = {"status": "error", "message": "Linear SVM (`linear_svm_best.joblib`) missing."}
    else:
        try:
            pred_val = int(svm.predict(x_tfidf)[0])
            label = "SPAM" if pred_val == 1 else "HAM"
            has_proba = hasattr(svm, "predict_proba")
            prob_spam = float(svm.predict_proba(x_tfidf)[0][1]) if has_proba else None
            dec_score = (
                float(np.asarray(svm.decision_function(x_tfidf)).reshape(-1)[0])
                if hasattr(svm, "decision_function")
                else None
            )
            out["svm"] = {
                "status": "ok",
                "model_name": "Linear SVM (LinearSVC)",
                "label": label,
                "has_probability": has_proba,
                "probability": prob_spam,
                "decision_score": dec_score,
            }
        except Exception as exc:
            out["svm"] = {"status": "error", "message": f"Linear SVM inference error: {exc}"}

    if lr is None:
        out["lr"] = {
            "status": "error",
            "message": "Logistic Regression (`logistic_regression_best.joblib`) missing.",
        }
    else:
        try:
            pred_val, p = _safe_predict_classifier(lr, x_tfidf)
            label = "SPAM" if pred_val == 1 else "HAM"
            has_proba = p is not None
            probs_map = {}
            prob_spam = None
            if has_proba:
                classes = getattr(lr, "classes_", np.arange(len(p)))
                for cls_id, val in zip(classes, p):
                    cls_name = "SPAM" if int(cls_id) == 1 else "HAM"
                    probs_map[cls_name] = float(val)
                prob_spam = probs_map.get("SPAM", float(np.max(p)))
            out["lr"] = {
                "status": "ok",
                "model_name": "Logistic Regression",
                "label": label,
                "has_probability": has_proba,
                "probability": prob_spam,
                "probs_map": probs_map,
            }
        except Exception as exc:
            out["lr"] = {"status": "error", "message": f"Logistic Regression inference error: {exc}"}

    return out


def preprocess_arabic_text(text: str) -> str:
    t = unicodedata.normalize("NFKC", str(text))
    t = html.unescape(t).translate(_DIGIT_TRANSLATION)
    t = re.sub(r"<[^>]+>", " ", t)
    t = _ARABIC_DIACRITICS.sub("", t).replace("ـ", "")
    t = re.sub(r"[إأٱآ]", "ا", t)
    t = t.replace("ى", "ي").replace("ة", "ه").replace("ؤ", "و").replace("ئ", "ي").lower()
    t = re.sub(r"(?:https?://|www\.)\S+", " urltoken ", t, flags=re.I)
    t = re.sub(r"[^a-zA-Z\u0621-\u063A\u0641-\u064A\s]", " ", t)
    tokens = [
        w for w in t.split() if w in _ARABIC_NEGATIONS or (w not in _ARABIC_STOPWORDS and len(w) > 1)
    ]
    return " ".join(tokens)


def predict_arabic_sentiment(raw_text: str, arabic_artifacts: dict) -> dict:
    cleaned = preprocess_arabic_text(raw_text)
    vec = arabic_artifacts.get("vectorizer")
    svm = arabic_artifacts.get("svm")

    if vec is None or svm is None:
        return {
            "status": "error",
            "cleaned_text": cleaned,
            "message": "Arabic TF-IDF vectorizer or Linear SVM model is missing.",
        }

    try:
        x_tfidf = vec.transform([cleaned])
        pred_val = int(svm.predict(x_tfidf)[0])
        sentiment = "Positive" if pred_val == 1 else "Negative"
        has_proba = hasattr(svm, "predict_proba")
        prob_pos = float(svm.predict_proba(x_tfidf)[0][1]) if has_proba else None
        dec_score = (
            float(np.asarray(svm.decision_function(x_tfidf)).reshape(-1)[0])
            if hasattr(svm, "decision_function")
            else None
        )
        return {
            "status": "ok",
            "model_name": "Linear SVM (LinearSVC)",
            "cleaned_text": cleaned,
            "pred_code": pred_val,
            "sentiment": sentiment,
            "has_probability": has_proba,
            "probability": prob_pos,
            "decision_score": dec_score,
        }
    except Exception as exc:
        return {
            "status": "error",
            "cleaned_text": cleaned,
            "message": f"Arabic sentiment inference error: {exc}",
        }
