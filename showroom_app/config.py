from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BASE_DIR

IMAGE_MODEL_DIR = BASE_DIR / "Models_image" / "modelsssssssssss"

NUMERIC_MODEL_DIR = BASE_DIR / "Models_Numeric" / "saved_models"

SPAM_MODEL_DIR = BASE_DIR / "Model_Text" / "models"

ARABIC_MODEL_DIR = BASE_DIR / "Model_Text" / "models_arabic_sentiment"

MODEL_HASHES_PATH = BASE_DIR / "model_artifact_hashes.json"

MAX_IMAGE_UPLOAD_BYTES = 10 * 1024 * 1024

MAX_IMAGE_PIXELS = 40_000_000

CUSTOM_CSS = """
<style>
    :root {
        --navy: #101d2d;
        --navy-soft: #1b2b3e;
        --blue: #1769aa;
        --blue-light: #e8f2fa;
        --ink: #172433;
        --muted: #627285;
        --line: #dce4eb;
        --surface: #ffffff;
        --canvas: #f3f6f8;
    }

    .stApp {
        background: var(--canvas);
        color: var(--ink);
    }

    .main .block-container {
        max-width: 1440px;
        padding: 2rem 3rem 3rem;
    }

    h1, h2, h3, p, label, [data-testid="stMarkdownContainer"] {
        color: var(--ink);
    }

    section[data-testid="stSidebar"] {
        background: var(--navy);
        border-right: 1px solid #26384b;
    }

    section[data-testid="stSidebar"] * {
        color: #e8eef4;
    }

    .sidebar-brand {
        padding: 14px 12px 18px;
        margin: 0 0 18px;
        border-bottom: 1px solid rgba(220, 228, 235, 0.16);
    }

    .sidebar-brand-mark {
        display: inline-flex;
        width: 42px;
        height: 42px;
        align-items: center;
        justify-content: center;
        margin-bottom: 13px;
        border: 1px solid rgba(169, 210, 240, 0.45);
        border-radius: 12px;
        background: linear-gradient(145deg, #226da1, #17466c);
        color: #fff !important;
        font-size: 1.3rem;
    }

    .sidebar-brand-name {
        color: #fff !important;
        font-size: 1.03rem;
        font-weight: 800;
        letter-spacing: 0.08em;
    }

    .sidebar-brand-tagline {
        margin-top: 5px;
        color: #a9bdcf !important;
        font-size: 0.68rem;
        font-weight: 700;
        letter-spacing: 0.11em;
        text-transform: uppercase;
    }

    section[data-testid="stSidebar"] [data-testid="stRadio"] label {
        border-radius: 8px;
        padding: 0.4rem 0.5rem;
        margin: 2px 0;
        transition: background 0.15s ease;
    }

    section[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
        background: rgba(232, 242, 250, 0.09);
    }

    section[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {
        background: rgba(55, 131, 187, 0.25);
        box-shadow: inset 3px 0 #70b7e5;
    }

    .showroom-intro {
        background: #fff;
        border: 1px solid var(--line);
        border-radius: 12px;
        padding: 24px 26px;
        box-shadow: 0 5px 16px rgba(16, 29, 45, 0.045);
    }

    .showroom-intro h2 {
        margin: 0 0 8px;
        color: var(--ink);
        font-size: 1.25rem;
    }

    .showroom-intro p {
        margin: 0;
        color: var(--muted);
        line-height: 1.6;
    }

    .showroom-benefits {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 12px;
        margin: 18px 0;
    }

    .showroom-benefit {
        padding: 14px 16px;
        background: #f7f9fb;
        border: 1px solid var(--line);
        border-radius: 9px;
    }

    .showroom-benefit strong {
        display: block;
        margin-bottom: 4px;
        color: var(--ink);
        font-size: 0.91rem;
    }

    .showroom-benefit span {
        color: var(--muted);
        font-size: 0.82rem;
        line-height: 1.4;
    }

    .showroom-disclaimer {
        margin-top: 14px;
        padding: 11px 14px;
        border-left: 3px solid #d59a38;
        border-radius: 4px;
        background: #fff8eb;
        color: #6a542d;
        font-size: 0.83rem;
        line-height: 1.5;
    }

    [data-testid="stWidgetLabel"] p {
        color: #34475b;
        font-weight: 600;
    }

    [data-testid="stTextInput"] input,
    [data-testid="stNumberInput"] input,
    [data-testid="stTextArea"] textarea,
    [data-testid="stSelectbox"] [data-baseweb="select"] > div {
        background: #fff;
        border-color: #cbd6df;
        border-radius: 8px;
        color: var(--ink);
    }

    .stButton > button, [data-testid="stFormSubmitButton"] button {
        background: var(--blue);
        border: 1px solid var(--blue);
        border-radius: 8px;
        color: #fff;
        font-weight: 700;
        min-height: 2.8rem;
        transition: background 0.15s ease, transform 0.15s ease;
    }

    .stButton > button:hover, [data-testid="stFormSubmitButton"] button:hover {
        background: #105687;
        border-color: #105687;
        color: #fff;
        transform: translateY(-1px);
    }

    .hero-banner {
        position: relative;
        overflow: hidden;
        background: linear-gradient(110deg, #101d2d 0%, #1b3852 72%, #1769aa 100%);
        border-radius: 14px;
        padding: 40px 44px;
        margin: 0 0 28px;
        box-shadow: 0 12px 30px rgba(16, 29, 45, 0.14);
    }

    .hero-title {
        color: #fff !important;
        font-size: clamp(1.8rem, 3vw, 2.65rem);
        font-weight: 750;
        letter-spacing: -0.035em;
        margin: 0 0 10px;
    }

    .hero-subtitle {
        color: #d4e0ea !important;
        font-size: 1rem;
        margin: 0;
    }

    .hero-eyebrow {
        color: #a9d2f0;
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 0.15em;
        margin-bottom: 10px;
        text-transform: uppercase;
    }

    .section-header {
        background: var(--surface);
        border: 1px solid var(--line);
        border-left: 4px solid var(--blue);
        border-radius: 10px;
        padding: 18px 22px;
        margin-bottom: 22px;
        box-shadow: 0 3px 12px rgba(16, 29, 45, 0.04);
    }

    .dash-card {
        background: var(--surface);
        border: 1px solid var(--line);
        border-radius: 12px;
        padding: 24px;
        min-height: 205px;
        min-width: 0;
        transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease;
        box-shadow: 0 5px 16px rgba(16, 29, 45, 0.045);
    }

    .dash-card:hover {
        transform: translateY(-2px);
        border-color: #9ebbd2;
        box-shadow: 0 10px 24px rgba(16, 29, 45, 0.09);
    }

    .card-badge {
        display: inline-block;
        font-size: 0.7rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        padding: 5px 9px;
        border-radius: 5px;
        background: var(--blue-light);
        color: var(--blue);
        margin-bottom: 14px;
    }

    .card-title {
        font-size: 1.15rem;
        font-weight: 700;
        color: var(--ink);
        margin: 0 0 8px 0;
    }

    .card-desc {
        font-size: 0.92rem;
        color: var(--muted);
        line-height: 1.5;
        margin: 0;
    }

    .result-card {
        background: var(--surface);
        border: 1px solid var(--line);
        border-radius: 10px;
        padding: 18px;
        margin-bottom: 12px;
        min-width: 0;
        overflow: hidden;
        box-shadow: 0 4px 14px rgba(16, 29, 45, 0.045);
    }

    .result-model-name {
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        color: var(--blue);
        margin-bottom: 6px;
        overflow-wrap: anywhere;
    }

    .result-value {
        font-size: clamp(1.1rem, 1.5vw, 1.45rem);
        font-weight: 800;
        color: var(--ink);
        margin-bottom: 6px;
        overflow-wrap: anywhere;
        line-height: 1.25;
    }

    .result-meta {
        font-size: 0.85rem;
        color: var(--muted);
        overflow-wrap: anywhere;
    }

    .pill-positive {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.85rem;
        background: #e7f5ee;
        color: #17643e;
        border: 1px solid #a9d9bd;
    }

    .pill-negative {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.85rem;
        background: #fff0ef;
        color: #a63a36;
        border: 1px solid #edc0bd;
    }

    .pill-neutral {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.85rem;
        background: var(--blue-light);
        color: var(--blue);
        border: 1px solid #b7d1e4;
    }

    .rtl-box {
        direction: rtl;
        text-align: right;
        font-family: "Segoe UI", Tahoma, Arial, sans-serif;
    }

    .info-callout {
        background: #edf4f8;
        border: 1px solid #d5e3ed;
        border-radius: 9px;
        padding: 14px 18px;
        color: #34475b;
        font-size: 0.92rem;
        margin-top: 10px;
        overflow-wrap: anywhere;
    }

    [data-testid="stAlert"] {
        border-radius: 8px;
    }

    @media (max-width: 768px) {
        .main .block-container {
            padding: 1.2rem 1rem 2rem;
        }
        .hero-banner {
            padding: 28px 24px;
        }
        .showroom-benefits {
            grid-template-columns: 1fr;
        }
    }
</style>
"""
