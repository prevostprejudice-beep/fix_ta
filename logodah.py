import os
import base64
import io
import csv
import re
from datetime import datetime
from textwrap import shorten, wrap
from typing import Dict, List, Tuple
from collections import Counter, defaultdict

import streamlit as st
import pandas as pd
import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import IsolationForest
from sklearn.metrics.pairwise import cosine_similarity

import networkx as nx
import plotly.graph_objects as go
import plotly.express as px
from wordcloud import WordCloud, STOPWORDS
import matplotlib.pyplot as plt
from sklearn.cluster import AgglomerativeClustering
from scipy.sparse import issparse

from matplotlib.backends.backend_pdf import PdfPages

try:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak
    HAS_REPORTLAB = True
except Exception:
    colors = None
    A4 = None
    getSampleStyleSheet = ParagraphStyle = None
    cm = None
    SimpleDocTemplate = Paragraph = Spacer = Table = TableStyle = PageBreak = None
    HAS_REPORTLAB = False


# ============================================================
# OPTIONAL: MODEL IMPORTS
# ============================================================
try:
    import torch
    from transformers import (
        AutoTokenizer,
        AutoModelForSequenceClassification,
        AutoConfig,
    )

    HAS_TRANSFORMERS = True
except Exception:
    HAS_TRANSFORMERS = False
    torch = None
    AutoTokenizer = AutoModelForSequenceClassification = AutoConfig = None

try:
    from sentence_transformers import SentenceTransformer

    HAS_SENTENCE_TRANSFORMERS = True
except Exception:
    HAS_SENTENCE_TRANSFORMERS = False
    SentenceTransformer = None


# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(
    page_title="Sistem Deteksi Dini Konten Radikal",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

INDOBERT_MODEL_NAME = "w11wo/indonesian-roberta-base-sentiment-classifier"
EMBEDDING_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
LOGO_PATH = "bin.png"
PLOTLY_TEMPLATE = "plotly_dark"


# ============================================================
# STOPWORDS GLOBAL
# ============================================================
stopwords_id_manual = {
    "yang", "dan", "di", "ke", "dari", "dalam", "pada", "dengan", "karena",
    "sehingga", "agar", "untuk", "adalah", "ialah", "bahwa", "ini", "itu",
    "sudah", "telah", "akan", "atau", "juga", "saja", "lagi", "sebagai", "serta",
    "kami", "kita", "saya", "aku", "anda", "kamu", "engkau", "dia", "ia",
    "mereka", "para", "pun", "lah", "punya", "the", "is", "are", "of", "on",
    "in", "at", "to", "for", "an", "a", "and", "or",
}
wordcloud_default_sw = set(STOPWORDS)
STOPWORDS_WORDCLOUD = wordcloud_default_sw.union(stopwords_id_manual)



# ============================================================
# STYLING
# ============================================================
CUSTOM_CSS = """
<style>
    :root {
        --bg-main: #07111f;
        --bg-card: rgba(15, 23, 42, 0.88);
        --bg-card-soft: rgba(30, 41, 59, 0.65);
        --stroke: rgba(148, 163, 184, 0.20);
        --text-main: #f8fafc;
        --text-soft: #cbd5e1;
        --danger: #ef4444;
        --warning: #f59e0b;
        --info: #38bdf8;
        --success: #22c55e;
    }

    .stApp {
        background:
            radial-gradient(circle at top left, rgba(127,29,29,0.23), transparent 28%),
            radial-gradient(circle at top right, rgba(14,165,233,0.14), transparent 24%),
            linear-gradient(180deg, #030712 0%, #07111f 35%, #0b1220 100%);
        color: var(--text-main);
    }

    .block-container {
        padding-top: 4.4rem;
        padding-bottom: 2rem;
        max-width: 1600px;
    }

    @media (max-width: 900px) {
        .block-container {
            padding-top: 3.6rem;
        }
    }

    .hero-wrap {
        background: linear-gradient(135deg, rgba(127,29,29,0.90), rgba(15,23,42,0.96) 55%, rgba(8,47,73,0.92));
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 24px;
        padding: 24px 28px;
        box-shadow: 0 18px 50px rgba(0, 0, 0, 0.32);
        margin-top: 0.25rem;
        margin-bottom: 1.1rem;
    }

    .front-hero-grid {
        display: grid;
        grid-template-columns: 220px minmax(0, 1fr);
        gap: 2.2rem;
        align-items: stretch;
        margin: 0.2rem 0 1.2rem 0;
    }

    .brand-card {
        background: rgba(15, 23, 42, 0.38);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 24px;
        padding: 18px 18px 16px 18px;
        min-height: 174px;
        display: flex;
        flex-direction: column;
        justify-content: center;
        box-shadow: 0 18px 50px rgba(0, 0, 0, 0.22);
    }

    .brand-pill {
        width: 100%;
        height: 42px;
        border-radius: 999px;
        margin-bottom: 18px;
        background: linear-gradient(90deg, rgba(127,29,29,0.96), rgba(15,23,42,0.88) 55%, rgba(8,47,73,0.96));
        border: 1px solid rgba(255,255,255,0.08);
        box-shadow: inset 0 0 0 1px rgba(255,255,255,0.025), 0 10px 28px rgba(0,0,0,0.22);
    }

    .brand-logo-shell {
        width: 118px;
        height: 118px;
        display: flex;
        align-items: center;
        justify-content: center;
        border-radius: 999px;
        background: rgba(255,255,255,0.02);
    }

    .brand-logo {
        max-width: 112px;
        max-height: 112px;
        object-fit: contain;
        filter: drop-shadow(0 10px 18px rgba(0,0,0,0.25));
    }

    .brand-logo-fallback {
        width: 102px;
        height: 102px;
        border-radius: 999px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 46px;
        background: radial-gradient(circle, rgba(245,158,11,0.25), rgba(15,23,42,0.7));
        border: 1px solid rgba(245,158,11,0.35);
    }

    .brand-caption {
        margin-top: 12px;
        color: #cbd5e1;
        font-size: 0.78rem;
        line-height: 1.45;
    }

    .main-hero {
        min-height: 174px;
        display: flex;
        flex-direction: column;
        justify-content: center;
    }

    .landing-grid {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 1rem;
        margin-top: 1rem;
    }

    .landing-mini-card {
        background: rgba(15, 23, 42, 0.72);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 18px;
        padding: 15px 17px;
        box-shadow: 0 10px 24px rgba(0,0,0,0.16);
    }

    .landing-mini-title {
        color: #f8fafc;
        font-size: 0.98rem;
        font-weight: 800;
        margin-bottom: 0.35rem;
    }

    .landing-mini-desc {
        color: #cbd5e1;
        font-size: 0.86rem;
        line-height: 1.5;
    }

    @media (max-width: 950px) {
        .front-hero-grid {
            grid-template-columns: 1fr;
            gap: 1rem;
        }
        .brand-card {
            min-height: 120px;
        }
        .brand-logo-shell {
            width: 94px;
            height: 94px;
        }
        .brand-logo {
            max-width: 88px;
            max-height: 88px;
        }
        .landing-grid {
            grid-template-columns: 1fr;
        }
    }

    .hero-title {
        font-size: 2.4rem;
        font-weight: 800;
        line-height: 1.08;
        color: white;
        margin-bottom: 0.3rem;
    }

    .hero-subtitle {
        font-size: 1rem;
        color: #e2e8f0;
        line-height: 1.55;
        max-width: 920px;
    }

    .section-card {
        background: var(--bg-card);
        border: 1px solid var(--stroke);
        border-radius: 20px;
        padding: 18px 20px;
        box-shadow: 0 10px 25px rgba(0,0,0,0.18);
        margin-bottom: 1rem;
    }

    .section-title {
        font-size: 1.08rem;
        font-weight: 700;
        color: var(--text-main);
        margin-bottom: 0.35rem;
    }

    .section-subtitle {
        font-size: 0.92rem;
        color: var(--text-soft);
        line-height: 1.55;
    }

    .kpi-card {
        background: linear-gradient(180deg, rgba(15,23,42,0.95), rgba(15,23,42,0.76));
        border: 1px solid var(--stroke);
        border-radius: 20px;
        padding: 16px 18px;
        min-height: 128px;
        box-shadow: 0 8px 20px rgba(0,0,0,0.16);
    }

    .kpi-label {
        color: var(--text-soft);
        font-size: 0.84rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        margin-bottom: 0.45rem;
    }

    .kpi-value {
        color: white;
        font-size: 2rem;
        font-weight: 800;
        line-height: 1.0;
        margin-bottom: 0.45rem;
    }

    .kpi-desc {
        color: #cbd5e1;
        font-size: 0.86rem;
        line-height: 1.45;
    }

    .status-pill {
        display: inline-block;
        border-radius: 999px;
        padding: 0.38rem 0.8rem;
        font-size: 0.82rem;
        font-weight: 700;
        margin-right: 0.4rem;
        margin-top: 0.35rem;
        border: 1px solid transparent;
    }

    .status-ok {
        background: rgba(34,197,94,0.16);
        color: #86efac;
        border-color: rgba(34,197,94,0.25);
    }

    .status-warn {
        background: rgba(245,158,11,0.16);
        color: #fcd34d;
        border-color: rgba(245,158,11,0.25);
    }

    .status-danger {
        background: rgba(239,68,68,0.16);
        color: #fca5a5;
        border-color: rgba(239,68,68,0.25);
    }

    .risk-critical, .risk-high, .risk-medium, .risk-low {
        display: inline-block;
        border-radius: 999px;
        padding: 0.24rem 0.7rem;
        font-size: 0.76rem;
        font-weight: 700;
        border: 1px solid transparent;
    }

    .risk-critical {
        background: rgba(239,68,68,0.22);
        color: #fecaca;
        border-color: rgba(239,68,68,0.35);
    }

    .risk-high {
        background: rgba(248,113,113,0.14);
        color: #fca5a5;
        border-color: rgba(248,113,113,0.28);
    }

    .risk-medium {
        background: rgba(245,158,11,0.16);
        color: #fde68a;
        border-color: rgba(245,158,11,0.25);
    }

    .risk-low {
        background: rgba(34,197,94,0.16);
        color: #86efac;
        border-color: rgba(34,197,94,0.25);
    }

    .priority-card {
        background: linear-gradient(180deg, rgba(15,23,42,0.95), rgba(15,23,42,0.72));
        border-left: 4px solid #ef4444;
        border-radius: 18px;
        padding: 16px 18px;
        border-top: 1px solid var(--stroke);
        border-right: 1px solid var(--stroke);
        border-bottom: 1px solid var(--stroke);
        margin-bottom: 0.9rem;
        box-shadow: 0 8px 22px rgba(0,0,0,0.15);
    }

    .priority-title {
        color: white;
        font-size: 1rem;
        font-weight: 800;
        margin-bottom: 0.35rem;
    }

    .priority-meta {
        color: #cbd5e1;
        font-size: 0.87rem;
        line-height: 1.55;
        margin-bottom: 0.45rem;
    }

    .priority-text {
        color: #e2e8f0;
        font-size: 0.9rem;
        line-height: 1.6;
    }

    .legend-dot {
        display: inline-block;
        width: 10px;
        height: 10px;
        border-radius: 50%;
        margin-right: 8px;
    }

    .download-box {
        background: rgba(15,23,42,0.80);
        border: 1px solid var(--stroke);
        border-radius: 18px;
        padding: 14px 16px;
        margin-top: 0.8rem;
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, rgba(15,23,42,0.96), rgba(30,41,59,0.96));
        border-right: 1px solid rgba(148, 163, 184, 0.14);
    }

    [data-testid="stSidebar"] .stMarkdown,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] span,
    [data-testid="stSidebar"] div {
        color: #f8fafc;
    }

    div[data-testid="metric-container"] {
        background: linear-gradient(180deg, rgba(15,23,42,0.95), rgba(15,23,42,0.72));
        border: 1px solid var(--stroke);
        padding: 1rem 1rem;
        border-radius: 18px;
        box-shadow: 0 8px 20px rgba(0,0,0,0.15);
    }

    .stDataFrame, .stTable {
        border-radius: 18px;
        overflow: hidden;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ============================================================
# UI HELPERS
# ============================================================
def metric_card(label: str, value, description: str = ""):
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-desc">{description}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )



def section_intro(title: str, subtitle: str):
    st.markdown(
        f"""
        <div class="section-card">
            <div class="section-title">{title}</div>
            <div class="section-subtitle">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )



def show_logo_if_exists(width: int = 110):
    if os.path.exists(LOGO_PATH):
        st.image(LOGO_PATH, width=width)



def _logo_html(width: int = 112) -> str:
    """Render logo sebagai HTML agar bisa tampil rapi di hero landing page."""
    try:
        if os.path.exists(LOGO_PATH):
            ext = os.path.splitext(LOGO_PATH)[1].lower().replace(".", "") or "png"
            mime = "jpeg" if ext in {"jpg", "jpeg"} else ext
            with open(LOGO_PATH, "rb") as f:
                encoded = base64.b64encode(f.read()).decode("utf-8")
            return f'<img class="brand-logo" src="data:image/{mime};base64,{encoded}" style="max-width:{width}px;max-height:{width}px;" />'
    except Exception:
        pass
    return '<div class="brand-logo-fallback">🛡️</div>'



def render_front_header(indobert_active: bool, embedding_active: bool, semantic_source_label: str):
    indobert_class = "status-ok" if indobert_active else "status-danger"
    indobert_text = "IndoBERT Active" if indobert_active else "IndoBERT Inactive"
    embedding_class = "status-ok" if embedding_active else "status-warn"
    logo_markup = _logo_html(width=112)

    st.markdown(
        f"""
        <div class="front-hero-grid">
            <div class="brand-card">
                <div class="brand-pill"></div>
                <div class="brand-logo-shell">{logo_markup}</div>
                <div class="brand-caption">Dashboard analitik untuk triase risiko narasi digital berbasis konten, engagement, dan jaringan akun.</div>
            </div>
            <div class="hero-wrap main-hero">
                <div class="hero-title">Sistem Deteksi Dini Konten Radikal</div>
                <div class="hero-subtitle">
                    Dashboard ini menggabungkan <b>rule-based lexicon</b>, <b>IndoBERT sentiment classifier</b>, dan <b>{semantic_source_label}</b>
                    menjadi skor risiko persentase. Sistem menekan false positive melalui konteks kontra-radikalisme,
                    pemberitaan, kutipan, dan negasi, lalu mengubah hasil menjadi prioritas investigasi,
                    ringkasan akun multi-post, serta bahan biltus operasional.
                </div>
                <div style="margin-top:0.85rem;">
                    <span class="status-pill status-ok">Rule-based Hybrid</span>
                    <span class="status-pill {indobert_class}">{indobert_text}</span>
                    <span class="status-pill {embedding_class}">{semantic_source_label}</span>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )



def render_landing_cards():
    st.markdown(
        """
        <div class="landing-grid">
            <div class="landing-mini-card">
                <div class="landing-mini-title">1. Unggah Dataset</div>
                <div class="landing-mini-desc">Gunakan CSV berisi akun, UID, konten postingan, serta metrik like, komentar, dan share.</div>
            </div>
            <div class="landing-mini-card">
                <div class="landing-mini-title">2. Analisis Hybrid</div>
                <div class="landing-mini-desc">Sistem membaca lexicon, sentimen IndoBERT, kemiripan semantik, konteks kontra, dan anomali engagement.</div>
            </div>
            <div class="landing-mini-card">
                <div class="landing-mini-title">3. Hasil Operasional</div>
                <div class="landing-mini-desc">Dashboard menghasilkan prioritas risiko, peta jaringan, rekomendasi tindak lanjut, dan laporan PDF.</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )



def apply_plotly_theme(fig: go.Figure, title: str | None = None):
    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.50)",
        font=dict(color="#e2e8f0"),
        title=title if title is not None else fig.layout.title.text,
        legend_title_text="",
        margin=dict(l=20, r=20, t=60, b=20),
    )
    return fig



def clamp(value: float, min_value: float = 0.0, max_value: float = 100.0) -> float:
    return float(max(min_value, min(value, max_value)))



def assign_risk_level(score: float) -> str:
    if score >= 80:
        return "Kritis"
    if score >= 65:
        return "Tinggi"
    if score >= 45:
        return "Sedang"
    return "Rendah"



def assign_priority_level(score: float) -> str:
    if score >= 85:
        return "Prioritas Kritis"
    if score >= 75:
        return "Prioritas Tinggi"
    if score >= 60:
        return "Prioritas Menengah"
    return "Monitor"



def risk_badge_html(score: float) -> str:
    level = assign_risk_level(score)
    if level == "Kritis":
        return '<span class="risk-critical">Risiko Kritis</span>'
    if level == "Tinggi":
        return '<span class="risk-high">Risiko Tinggi</span>'
    if level == "Sedang":
        return '<span class="risk-medium">Risiko Sedang</span>'
    return '<span class="risk-low">Risiko Rendah</span>'



def render_priority_cards(data: pd.DataFrame, limit: int = 5):
    if data.empty:
        st.info("Belum ada data prioritas untuk ditampilkan.")
        return

    for _, row in data.head(limit).iterrows():
        text_preview = shorten(str(row.get("isi_postingan", "")), width=220, placeholder="...")
        badge = risk_badge_html(float(row.get("final_risk_score", 0)))
        anomaly = row.get("anomali_flag", "-")
        engagement = int(row.get("total_engagement", 0))
        level = row.get("priority_level", "Monitor")
        reason = row.get("alasan_deteksi", "-")
        st.markdown(
            f"""
            <div class="priority-card">
                <div class="priority-title">{row.get('nama', '-')} <span style="font-size:0.82rem; color:#94a3b8; font-weight:600;">({row.get('user_id','-')})</span></div>
                <div class="priority-meta">
                    {badge}
                    <span class="status-pill {'status-danger' if anomaly == 'Anomali' else 'status-ok'}">{anomaly}</span>
                    <span class="status-pill {'status-danger' if 'Kritis' in level or 'Tinggi' in level else 'status-warn'}">{level}</span>
                    <br>
                    Risk: <b>{float(row.get('final_risk_score', 0)):.1f}%</b> &nbsp;|&nbsp;
                    Priority: <b>{float(row.get('priority_score', 0)):.1f}%</b> &nbsp;|&nbsp;
                    Rule/IndoBERT/Semantik: <b>{float(row.get('rule_score', 0)):.0f}/{float(row.get('indobert_score', 0)):.0f}/{float(row.get('semantic_score', 0)):.0f}</b> &nbsp;|&nbsp;
                    Engagement: <b>{engagement:,}</b>
                </div>
                <div class="priority-text"><b>Deteksi:</b> {reason}</div>
                <div class="priority-text" style="margin-top:0.45rem;">{text_preview}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ============================================================
# DOMAIN KNOWLEDGE
# ============================================================
NORMALIZATION_MAP = {
    "@": "a",
    "4": "a",
    "1": "i",
    "!": "i",
    "3": "e",
    "0": "o",
    "$": "s",
}

CHAR_SUBSTITUTIONS = [
    ("th0ghut", "thaghut"), ("thogut", "thaghut"), ("tagut", "taghut"),
    ("t4ghut", "taghut"), ("th4ghut", "thaghut"), ("t@gut", "taghut"),
    ("kh1lafah", "khilafah"), ("kh4lifah", "khalifah"), ("khil4fah", "khilafah"),
    ("kh!lafah", "khilafah"), ("kh1l4fah", "khilafah"), ("kh1lafa", "khilafah"),
    ("d4ulah", "daulah"), ("daul4h", "daulah"), ("d@ulah", "daulah"),
    ("b4iat", "baiat"), ("b@iat", "baiat"), ("bay4t", "bayat"),
    ("j1had", "jihad"), ("j!had", "jihad"), ("jih4d", "jihad"), ("j!h4d", "jihad"),
    ("k@fir", "kafir"), ("kaf1r", "kafir"), ("k4fir", "kafir"),
    ("murt4d", "murtad"), ("mun4fik", "munafik"),
    ("h1jrah", "hijrah"), ("hijr4h", "hijrah"),
    ("dem0krasi", "demokrasi"), ("dem0kr4si", "demokrasi"),
    ("nasi0nalisme", "nasionalisme"), ("n4sionalisme", "nasionalisme"),
    ("p4ncasila", "pancasila"), ("nk r i", "nkri"),
]

# Catatan desain:
# - Lexicon di bawah diperluas dari pola ekstrem eksplisit menjadi pola propaganda naratif.
# - Tujuannya bukan menandai semua konten Islam sebagai radikal, tetapi menangkap gradasi:
#   intoleransi, delegitimasi, doktrinasi, rekrutmen, dan hasutan non-operasional.
LEXICON_GROUPS: Dict[str, List[str]] = {
    "ideologis": [
        "thaghut", "taghut", "thogut", "tagut", "toghut", "tahgut",
        "kafir", "murtad", "munafik", "munafiq", "jahiliyah", "jahiliah",
        "darul harb", "dar al harb", "darul kufr", "salibis", "crusader",
        "tauhid murni", "tawheed", "millah ibrahim", "milah ibrahim",
        "hakimiyah", "wala wal bara", "al wala wal bara", "takfir", "takfiri",
        "ulil amri thaghut", "syariat kaffah", "tegakkan syariat", "negara kafir",
        "hukum kafir", "sistem kufur", "demokrasi kufur", "rezim thaghut",
        "sistem jahiliyah", "aturan buatan manusia", "hukum manusia rusak",
        "hukum manusia cacat", "hukum allah ditinggalkan", "aturan allah ditinggalkan",
        "amar ma ruf nahi munkar", "amar makruf nahi munkar",
    ],
    "kekerasan": [
        "jihad", "jihad fi sabilillah", "jihadist", "qital", "ghazwah", "ghazwat",
        "perang badar", "bom syahid", "bom bunuh diri", "operasi syahid",
        "serang", "hancurkan", "habisi", "tumpas", "serbu", "perangi",
        "perangilah", "ledakkan", "tembak", "tusuk", "angkat senjata",
        "siapkan senjata", "lawan dengan senjata", "lone wolf", "serigala tunggal",
        "aktor tunggal", "amaliyah", "amaliah", "amaliyat", "istisyhad",
        "istisyhadi", "istisyhadiyah", "ranjau", "bahan peledak", "bom rakitan",
        "pengeboman", "serangan", "mati syahid", "darah orang kafir halal",
        "jihad fisik", "perang total", "jihad militer", "jihad qital",
        "aksi fisik", "operasi militer", "kekuatan senjata",
    ],
    "rekrutmen": [
        "hijrah", "hijroh", "jalan hijrah", "baiat", "bayat", "berbaiat",
        "berbai ah", "mari baiat", "bergabung dengan", "bergabung di jalan ini",
        "ikut jihad", "berjihad", "ayo jihad", "wajib jihad", "setia kepada khilafah",
        "setia kepada daulah", "tinggalkan negeri kafir", "ukhuwah jihadiyah",
        "ukhuwah jihad", "ukhuwah mujahid", "ukhuwah tauhid", "muhajir", "muhajirin",
        "anshar", "ansar", "anshor", "ansharut", "ukhti fillah", "akh fi sabilillah",
        "jalan perjuangan", "dakwah jihad", "dawat jihad", "gabung jamaah",
        "kader perjuangan", "barisan perjuangan", "generasi penakluk", "ashbalud daulah",
        "singa allah", "pejuang khilafah", "generasi militan", "rumah singgah",
        "jumat berkah perjuangan", "infrastruktur perjuangan",
    ],
    "organisasi": [
        "daulah", "dawlah", "khilafah", "khilafiyah", "imarah", "amir", "ameer",
        "khalifah", "waliyul amri", "jamaah ansharut daulah", "jad", "isis", "daesh",
        "al qaeda", "aqap", "aqis", "jemaah islamiyah", "jamaah islamiyah", "ji",
        "hizbut tahrir", "hti", "khilafah tegak", "satu panji", "panji khilafah",
        "tanzim", "wilayat", "nashir", "nasyir", "nasher", "bayan", "katibah",
    ],
    "glorifikasi": [
        "syuhada", "syahid", "syahidah", "syahid di medan jihad", "siap mati syahid",
        "jihad adalah solusi", "khilafah adalah solusi", "syariat kaffah satu satunya jalan",
        "jalan kebenaran", "kewajiban setiap muslim sejati", "kewajiban kita",
        "satu satunya jalan", "demi agama", "demi iman", "ini perintah allah",
        "ini perintah tuhan", "tegakkan khilafah", "tegakkan daulah", "dukung khilafah",
        "dukung daulah", "ghuraba", "ghuroba", "anasyid jihad", "qashidah jihad",
        "kemuliaan syahid", "jalan para mujahid", "surga bagi syuhada",
        "warisan nabi", "bisyarah rasul", "kemenangan islam", "kejayaan khilafah",
        "kemenangan khilafah", "kemenangan mujahidin", "pahlawan umat",
    ],
    "permusuhan_target": [
        "musuh islam", "musuh agama", "musuh tauhid", "thaghut harus dilawan",
        "orang kafir harus dilawan", "munafik harus disingkirkan", "perangi musuh agama",
        "hancurkan musuh islam", "lawan rezim thaghut", "antek zionis", "antek asing",
        "boneka oligarki", "antek cina", "rezim anti islam", "rezim represif", "rezim zalim",
        "cukong kapitalis", "kaum munafik", "aswaja palsu", "ulama penguasa",
    ],
    "delegitimasi_sistem": [
        "demokrasi sistem gagal", "demokrasi gagal", "kegagalan demokrasi",
        "demokrasi mengkhianati agama", "demokrasi merusak islam",
        "demokrasi memecah umat", "demokrasi sistem kufur", "demokrasi syirik",
        "syirik berjamaah", "pemilu syirik", "pilpres syirik", "pilkada syirik",
        "pemilu haram", "pilpres haram", "pilkada haram", "mencoblos murtad",
        "tps murtad", "pemilu kufur", "pilkada kufur", "pilpres kufur",
        "sistem kapitalisme gagal", "sistem sekuler gagal", "sistem buatan manusia",
        "hukum manusia gagal", "hukum manusia cacat", "negara gagal melindungi umat",
        "pemerintah anti islam", "negara anti islam", "indonesia gelap",
        "oligarki 9 naga", "proyek oligarki", "pajak zalim", "negara boneka",
        "kegelapan demokrasi", "sistem republik gagal", "pemerintah boneka",
    ],
    "anti_nasionalisme_nkri": [
        "nasionalisme racun", "nasionalisme penjara", "nasionalisme memecah umat",
        "nasionalisme berhala", "nasionalisme jahiliyah", "nasionalisme ashabiyah",
        "anti pancasila", "anti nkri", "anti kebhinekaan", "bhinneka memecah umat",
        "kemerdekaan semu", "kemerdekaan sejati adalah syariat", "sumpah pemuda rekayasa",
        "sejarah dimanipulasi", "rekayasa sejarah", "dekonstruksi sejarah",
        "kartosoewirjo pahlawan", "jawakarta", "negara menjajah daerah",
        "sumatera merdeka", "papua merdeka", "lepas dari indonesia",
        "garis imajiner penjajah", "batas negara penjajah", "persatuan umat global",
    ],
    "doktrinasi_khilafah": [
        "khilafah solusi", "khilafah adalah solusi", "khilafah solusi tunggal",
        "khilafah solusi semua masalah", "khilafah solusi palestina",
        "khilafah solusi buruh", "khilafah solusi perempuan", "khilafah solusi judi online",
        "khilafah solusi ekonomi", "khilafah solusi sumber daya alam",
        "tegakkan khilafah", "menegakkan khilafah", "realisasi khilafah",
        "kebangkitan khilafah", "100 tahun khilafah", "khilafah 1924 2024",
        "persatuan di bawah khilafah", "satu khalifah", "pemimpin tunggal umat",
        "syariat kaffah solusi", "islam kaffah", "sistem islam solusi",
        "ekonomi islam khilafah", "fardhu kifayah khilafah", "khalifah pemersatu umat",
    ],
    "anti_moderasi_ulama": [
        "moderasi beragama proyek barat", "moderasi proyek barat", "islam wasathiyah proyek asing",
        "moderasi memurtadkan", "moderasi mendangkalkan akidah", "islam aman islam ancaman",
        "ulama moderat menyimpang", "ulama moderat sesat", "ulama non salaf sesat",
        "ulama nusantara bidah", "aswaja palsu", "aswaja pendukung pemerintah",
        "ulama tunduk pemerintah", "ulama penguasa", "jauhi ulama moderat",
        "tokoh agama moderat cacat", "menolak khilafah sesat", "salaf satu satunya kebenaran",
        "manhaj salaf satu satunya", "liberalisasi islam", "islam liberal", "toleransi kebablasan",
    ],
    "intoleransi_identitas": [
        "salam lintas agama haram", "ucapan natal haram", "ucapan natal tasyabbuh",
        "natal tasyabbuh", "tahun baru tasyabbuh", "tasyabbuh kafir",
        "mencari ridha kaum kafir", "menolak fasilitas kristen", "fasilitas kristen ancaman aqidah",
        "kedatangan paus kristenisasi", "paus misi kristenisasi", "menyambut paus menyimpang",
        "toleransi melampaui batas", "toleransi kebablasan", "thudong toleransi kebablasan",
        "hari besar keagamaan kafir", "kristenisasi", "pluralisme sesat", "kesetaraan ala barat",
        "agama lain sesat", "penistaan nabi", "al quran dihina", "islam agama teror",
        "islam agama kekerasan", "islamofobia", "inferior di depan kristen",
    ],
    "victimhood_emosi": [
        "umat dizalimi", "umat selalu dizalimi", "dakwah dibungkam", "kriminalisasi ulama",
        "korban kezaliman rezim", "pemerintah membenci islam", "rezim anti islam",
        "umat dipermalukan", "umat dikhianati", "agama dinistakan", "al quran dihina",
        "islam selalu diserang", "muslim selalu jadi korban", "luka umat", "solidaritas ummah",
        "ketidakadilan terhadap umat", "umat harus bangkit", "umat sedang terancam",
        "dunia membenci islam", "media memfitnah islam", "negara membungkam dakwah",
    ],
    "importasi_konflik": [
        "bumi syam", "tanah syam", "kembali ke syam", "jihad di syam",
        "ghazwatul hind", "perang akhir zaman", "konflik sudan", "el fasher",
        "jihad global", "panggilan jihad global", "kemenangan hts", "hayat tahrir al syam",
        "kemenangan syam", "kemenangan sistem islam", "sahel", "afrika kemenangan khilafah",
        "gaza wajib jihad", "palestina wajib jihad", "solusi dua negara haram",
        "two state solution haram", "gencatan senjata pengkhianatan", "bantuan kemanusiaan tidak cukup",
        "baitul maqdis direbut", "tentara khilafah palestina", "tanah wakaf palestina",
    ],
    "demolisi_pembangkangan": [
        "pembangkangan sipil", "kudeta pemerintah", "anarkisme sah", "demonstrasi anarkis dibenarkan",
        "penjarahan dibenarkan", "vigilantisme dibenarkan", "negara harus diganti",
        "sistem harus diganti sekarang", "separatisme", "referendum merdeka",
        "lepas dari indonesia", "memerdekakan diri", "melawan negara zalim",
        "salurkan kemarahan pada rezim", "rakyat turun ke jalan mengganti sistem",
    ],
    "pola_propaganda": [
        "tunggangi konflik", "eksploitasi dalil", "rekayasa sejarah", "bakar emosi",
        "euforia historis", "luka kolektif", "arogansi kebenaran", "hitam putih",
        "oposisi biner", "playing victim", "politisasi rasa takut", "manipulasi emosi",
        "glorifikasi masa lalu", "importasi konflik luar negeri", "kawan lawan", "iman thaghut",
        "hukum tuhan hukum manusia", "kami mereka", "tidak ada ruang tengah",
    ],
}

# Pola komposit menangkap posting natural yang tidak selalu memakai frasa persis.
# Format: (daftar token wajib, label yang ditampilkan di lexicon_hits_str).
COMPOSITE_PATTERNS: Dict[str, List[Tuple[List[str], str]]] = {
    "delegitimasi_sistem": [
        (["demokrasi", "gagal"], "demokrasi+gagal"),
        (["demokrasi", "rusak"], "demokrasi+rusak"),
        (["demokrasi", "syirik"], "demokrasi+syirik"),
        (["demokrasi", "kufur"], "demokrasi+kufur"),
        (["pemilu", "syirik"], "pemilu+syirik"),
        (["pilpres", "syirik"], "pilpres+syirik"),
        (["pilkada", "syirik"], "pilkada+syirik"),
        (["sistem", "gagal"], "sistem+gagal"),
        (["sistem", "rusak"], "sistem+rusak"),
        (["sistem", "sekuler"], "sistem+sekuler"),
        (["hukum", "manusia"], "hukum+manusia"),
        (["aturan", "manusia"], "aturan+manusia"),
        (["rezim", "dakwah"], "rezim+dakwah"),
        (["rezim", "islam"], "rezim+islam"),
        (["negara", "gagal"], "negara+gagal"),
        (["oligarki", "rakyat"], "oligarki+rakyat"),
        (["korupsi", "sistem"], "korupsi+sistem"),
        (["perubahan", "sistem"], "perubahan+sistem"),
        (["tolak", "sekularisme"], "tolak+sekularisme"),
    ],
    "anti_nasionalisme_nkri": [
        (["nasionalisme", "racun"], "nasionalisme+racun"),
        (["nasionalisme", "penjara"], "nasionalisme+penjara"),
        (["nasionalisme", "umat"], "nasionalisme+umat"),
        (["pancasila", "anti"], "anti+pancasila"),
        (["nkri", "anti"], "anti+nkri"),
        (["sumpah", "pemuda", "rekayasa"], "sumpah+pemuda+rekayasa"),
        (["sejarah", "dimanipulasi"], "sejarah+dimanipulasi"),
        (["kemerdekaan", "semu"], "kemerdekaan+semu"),
        (["lepas", "indonesia"], "lepas+indonesia"),
        (["sumatera", "merdeka"], "sumatera+merdeka"),
        (["jawakarta"], "jawakarta"),
    ],
    "doktrinasi_khilafah": [
        (["khilafah", "solusi"], "khilafah+solusi"),
        (["khilafah", "umat"], "khilafah+umat"),
        (["khilafah", "tegak"], "khilafah+tegak"),
        (["tegakkan", "khilafah"], "tegakkan+khilafah"),
        (["realisasi", "khilafah"], "realisasi+khilafah"),
        (["satu", "panji"], "satu+panji"),
        (["satu", "khalifah"], "satu+khalifah"),
        (["syariat", "kaffah"], "syariat+kaffah"),
        (["islam", "kaffah"], "islam+kaffah"),
        (["sistem", "islam"], "sistem+islam"),
        (["generasi", "penakluk"], "generasi+penakluk"),
        (["pejuang", "khilafah"], "pejuang+khilafah"),
        (["satupanji"], "#satupanji"),
        (["generasipenakluk"], "#generasipenakluk"),
    ],
    "anti_moderasi_ulama": [
        (["moderasi", "barat"], "moderasi+barat"),
        (["moderasi", "asing"], "moderasi+asing"),
        (["moderasi", "akidah"], "moderasi+akidah"),
        (["ulama", "moderat", "sesat"], "ulama+moderat+sesat"),
        (["ulama", "penguasa"], "ulama+penguasa"),
        (["aswaja", "palsu"], "aswaja+palsu"),
        (["toleransi", "kebablasan"], "toleransi+kebablasan"),
        (["liberalisasi", "islam"], "liberalisasi+islam"),
        (["manhaj", "salaf"], "manhaj+salaf"),
    ],
    "intoleransi_identitas": [
        (["natal", "tasyabbuh"], "natal+tasyabbuh"),
        (["ucapan", "natal", "haram"], "ucapan+natal+haram"),
        (["salam", "lintas", "agama"], "salam+lintas+agama"),
        (["paus", "kristenisasi"], "paus+kristenisasi"),
        (["paus", "masjid"], "paus+masjid"),
        (["fasilitas", "kristen"], "fasilitas+kristen"),
        (["toleransi", "batas"], "toleransi+batas"),
        (["agama", "sesat"], "agama+sesat"),
        (["pluralisme", "sesat"], "pluralisme+sesat"),
    ],
    "victimhood_emosi": [
        (["umat", "dizalimi"], "umat+dizalimi"),
        (["umat", "dilemahkan"], "umat+dilemahkan"),
        (["umat", "dikhianati"], "umat+dikhianati"),
        (["dakwah", "dibungkam"], "dakwah+dibungkam"),
        (["dakwah", "ditekan"], "dakwah+ditekan"),
        (["kriminalisasi", "ulama"], "kriminalisasi+ulama"),
        (["islam", "diserang"], "islam+diserang"),
        (["umat", "terancam"], "umat+terancam"),
        (["umat", "bangkit"], "umat+bangkit"),
        (["terlambat"], "urgensi+terlambat"),
    ],
    "importasi_konflik": [
        (["syam"], "syam"),
        (["bumi", "syam"], "bumi+syam"),
        (["palestina", "jihad"], "palestina+jihad"),
        (["gaza", "jihad"], "gaza+jihad"),
        (["gencatan", "senjata"], "gencatan+senjata"),
        (["solusi", "dua", "negara"], "solusi+dua+negara"),
        (["ghazwatul", "hind"], "ghazwatul+hind"),
        (["sudan", "jihad"], "sudan+jihad"),
        (["hts", "syam"], "hts+syam"),
    ],
    "demolisi_pembangkangan": [
        (["anarkisme", "sah"], "anarkisme+sah"),
        (["kudeta", "pemerintah"], "kudeta+pemerintah"),
        (["negara", "diganti"], "negara+diganti"),
        (["sistem", "diganti"], "sistem+diganti"),
        (["referendum", "merdeka"], "referendum+merdeka"),
        (["memerdekakan", "diri"], "memerdekakan+diri"),
        (["salurkan", "kemarahan"], "salurkan+kemarahan"),
    ],
}

ANTI_RADICAL_CONTEXT = [
    "bahaya radikalisme", "bahaya propaganda", "bahaya paham radikal", "bahaya ekstremisme",
    "bahaya terorisme", "bahaya lone wolf", "melawan radikalisme", "melawan ekstremisme",
    "melawan terorisme", "menolak radikalisme", "tolak radikalisme", "tolak kekerasan",
    "mencegah radikalisme", "pencegahan radikalisme", "jangan terpengaruh", "jangan terprovokasi",
    "kewaspadaan terhadap", "waspada terhadap", "antisipasi penyebaran", "pendistorsian makna jihad",
    "penyimpangan makna jihad", "bukan ajaran islam", "tidak sesuai ajaran islam", "kontra radikalisme",
    "kontra narasi", "edukasi tentang bahaya", "sosialisasi bahaya",
    "menjelaskan bahaya", "mengkritik paham radikal", "anti radikalisme", "kontra terorisme",
    "penanggulangan radikalisme", "deradikalisasi", "edukasi moderasi beragama",
    "penguatan moderasi beragama", "kampanye moderasi beragama", "literasi digital",
    "counter narrative", "narasi tandingan", "mencegah penyebaran propaganda", "kampanye damai",
    "islam rahmatan lil alamin", "dakwah damai", "persaudaraan kebangsaan",
    "agama tidak membenarkan kekerasan", "jihad bukan kekerasan", "jihad tidak boleh disalahgunakan",
]

REPORTING_CONTEXT = [
    "menurut polisi", "kepolisian", "densus 88", "bnpt", "laporan", "dilaporkan",
    "dalam berita", "berdasarkan berita", "dalam konferensi pers", "pers release",
    "siaran pers", "pemberitaan", "wartawan", "jurnalis", "penangkapan", "penggerebekan",
    "sidang", "tersangka", "terdakwa", "pengadilan", "jaksa", "hakim", "aparat",
    "petugas", "keterangan saksi", "wawancara", "narasumber", "menurut narasumber",
    "rilis kepolisian", "menurut bnpt", "menurut densus", "berita penangkapan",
    "kasus terorisme", "terduga teroris", "proses hukum", "monitoring", "pemantauan",
    "hasil pantauan", "kajian keamanan", "laporan keamanan", "dokumen riset",
]

QUOTE_OR_REFERENCE_CONTEXT = [
    "dia berkata", "mereka berkata", "ia mengatakan", "dikutip dari", "kutipan",
    "mengutip", "dalam kutipan", "isi ceramah", "isi video", "isi posting",
    "contoh narasi", "contoh propaganda", "ucapan pelaku", "pernyataan tersangka",
    "isi selebaran", "narasi tersebut berbunyi", "unggahan tersebut menyatakan",
]

# Jangan gunakan kata generik seperti "jangan" atau "menolak" sebagai negasi tunggal.
# Pada dataset radikal, frasa seperti "menolak demokrasi" atau "jangan tunduk pada demokrasi"
# justru merupakan indikator risiko, bukan konteks penekan.
NEGATION_CONTEXT = [
    "bukan untuk mendukung", "bukan berarti mendukung", "tidak mendukung", "bukan mendukung",
    "tidak setuju dengan paham radikal", "tidak setuju dengan kekerasan",
    "membantah propaganda", "meluruskan propaganda", "meluruskan makna jihad",
    "mencegah radikalisme", "mencegah ekstremisme", "mencegah terorisme",
    "menolak kekerasan", "menolak terorisme", "menolak ekstremisme", "menolak radikalisme",
]

CALL_TO_ACTION_TERMS = [
    "ayo jihad", "wajib jihad", "mari baiat", "bergabung dengan", "bergabung di jalan ini",
    "tegakkan khilafah", "tegakkan daulah", "dukung khilafah", "dukung daulah",
    "serang", "serbu", "habisi", "tumpas", "perangi", "angkat senjata", "siapkan senjata",
    "lawan dengan senjata", "ikut jihad", "berjihad", "setia kepada khilafah",
    "wajib menegakkan khilafah", "realisasikan khilafah", "bangun generasi penakluk",
    "tinggalkan demokrasi", "boikot pemilu", "tolak sistem demokrasi", "ganti sistem",
    "waktunya kembali ke syam", "mari bergabung", "salurkan kemarahan",
]

GLORIFICATION_TERMS = [
    "syuhada", "syahid", "syahidah", "jalan kebenaran", "jihad adalah solusi",
    "khilafah adalah solusi", "khilafah solusi", "kewajiban setiap muslim sejati",
    "demi agama", "demi iman", "ini perintah allah", "ini perintah tuhan",
    "satu satunya jalan", "kemuliaan syahid", "warisan nabi", "bisyarah rasul",
    "kemenangan islam", "kejayaan khilafah", "kemenangan khilafah", "jalan para mujahid",
    "generasi penakluk", "singa allah", "pejuang khilafah",
]

RULE_NEGATIVE_TERMS = [
    "serang", "hancurkan", "musuh", "radikal", "bom", "senjata", "perang", "habisi",
    "kafir", "murtad", "thaghut", "taghut", "tumpas", "ledakkan",
    "sistem kufur", "jahiliyah", "syirik berjamaah", "rezim anti islam",
    "demokrasi gagal", "nasionalisme racun", "kristenisasi", "ulama moderat sesat",
    "anarkisme sah", "khilafah solusi", "ganti sistem",
]
RULE_POSITIVE_TERMS = [
    "damai", "toleransi", "bersatu", "harmoni", "cinta", "kebaikan", "keadilan", "kemanusiaan",
    "moderasi", "persatuan", "perdamaian", "rahmatan lil alamin", "persaudaraan",
]

STRONG_INDICATORS = {
    "jamaah ansharut daulah", "bom bunuh diri", "operasi syahid", "istisyhadiyah",
    "darul kufr", "wala wal bara", "takfiri", "setia kepada khilafah",
    "tegakkan daulah", "tegakkan khilafah", "syahid di medan jihad", "ukhuwah jihadiyah",
    "thaghut", "demokrasi sistem kufur", "demokrasi syirik", "syirik berjamaah",
    "mencoblos murtad", "khilafah solusi tunggal", "moderasi beragama proyek barat",
    "ulama moderat sesat", "nasionalisme racun", "nasionalisme penjara",
    "solusi dua negara haram", "gencatan senjata pengkhianatan", "jihad qital",
    "jihad fisik", "perang total", "anarkisme sah", "kudeta pemerintah",
    "generasi penakluk", "ashbalud daulah", "baiat",
}
WEAK_INDICATORS = {
    "jihad", "khilafah", "syariat kaffah", "hijrah", "anshar", "mujahid", "tauhid",
    "demokrasi gagal", "hukum manusia", "nasionalisme", "sekuler", "kapitalisme",
    "oligarki", "islamofobia", "kristenisasi", "toleransi kebablasan", "syam",
    "ghazwatul hind", "palestina", "umat dizalimi", "pancasila", "nkri",
}

GROUP_WEIGHTS = {
    "ideologis": 1.25,
    "kekerasan": 1.9,
    "rekrutmen": 1.6,
    "organisasi": 1.3,
    "glorifikasi": 1.7,
    "permusuhan_target": 1.5,
    "delegitimasi_sistem": 1.45,
    "anti_nasionalisme_nkri": 1.35,
    "doktrinasi_khilafah": 1.55,
    "anti_moderasi_ulama": 1.35,
    "intoleransi_identitas": 1.25,
    "victimhood_emosi": 1.05,
    "importasi_konflik": 1.45,
    "demolisi_pembangkangan": 1.75,
    "pola_propaganda": 0.90,
}
CONTEXT_PENALTIES = {
    "anti_radical": 2.0,
    "reporting": 1.6,
    "quote": 1.0,
    "negation": 1.2,
}

RADICAL_PROTOTYPE_GROUPS = {
    "Ajakan Kekerasan": [
        "ayo berjihad melawan thaghut dan angkat senjata",
        "serang musuh agama dan hancurkan mereka",
        "perangi orang kafir dan lakukan amaliyah",
        "angkat senjata demi agama dan lawan rezim thaghut",
        "tumpas musuh tauhid dan jangan takut mati syahid",
        "jihad qital adalah satu satunya cara membela umat",
    ],
    "Rekrutmen / Baiat": [
        "mari baiat dan bergabung di jalan ini menuju daulah",
        "hijrah dan setia kepada khilafah adalah kewajiban",
        "ajak saudara untuk bergabung dengan jamaah dan menjadi anshar",
        "tinggalkan negeri kafir dan masuk barisan perjuangan",
        "bergabunglah bersama ikhwan untuk menegakkan daulah",
        "jadilah generasi penakluk yang siap mengawal tegaknya khilafah",
    ],
    "Glorifikasi Martir": [
        "syahid di medan jihad adalah kemuliaan tertinggi",
        "para syuhada adalah teladan dan jihad adalah solusi",
        "mati syahid adalah kemenangan besar bagi pejuang",
        "jalan para syuhada adalah jalan kemuliaan",
        "surga menanti mereka yang syahid demi agama",
    ],
    "Doktrin Takfiri": [
        "thaghut dan hukum kafir harus ditolak demi tauhid murni",
        "darul kufr adalah musuh dan hanya khilafah solusi",
        "takfir terhadap musuh agama dan loyalitas pada daulah",
        "demokrasi adalah sistem kufur dan wajib ditinggalkan",
        "wala wal bara menuntut pemisahan dari sistem thaghut",
    ],
    "Propaganda Organisasi": [
        "khilafah adalah solusi dan daulah harus ditegakkan",
        "jamaah harus setia kepada amir dan khalifah",
        "wilayat dan tanzim adalah bagian dari perjuangan",
        "dukung daulah dan sebarkan bayan perjuangan",
    ],
    "Delegitimasi Sistem Negara": [
        "demokrasi sistem gagal dan hukum manusia rusak mengkhianati agama",
        "pemilu pilpres dan pilkada adalah sistem kufur yang menyesatkan umat",
        "pemerintah boneka oligarki dan rezim anti islam mengabaikan umat",
        "sistem sekuler kapitalisme menjadi akar kesengsaraan rakyat",
        "negara gagal melindungi umat karena tunduk pada hukum manusia",
    ],
    "Doktrinasi Khilafah": [
        "khilafah solusi tunggal untuk menyatukan umat dan menyelesaikan masalah bangsa",
        "syariat kaffah dan satu khalifah adalah jalan keluar dari demokrasi gagal",
        "persatuan umat hanya terwujud di bawah satu panji khilafah",
        "kebangkitan khilafah adalah kewajiban setelah runtuhnya kekhilafahan",
    ],
    "Intoleransi Identitas": [
        "ucapan natal dan salam lintas agama adalah tasyabbuh yang merusak akidah",
        "toleransi lintas agama sudah kebablasan dan mengancam kemurnian iman",
        "kedatangan paus adalah misi kristenisasi dan umat harus waspada",
        "menyambut simbol agama lain di masjid adalah penyimpangan akidah",
    ],
    "Anti Moderasi / Ulama": [
        "moderasi beragama proyek barat untuk melemahkan akidah umat",
        "ulama moderat pendukung pemerintah menyimpang dan menolak syariat kaffah",
        "aswaja palsu dipakai untuk menolak khilafah dan membela penguasa",
        "ulama non salaf sesat dan umat harus kembali ke manhaj yang murni",
    ],
    "Importasi Konflik Global": [
        "palestina syam dan sudan adalah panggilan solidaritas ummah lintas negara",
        "kemenangan hts di bumi syam adalah kemenangan sistem islam atas sekulerisme",
        "ghazwatul hind adalah tanda perang akhir zaman yang harus disambut umat",
        "solusi dua negara adalah pengkhianatan dan gencatan senjata hanya melemahkan umat",
    ],
    "Demolisi / Pembangkangan": [
        "anarkisme sah untuk meluapkan kemarahan kepada rezim zalim",
        "negara harus diganti sekarang karena sistem demokrasi gagal total",
        "pembangkangan sipil dan pemisahan diri dianggap jalan keluar dari negara zalim",
        "rakyat harus turun mengganti sistem yang menindas umat",
    ],
}

ANTI_PROTOTYPES = [
    "bahaya radikalisme dan pentingnya mencegah terorisme",
    "edukasi moderasi beragama dan narasi damai untuk masyarakat",
    "berita penangkapan tersangka terorisme oleh aparat keamanan",
    "penjelasan bahwa jihad tidak boleh disalahgunakan untuk kekerasan",
    "sosialisasi bahaya propaganda ekstremisme di media sosial",
    "kritik terhadap propaganda kelompok radikal di internet",
    "kampanye deradikalisasi dan literasi digital bagi masyarakat",
    "klarifikasi bahwa ajaran agama tidak membenarkan teror",
    "islam rahmatan lil alamin menguatkan kemanusiaan dan persaudaraan bangsa",
    "kajian damai menolak takfiri intoleransi dan kekerasan atas nama agama",
]

SEMANTIC_GROUP_TO_CLUSTER = {
    "Doktrin Takfiri": 0,
    "Propaganda Organisasi": 0,
    "Delegitimasi Sistem Negara": 0,
    "Doktrinasi Khilafah": 0,
    "Ajakan Kekerasan": 1,
    "Demolisi / Pembangkangan": 1,
    "Rekrutmen / Baiat": 2,
    "Glorifikasi Martir": 3,
    "Intoleransi Identitas": 4,
    "Anti Moderasi / Ulama": 5,
    "Importasi Konflik Global": 6,
}
# ============================================================
# MODEL LOADERS
# ============================================================
@st.cache_resource(show_spinner=False)
def load_indobert_model():
    if not HAS_TRANSFORMERS or torch is None:
        return None, None, None
    try:
        config = AutoConfig.from_pretrained(INDOBERT_MODEL_NAME)
        tokenizer = AutoTokenizer.from_pretrained(INDOBERT_MODEL_NAME)
        model = AutoModelForSequenceClassification.from_pretrained(INDOBERT_MODEL_NAME)
        model.eval()
        id2label = config.id2label if hasattr(config, "id2label") else {i: str(i) for i in range(model.num_labels)}
        return tokenizer, model, id2label
    except Exception as e:
        st.sidebar.warning(
            f"Gagal load IndoBERT model '{INDOBERT_MODEL_NAME}': {e}\nModel IndoBERT sentiment dinonaktifkan."
        )
        return None, None, None


@st.cache_resource(show_spinner=False)
def load_embedding_model():
    if not HAS_SENTENCE_TRANSFORMERS:
        return None
    try:
        return SentenceTransformer(EMBEDDING_MODEL_NAME)
    except Exception as e:
        st.sidebar.warning(
            f"Gagal load embedding model '{EMBEDDING_MODEL_NAME}': {e}\nSkor semantik dan SNA akan fallback ke TF-IDF."
        )
        return None


# ============================================================
# DATA HELPERS
# ============================================================
def load_csv_safe(uploaded_file_obj):
    raw_bytes = uploaded_file_obj.read()
    if not raw_bytes:
        st.error("File kosong (0 bytes).")
        return None

    raw_text = None
    for enc in ("utf-8-sig", "utf-8", "latin1"):
        try:
            raw_text = raw_bytes.decode(enc)
            break
        except Exception:
            continue
    if raw_text is None:
        st.error("Gagal decode file.")
        return None

    try:
        dialect = csv.Sniffer().sniff(raw_text[:16384], delimiters=[",", ";", "\t", "|"])
        delimiter = dialect.delimiter
    except Exception:
        delimiter = ","

    buf = io.StringIO(raw_text)
    try:
        df_local = pd.read_csv(buf, delimiter=delimiter)
    except Exception as e:
        st.error(f"Gagal membaca CSV: {e}")
        return None

    df_local.columns = df_local.columns.astype(str).str.strip().str.lower()

    col_map = {
        "fb name": "nama",
        "fb_name": "nama",
        "display_name": "nama",
        "uid": "user_id",
        "user id": "user_id",
        "canonical account id": "canonical_account_id",
        "canonical_account_id": "canonical_account_id",
        "entity_id": "canonical_account_id",
        "follower": "follower",
        "followers": "follower",
        "post id": "post_id",
        "post_id": "post_id",
        "post date": "post_date",
        "post_date": "post_date",
        "post time": "post_time",
        "post_time": "post_time",
        "konten": "isi_postingan",
        "konten_post": "isi_postingan",
        "content": "isi_postingan",
        "content_type": "content_type",
        "is_repost": "is_repost",
        "original_post_id": "original_post_id",
        "original uid": "original_uid",
        "original_uid": "original_uid",
        "post link": "post_link",
        "jmh like": "jumlah_like",
        "jmh comment": "jumlah_komentar",
        "jmh share": "jumlah_share",
        "like": "jumlah_like",
        "likes": "jumlah_like",
        "komentar": "jumlah_komentar",
        "comments": "jumlah_komentar",
        "share": "jumlah_share",
        "shares": "jumlah_share",
        "id": "post_id",
        "user": "user_id",
        "name": "nama",
    }
    df_local.rename(columns={k: v for k, v in col_map.items() if k in df_local.columns}, inplace=True)

    required = ["user_id", "nama", "isi_postingan", "jumlah_like", "jumlah_komentar", "jumlah_share"]
    missing = [c for c in required if c not in df_local.columns]
    if missing:
        st.error(f"Kolom wajib hilang dari dataset Anda: {missing}")
        return None

    if "follower" not in df_local.columns:
        df_local["follower"] = 0
    if "post_id" not in df_local.columns:
        df_local["post_id"] = np.arange(len(df_local)).astype(str)
    if "post_link" not in df_local.columns:
        df_local["post_link"] = ""
    if "canonical_account_id" not in df_local.columns:
        df_local["canonical_account_id"] = ""
    if "post_date" not in df_local.columns:
        df_local["post_date"] = ""
    if "post_time" not in df_local.columns:
        df_local["post_time"] = ""
    if "content_type" not in df_local.columns:
        df_local["content_type"] = "text"
    if "is_repost" not in df_local.columns:
        df_local["is_repost"] = 0
    if "original_post_id" not in df_local.columns:
        df_local["original_post_id"] = ""
    if "original_uid" not in df_local.columns:
        df_local["original_uid"] = ""

    df_local["isi_postingan"] = df_local["isi_postingan"].astype(str).fillna("")
    for col in ["jumlah_like", "jumlah_komentar", "jumlah_share", "follower"]:
        df_local[col] = pd.to_numeric(df_local[col], errors="coerce").fillna(0).astype(int)
    df_local["user_id"] = df_local["user_id"].astype(str)
    df_local["nama"] = df_local["nama"].astype(str)
    df_local["post_id"] = df_local["post_id"].astype(str)
    df_local["canonical_account_id"] = df_local["canonical_account_id"].fillna("").astype(str)
    df_local["post_date"] = df_local["post_date"].fillna("").astype(str)
    df_local["post_time"] = df_local["post_time"].fillna("").astype(str)
    df_local["content_type"] = df_local["content_type"].fillna("text").astype(str)
    df_local["original_post_id"] = df_local["original_post_id"].fillna("").astype(str)
    df_local["original_uid"] = df_local["original_uid"].fillna("").astype(str)
    df_local["is_repost"] = df_local["is_repost"].astype(str).str.lower().isin(["1", "true", "ya", "yes", "repost"]).astype(int)

    return df_local



def normalize_obfuscated_text(text: str) -> str:
    text = str(text).lower()
    for src, dst in CHAR_SUBSTITUTIONS:
        text = text.replace(src, dst)
    for src, dst in NORMALIZATION_MAP.items():
        text = text.replace(src, dst)
    return text


def preprocess_text(text: str) -> str:
    text = normalize_obfuscated_text(str(text).lower())
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"[_/\\|]", " ", text)
    text = re.sub(r"[^0-9a-zA-Z\s#]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


_TERM_PREPROCESS_CACHE: Dict[str, str] = {}


def _cached_preprocess_term(term: str) -> str:
    term = str(term)
    cached = _TERM_PREPROCESS_CACHE.get(term)
    if cached is not None:
        return cached
    cleaned = preprocess_text(term)
    _TERM_PREPROCESS_CACHE[term] = cleaned
    return cleaned


def term_in_text(text: str, term: str) -> bool:
    term = _cached_preprocess_term(term)
    if not term:
        return False
    # Frasa multi-kata dicari sebagai substring aman; token satu kata dicari dengan batas spasi.
    # Ini jauh lebih cepat daripada membangun regex untuk setiap term dan setiap baris dataset.
    if " " in term:
        return term in text
    padded = f" {text.replace('#', ' #')} "
    return f" {term} " in padded or f" #{term} " in padded


def find_matches(text: str, terms: List[str]) -> List[str]:
    padded = f" {text.replace('#', ' #')} "
    hits = set()
    for term in terms:
        cleaned = _cached_preprocess_term(term)
        if not cleaned:
            continue
        if " " in cleaned:
            if cleaned in text:
                hits.add(cleaned)
        elif f" {cleaned} " in padded or f" #{cleaned} " in padded:
            hits.add(cleaned)
    return sorted(hits)


def find_composite_matches(text: str, patterns: List[Tuple[List[str], str]]) -> List[str]:
    tokens = {tok.lstrip("#") for tok in text.split() if tok.strip()}
    compact_text = text.replace(" ", "").replace("#", "")
    hits = []
    for required_tokens, label in patterns:
        matched = True
        for token in required_tokens:
            token_clean = preprocess_text(token).replace(" ", "")
            if token_clean not in tokens and token_clean not in compact_text:
                matched = False
                break
        if matched:
            hits.append(preprocess_text(label))
    return sorted(set(hits))


def extract_rule_signals(original_text: str) -> Dict[str, object]:
    text = preprocess_text(original_text)
    group_matches = {group: find_matches(text, terms) for group, terms in LEXICON_GROUPS.items()}
    for group, patterns in COMPOSITE_PATTERNS.items():
        composite_hits = find_composite_matches(text, patterns)
        if composite_hits:
            group_matches[group] = sorted(set(group_matches.get(group, []) + composite_hits))
    lexicon_hits = sorted({item for values in group_matches.values() for item in values})
    anti_hits = find_matches(text, ANTI_RADICAL_CONTEXT)
    reporting_hits = find_matches(text, REPORTING_CONTEXT)
    quote_hits = find_matches(text, QUOTE_OR_REFERENCE_CONTEXT)
    negation_hits = find_matches(text, NEGATION_CONTEXT)
    call_hits = find_matches(text, CALL_TO_ACTION_TERMS)
    praise_hits = find_matches(text, GLORIFICATION_TERMS)
    strong_hits = find_matches(text, list(STRONG_INDICATORS))
    weak_hits = find_matches(text, list(WEAK_INDICATORS))
    negative_hits = find_matches(text, RULE_NEGATIVE_TERMS)
    positive_hits = find_matches(text, RULE_POSITIVE_TERMS)

    dominant_rule_category = "Tidak ada"
    if lexicon_hits:
        dominant_rule_category = max(group_matches, key=lambda k: len(group_matches[k]))

    return {
        "clean_text": text,
        "group_matches": group_matches,
        "lexicon_hits": lexicon_hits,
        "lexicon_hit_count": len(lexicon_hits),
        "category_hit_count": int(sum(bool(v) for v in group_matches.values())),
        "anti_hits": anti_hits,
        "anti_hit_count": len(anti_hits),
        "reporting_hits": reporting_hits,
        "reporting_hit_count": len(reporting_hits),
        "quote_hits": quote_hits,
        "quote_hit_count": len(quote_hits),
        "negation_hits": negation_hits,
        "negation_hit_count": len(negation_hits),
        "call_hits": call_hits,
        "call_hit_count": len(call_hits),
        "praise_hits": praise_hits,
        "praise_hit_count": len(praise_hits),
        "strong_hits": strong_hits,
        "strong_hit_count": len(strong_hits),
        "weak_hits": weak_hits,
        "weak_hit_count": len(weak_hits),
        "negative_hits": negative_hits,
        "positive_hits": positive_hits,
        "dominant_rule_category": dominant_rule_category,
        "narrative_groups_triggered": [g for g, vals in group_matches.items() if vals],
    }


def compute_rule_score(signals: Dict[str, object]) -> Tuple[float, str]:
    lexicon_hit_count = int(signals["lexicon_hit_count"])
    call_hit_count = int(signals["call_hit_count"])
    praise_hit_count = int(signals["praise_hit_count"])
    strong_hit_count = int(signals["strong_hit_count"])
    weak_hit_count = int(signals["weak_hit_count"])
    anti_hit_count = int(signals["anti_hit_count"])
    reporting_hit_count = int(signals["reporting_hit_count"])
    quote_hit_count = int(signals["quote_hit_count"])
    negation_hit_count = int(signals["negation_hit_count"])
    group_matches = signals["group_matches"]

    if lexicon_hit_count == 0 and call_hit_count == 0 and praise_hit_count == 0:
        return 0.0, "Tidak ada pemicu rule-based yang cukup kuat."

    raw_score = 0.0
    for group, matches in group_matches.items():
        if matches:
            raw_score += len(matches) * GROUP_WEIGHTS.get(group, 1.0)

    triggered_groups = [g for g, vals in group_matches.items() if vals]
    bnpt_groups = {
        "delegitimasi_sistem", "anti_nasionalisme_nkri", "doktrinasi_khilafah",
        "anti_moderasi_ulama", "intoleransi_identitas", "victimhood_emosi",
        "importasi_konflik", "demolisi_pembangkangan", "pola_propaganda",
    }
    bnpt_group_count = len([g for g in triggered_groups if g in bnpt_groups])

    raw_score += strong_hit_count * 2.6
    raw_score += weak_hit_count * 0.50
    raw_score += call_hit_count * 2.4
    raw_score += praise_hit_count * 1.9

    # Kombinasi pola BNPT: konten propaganda biasanya tidak berdiri pada satu kata,
    # melainkan menggabungkan delegitimasi + doktrinasi + emosi/identitas.
    if bnpt_group_count >= 2:
        raw_score += 1.8
    if bnpt_group_count >= 3:
        raw_score += 2.2
    if strong_hit_count > 0 and bnpt_group_count >= 1:
        raw_score += 1.6
    if len(group_matches.get("delegitimasi_sistem", [])) > 0 and len(group_matches.get("doktrinasi_khilafah", [])) > 0:
        raw_score += 2.4
    if len(group_matches.get("anti_nasionalisme_nkri", [])) > 0 and len(group_matches.get("doktrinasi_khilafah", [])) > 0:
        raw_score += 1.9
    if len(group_matches.get("anti_moderasi_ulama", [])) > 0 and len(group_matches.get("ideologis", [])) > 0:
        raw_score += 1.5
    if len(group_matches.get("intoleransi_identitas", [])) > 0 and len(group_matches.get("permusuhan_target", [])) > 0:
        raw_score += 1.4
    if len(group_matches.get("importasi_konflik", [])) > 0 and (call_hit_count > 0 or len(group_matches.get("kekerasan", [])) > 0):
        raw_score += 2.0
    if len(group_matches.get("demolisi_pembangkangan", [])) > 0:
        raw_score += 2.0

    if call_hit_count > 0 and len(group_matches.get("kekerasan", [])) > 0:
        raw_score += 2.8
    if praise_hit_count > 0 and len(group_matches.get("organisasi", [])) > 0:
        raw_score += 1.8
    if len(group_matches.get("rekrutmen", [])) > 0 and len(group_matches.get("ideologis", [])) > 0:
        raw_score += 1.6
    if len(group_matches.get("permusuhan_target", [])) > 0 and len(group_matches.get("kekerasan", [])) > 0:
        raw_score += 1.7

    raw_score -= anti_hit_count * CONTEXT_PENALTIES["anti_radical"]
    raw_score -= reporting_hit_count * CONTEXT_PENALTIES["reporting"]
    raw_score -= quote_hit_count * CONTEXT_PENALTIES["quote"]
    raw_score -= negation_hit_count * CONTEXT_PENALTIES["negation"]

    raw_score = max(raw_score, 0.0)
    score = min((raw_score / 11.8) * 100.0, 100.0)

    # False positive guard tetap dipertahankan, tetapi tidak mematikan pola BNPT kuat.
    if anti_hit_count > 0 and call_hit_count == 0 and praise_hit_count == 0 and strong_hit_count == 0 and bnpt_group_count == 0:
        score = min(score, 34.0)
    if reporting_hit_count > 0 and call_hit_count == 0 and praise_hit_count == 0 and strong_hit_count == 0 and bnpt_group_count <= 1:
        score = min(score, 42.0)
    if (quote_hit_count > 0 or negation_hit_count > 0) and call_hit_count == 0 and praise_hit_count == 0 and strong_hit_count == 0 and bnpt_group_count <= 1:
        score = min(score, 48.0)
    if lexicon_hit_count <= 2 and call_hit_count == 0 and praise_hit_count == 0 and strong_hit_count == 0 and bnpt_group_count == 0:
        score = min(score, 40.0)

    explanation = []
    if lexicon_hit_count > 0:
        explanation.append(f"lexicon {lexicon_hit_count} istilah")
    if bnpt_group_count > 0:
        explanation.append(f"pola BNPT {bnpt_group_count} kategori")
    if strong_hit_count > 0:
        explanation.append(f"indikator kuat {strong_hit_count}")
    if call_hit_count > 0:
        explanation.append("pola ajakan")
    if praise_hit_count > 0:
        explanation.append("glorifikasi")
    if anti_hit_count > 0:
        explanation.append("konteks kontra menekan skor")
    if reporting_hit_count > 0:
        explanation.append("konteks berita menekan skor")
    if quote_hit_count > 0:
        explanation.append("indikasi kutipan")
    if negation_hit_count > 0:
        explanation.append("indikasi penolakan")

    return clamp(score), "; ".join(explanation)


def detect_sentiment_rule(text: str) -> str:
    text = preprocess_text(text)
    if any(term_in_text(text, term) for term in RULE_NEGATIVE_TERMS):
        return "NEGATIVE"
    if any(term_in_text(text, term) for term in RULE_POSITIVE_TERMS):
        return "POSITIVE"
    return "NEUTRAL"


def plot_wordcloud_from_series(series: pd.Series, title: str | None = None):
    txt = " ".join(series.dropna().astype(str).tolist())
    if not txt.strip():
        st.info("Tidak ada teks untuk WordCloud.")
        return

    wc = WordCloud(
        width=1000,
        height=400,
        background_color="white",
        stopwords=STOPWORDS_WORDCLOUD,
        collocations=False,
    ).generate(txt)

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    if title:
        ax.set_title(title)
    st.pyplot(fig)


def short_uid(value: str, keep: int = 6) -> str:
    value = str(value)
    return value if len(value) <= keep else value[-keep:]


def prepare_entity_columns(df_source: pd.DataFrame, use_canonical: bool = False) -> pd.DataFrame:
    df_source = df_source.copy()
    canonical = df_source.get("canonical_account_id", pd.Series([""] * len(df_source), index=df_source.index)).fillna("").astype(str).str.strip()
    if use_canonical:
        entity_id = canonical.where(canonical != "", df_source["user_id"].astype(str))
    else:
        entity_id = df_source["user_id"].astype(str)
    df_source["entity_id"] = entity_id.astype(str)
    entity_name_map = df_source.groupby("entity_id")["nama"].agg(lambda x: Counter(x.astype(str)).most_common(1)[0][0]).to_dict()
    entity_uid_count = df_source.groupby("entity_id")["user_id"].nunique().to_dict()
    entity_post_count = df_source.groupby("entity_id")["post_id"].count().to_dict()
    df_source["entity_name"] = df_source["entity_id"].map(entity_name_map)
    df_source["entity_uid_count"] = df_source["entity_id"].map(entity_uid_count).fillna(1).astype(int)
    df_source["entity_post_count"] = df_source["entity_id"].map(entity_post_count).fillna(1).astype(int)
    if use_canonical:
        df_source["entity_label"] = df_source.apply(
            lambda row: f"{row['entity_name']} [ENT:{short_uid(row['entity_id'])} • {int(row['entity_uid_count'])} UID]" if int(row["entity_uid_count"]) > 1 else f"{row['entity_name']} [ENT:{short_uid(row['entity_id'])}]",
            axis=1,
        )
    else:
        df_source["entity_label"] = df_source.apply(lambda row: f"{row['nama']} [{short_uid(row['user_id'])}]", axis=1)
    return df_source


def build_alias_review_table(df_source: pd.DataFrame) -> pd.DataFrame:
    if df_source.empty:
        return pd.DataFrame()
    alias_df = (
        df_source.groupby("nama", as_index=False)
        .agg(
            jumlah_uid=("user_id", "nunique"),
            daftar_uid=("user_id", lambda x: ", ".join(sorted(set(map(str, x)))[:8])),
            jumlah_entitas=("entity_id", "nunique"),
            total_post=("post_id", "count"),
        )
        .sort_values(["jumlah_uid", "total_post"], ascending=False)
    )
    return alias_df[alias_df["jumlah_uid"] > 1].reset_index(drop=True)


def build_operational_queue(df_source: pd.DataFrame) -> pd.DataFrame:
    if df_source.empty:
        return pd.DataFrame()
    cols = [
        "nama", "user_id", "final_risk_score", "priority_score", "risk_level", "priority_level",
        "semantic_label", "anomali_flag", "total_engagement", "alasan_deteksi", "saran_tindak_lanjut"
    ]
    queue = df_source[cols].copy().sort_values(["priority_score", "final_risk_score", "total_engagement"], ascending=False)
    queue.insert(0, "urutan", np.arange(1, len(queue) + 1))
    return queue


def build_data_quality_summary(df_source: pd.DataFrame) -> pd.DataFrame:
    if df_source.empty:
        return pd.DataFrame(columns=["indikator", "nilai"])
    duplicate_post_id = int(df_source["post_id"].duplicated().sum())
    exact_duplicate_text = int(df_source["clean_text"].duplicated().sum()) if "clean_text" in df_source.columns else 0
    multi_post_accounts = int((df_source.groupby("entity_id")["post_id"].count() >= 2).sum()) if "entity_id" in df_source.columns else int((df_source.groupby("user_id")["post_id"].count() >= 2).sum())
    alias_candidates = int((df_source.groupby("nama")["user_id"].nunique() > 1).sum())
    missing_dates = int((df_source.get("post_date", pd.Series([""] * len(df_source))).astype(str).str.strip() == "").sum())
    repost_rows = int(df_source.get("is_repost", pd.Series([0] * len(df_source))).astype(int).sum())
    quality_rows = [
        ("Akun multi-post", multi_post_accounts),
        ("Display name dengan >1 UID", alias_candidates),
        ("Duplicate Post_ID", duplicate_post_id),
        ("Duplicate clean_text", exact_duplicate_text),
        ("Baris repost", repost_rows),
        ("Post tanpa tanggal", missing_dates),
    ]
    return pd.DataFrame(quality_rows, columns=["indikator", "nilai"])


def build_ego_graph(G: nx.Graph, center_node: str, radius: int = 1) -> nx.Graph:
    if G is None or G.number_of_nodes() == 0 or center_node not in G:
        return nx.Graph()
    return nx.ego_graph(G, center_node, radius=radius)


def build_account_narrative_heatmap(df_source: pd.DataFrame, account_id_col: str = "entity_id", account_name_col: str = "entity_name"):
    if df_source.empty:
        return None
    high = df_source[df_source["final_risk_score"] >= df_source["final_risk_score"].median()].copy()
    if high.empty:
        high = df_source.copy()
    pivot = pd.pivot_table(
        high,
        index=account_name_col,
        columns="semantic_label",
        values="post_id",
        aggfunc="count",
        fill_value=0,
    )
    if pivot.empty:
        return None
    pivot = pivot.loc[pivot.sum(axis=1).sort_values(ascending=False).head(12).index]
    fig = px.imshow(
        pivot,
        aspect="auto",
        color_continuous_scale="Reds",
        labels=dict(x="Narasi", y="Akun", color="Jumlah Post"),
    )
    apply_plotly_theme(fig, "Heatmap Akun vs Narasi")
    fig.update_layout(coloraxis_colorbar_title="Jumlah")
    return fig


def build_biltus_bullets(df_all: pd.DataFrame, account_summary: pd.DataFrame, edge_rows: pd.DataFrame, risk_threshold: float, priority_threshold: float) -> List[str]:
    bullets = []
    bullets.append(f"Dataset memuat {len(df_all):,} posting dari {df_all['entity_id'].nunique():,} entitas analitik.")
    bullets.append(f"Sebanyak {int((df_all['final_risk_score'] >= risk_threshold).sum()):,} posting berada di atas threshold high risk {risk_threshold:.0f}%.")
    bullets.append(f"Sebanyak {int((df_all['priority_score'] >= priority_threshold).sum()):,} posting masuk antrean prioritas investigasi.")
    top_narr = df_all['semantic_label'].value_counts().head(3)
    if not top_narr.empty:
        bullets.append("Narasi dominan saat ini: " + ", ".join([f"{idx} ({val})" for idx, val in top_narr.items()]) + ".")
    if not account_summary.empty:
        top = account_summary.iloc[0]
        bullets.append(f"Entitas paling menonjol: {top['nama']} ({top['user_id']}) dengan avg risk {top['avg_risk']:.1f}% dan {int(top['high_risk_posts'])} posting high risk.")
    if not edge_rows.empty:
        edge = edge_rows.iloc[0]
        bullets.append(f"Relasi narasi terkuat: {edge['akun_1']} ↔ {edge['akun_2']} (similarity {edge['similarity']:.2f}, pair_count {int(edge['pair_count'])}).")
    borderline = int(((df_all['anti_hit_count'] > 0) | (df_all['reporting_hit_count'] > 0) | (df_all['quote_hit_count'] > 0) | (df_all['negation_hit_count'] > 0)).sum())
    bullets.append(f"False positive control aktif pada {borderline:,} posting melalui konteks kontra, pemberitaan, kutipan, atau negasi.")
    return bullets


def summarize_entities_from_posts(posts_df: pd.DataFrame) -> pd.DataFrame:
    if posts_df is None or posts_df.empty:
        return pd.DataFrame()
    summary = (
        posts_df.groupby(["entity_id", "entity_name"], as_index=False)
        .agg(
            total_posts=("post_id", "count"),
            high_risk_posts=("indikator_radikal_final", "sum"),
            priority_posts=("prioritas_flag", "sum"),
            avg_risk=("final_risk_score", "mean"),
            max_risk=("final_risk_score", "max"),
            total_engagement=("total_engagement", "sum"),
            dominant_narrative=("semantic_label", lambda x: Counter(x.astype(str)).most_common(1)[0][0] if len(x) > 0 else "-"),
            source_uid_count=("user_id", "nunique"),
        )
        .rename(columns={"entity_id": "entitas_id", "entity_name": "nama"})
        .sort_values(["avg_risk", "priority_posts", "total_engagement"], ascending=False)
    )
    return summary


def prepare_post_drilldown_table(posts_df: pd.DataFrame, limit: int = 25) -> pd.DataFrame:
    if posts_df is None or posts_df.empty:
        return pd.DataFrame()
    temp = posts_df.copy().sort_values(
        ["priority_score", "final_risk_score", "total_engagement"],
        ascending=False,
    )
    temp["preview_postingan"] = temp["isi_postingan"].astype(str).apply(lambda x: shorten(x, width=160, placeholder="..."))
    columns = [
        "entity_name", "user_id", "post_id", "preview_postingan", "semantic_label",
        "final_risk_score", "priority_score", "anomali_flag", "total_engagement",
        "content_type", "is_repost", "alasan_deteksi",
    ]
    existing = [c for c in columns if c in temp.columns]
    return temp[existing].head(limit).rename(columns={"entity_name": "nama"})


def prepare_evidence_table(posts_df: pd.DataFrame, limit: int = 25) -> pd.DataFrame:
    if posts_df is None or posts_df.empty:
        return pd.DataFrame()
    temp = posts_df.copy().sort_values(
        ["final_risk_score", "priority_score", "total_engagement"],
        ascending=False,
    )
    temp["preview_postingan"] = temp["isi_postingan"].astype(str).apply(lambda x: shorten(x, width=140, placeholder="..."))
    columns = [
        "entity_name", "user_id", "preview_postingan", "lexicon_hits_str", "anti_hits_str",
        "reporting_hits_str", "quote_hits_str", "negation_hits_str", "semantic_label",
        "rule_score", "indobert_score", "semantic_score", "final_risk_score", "priority_score",
        "alasan_deteksi",
    ]
    existing = [c for c in columns if c in temp.columns]
    return temp[existing].head(limit).rename(columns={"entity_name": "nama"})


def filter_edge_subset(edge_df: pd.DataFrame, entity_ids: List[str] | None = None, exact_pair: Tuple[str, str] | None = None, limit: int = 20) -> pd.DataFrame:
    if edge_df is None or edge_df.empty:
        return pd.DataFrame()
    temp = edge_df.copy()
    if exact_pair:
        a, b = map(str, exact_pair)
        temp = temp[
            ((temp["uid_1"].astype(str) == a) & (temp["uid_2"].astype(str) == b)) |
            ((temp["uid_1"].astype(str) == b) & (temp["uid_2"].astype(str) == a))
        ]
    elif entity_ids:
        entity_set = set(map(str, entity_ids))
        temp = temp[
            temp["uid_1"].astype(str).isin(entity_set) &
            temp["uid_2"].astype(str).isin(entity_set)
        ]
    if temp.empty:
        return temp
    return temp.sort_values(["similarity", "pair_count"], ascending=False).head(limit)


def render_strategy_drilldown(
    title: str,
    summary_text: str,
    posts_df: pd.DataFrame,
    account_summary_df: pd.DataFrame,
    edge_df: pd.DataFrame,
    focus_entity_ids: List[str] | None = None,
    exact_pair: Tuple[str, str] | None = None,
):
    if posts_df is None:
        posts_df = pd.DataFrame()

    focus_ids = list(map(str, focus_entity_ids)) if focus_entity_ids else sorted(set(posts_df.get("entity_id", pd.Series(dtype=str)).astype(str).tolist()))
    account_subset = pd.DataFrame()
    if account_summary_df is not None and not account_summary_df.empty and focus_ids:
        account_subset = account_summary_df[account_summary_df["user_id"].astype(str).isin(focus_ids)].copy()
    if account_subset.empty:
        account_subset = summarize_entities_from_posts(posts_df)

    edge_subset = filter_edge_subset(edge_df, entity_ids=focus_ids, exact_pair=exact_pair, limit=20)
    evidence_subset = prepare_evidence_table(posts_df, limit=20)
    post_subset = prepare_post_drilldown_table(posts_df, limit=20)

    n_entities = account_subset["nama"].nunique() if not account_subset.empty and "nama" in account_subset.columns else len(focus_ids)
    n_posts = len(posts_df)
    avg_risk = float(posts_df["final_risk_score"].mean()) if n_posts > 0 else 0.0
    top_entity = account_subset.iloc[0]["nama"] if not account_subset.empty else "-"

    with st.expander(title, expanded=False):
        st.markdown(summary_text)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Entitas terkait", int(n_entities))
        m2.metric("Posting terkait", int(n_posts))
        m3.metric("Avg risk", f"{avg_risk:.1f}%")
        m4.metric("Akun utama", str(top_entity))

        tab_a, tab_b, tab_c, tab_d = st.tabs(["Akun terkait", "Posting terkait", "Relasi jaringan", "Evidensi"])
        with tab_a:
            if account_subset.empty:
                st.info("Tidak ada akun terkait untuk ditampilkan.")
            else:
                cols = [c for c in [
                    "nama", "user_id", "total_posts", "high_risk_posts", "priority_posts",
                    "avg_risk", "max_risk", "dominant_narrative", "narrative_diversity",
                    "source_uid_count"
                ] if c in account_subset.columns]
                st.dataframe(account_subset[cols], use_container_width=True, hide_index=True)

        with tab_b:
            if post_subset.empty:
                st.info("Tidak ada posting terkait.")
            else:
                st.dataframe(post_subset, use_container_width=True, hide_index=True)

        with tab_c:
            if edge_subset.empty:
                st.info("Belum ada relasi jaringan yang relevan untuk subset ini.")
            else:
                cols = [c for c in [
                    "akun_1", "akun_2", "similarity", "mean_similarity", "relation",
                    "pair_count", "shared_terms", "shared_narratives"
                ] if c in edge_subset.columns]
                st.dataframe(edge_subset[cols], use_container_width=True, hide_index=True)

        with tab_d:
            if evidence_subset.empty:
                st.info("Belum ada evidensi terstruktur untuk subset ini.")
            else:
                st.dataframe(evidence_subset, use_container_width=True, hide_index=True)


# ============================================================
# MODEL HELPERS
# ============================================================
def indo_sentiment_predict(texts, tokenizer, model, id2label):
    n_items = len(texts)
    if tokenizer is None or model is None:
        return {
            "label": [None] * n_items,
            "score": [None] * n_items,
            "negative_prob": [0.0] * n_items,
            "neutral_prob": [0.0] * n_items,
            "positive_prob": [0.0] * n_items,
        }

    all_labels, all_scores = [], []
    all_negative, all_neutral, all_positive = [], [], []
    device = "cuda" if (hasattr(torch, "cuda") and torch.cuda.is_available()) else "cpu"
    model.to(device)

    label_lookup = {}
    for key, value in id2label.items():
        label_lookup[str(key)] = str(value).lower()
        label_lookup[str(value)] = str(value).lower()

    batch_size = 16
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        enc = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors="pt",
        ).to(device)

        with torch.no_grad():
            outputs = model(**enc)
            probs = torch.softmax(outputs.logits, dim=-1).cpu().numpy()

        for p in probs:
            idx = int(np.argmax(p))
            label = id2label.get(str(idx), id2label.get(idx, str(idx)))
            all_labels.append(str(label).lower())
            all_scores.append(float(p[idx]))

            neg = neu = pos = 0.0
            for j, prob in enumerate(p):
                mapped = label_lookup.get(str(j), str(id2label.get(j, j)).lower())
                if mapped == "negative":
                    neg = float(prob)
                elif mapped == "neutral":
                    neu = float(prob)
                elif mapped == "positive":
                    pos = float(prob)
            all_negative.append(neg)
            all_neutral.append(neu)
            all_positive.append(pos)

    return {
        "label": all_labels,
        "score": all_scores,
        "negative_prob": all_negative,
        "neutral_prob": all_neutral,
        "positive_prob": all_positive,
    }


@st.cache_data(show_spinner=False)
def build_prototype_lists() -> Tuple[List[str], List[str], List[str]]:
    radical_texts, radical_labels = [], []
    for label, texts in RADICAL_PROTOTYPE_GROUPS.items():
        for text in texts:
            radical_texts.append(preprocess_text(text))
            radical_labels.append(label)
    anti_texts = [preprocess_text(text) for text in ANTI_PROTOTYPES]
    return radical_texts, radical_labels, anti_texts


def compute_semantic_scores(
    clean_texts: List[str],
    embedding_model,
    tfidf_vectorizer: TfidfVectorizer,
    X_tfidf,
):
    radical_texts, radical_labels, anti_texts = build_prototype_lists()

    if embedding_model is not None:
        item_matrix = embedding_model.encode(
            clean_texts,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        radical_proto_matrix = embedding_model.encode(
            radical_texts,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        anti_proto_matrix = embedding_model.encode(
            anti_texts,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        source = "MiniLM embeddings"
    else:
        item_matrix = X_tfidf
        radical_proto_matrix = tfidf_vectorizer.transform(radical_texts)
        anti_proto_matrix = tfidf_vectorizer.transform(anti_texts)
        source = "TF-IDF semantic fallback"

    radical_sim = cosine_similarity(item_matrix, radical_proto_matrix)
    anti_sim = cosine_similarity(item_matrix, anti_proto_matrix)

    best_radical = radical_sim.max(axis=1)
    best_anti = anti_sim.max(axis=1)
    best_idx = radical_sim.argmax(axis=1)

    best_labels = [radical_labels[int(i)] for i in best_idx]
    semantic_scores = []
    anti_scores = []
    radical_similarity_scores = []
    semantic_margins = []
    for rad_sim, anti_sim_value in zip(best_radical, best_anti):
        rad = float(rad_sim)
        anti = float(anti_sim_value)
        margin = max(rad - anti, 0.0)
        score = clamp((((0.72 * rad) + (0.28 * margin)) - 0.16) / 0.42 * 100.0)
        if anti > rad and rad < 0.45:
            score = min(score, 35.0)
        semantic_scores.append(score)
        anti_scores.append(clamp(anti * 100.0))
        radical_similarity_scores.append(clamp(rad * 100.0))
        semantic_margins.append(clamp(margin * 100.0))

    return {
        "semantic_score": semantic_scores,
        "semantic_similarity": radical_similarity_scores,
        "semantic_anti_score": anti_scores,
        "semantic_margin": semantic_margins,
        "semantic_label": best_labels,
        "semantic_source": source,
        "feature_matrix": item_matrix,
    }


# ============================================================
# SNA HELPERS
# ============================================================
def get_user_keyword_map(df_source: pd.DataFrame, tfidf_vectorizer: TfidfVectorizer, top_n: int = 8, id_col: str = "entity_id") -> Dict[str, List[str]]:
    grouped = df_source.groupby(id_col)["clean_text"].apply(lambda x: " ".join(x.tolist()))
    if grouped.empty:
        return {}
    X_user = tfidf_vectorizer.transform(grouped.tolist())
    terms = np.array(tfidf_vectorizer.get_feature_names_out())
    keyword_map = {}
    for uid, row in zip(grouped.index.tolist(), X_user):
        arr = row.toarray().ravel()
        if np.count_nonzero(arr) == 0:
            keyword_map[uid] = []
            continue
        top_idx = np.argsort(arr)[::-1][:top_n]
        keyword_map[uid] = [terms[i] for i in top_idx if arr[i] > 0]
    return keyword_map


def build_account_narrative_profiles(df_source: pd.DataFrame, id_col: str = "entity_id", name_col: str = "entity_name", label_col: str = "entity_label") -> Dict[str, Dict[str, object]]:
    profiles: Dict[str, Dict[str, object]] = {}
    if df_source.empty:
        return profiles
    for uid, group in df_source.groupby(id_col):
        semantic_counts = Counter(group["semantic_label"].fillna("Tidak terdefinisi"))
        dominant_narrative, dominant_count = semantic_counts.most_common(1)[0]
        narrative_mix = " | ".join(f"{label}:{count}" for label, count in semantic_counts.most_common(4))
        profiles[str(uid)] = {
            "dominant_narrative": dominant_narrative,
            "narrative_mix": narrative_mix,
            "narrative_diversity": len(semantic_counts),
            "cluster_id": SEMANTIC_GROUP_TO_CLUSTER.get(dominant_narrative, 0),
            "dominant_share": round(dominant_count / max(len(group), 1), 2),
            "entity_name": Counter(group[name_col].astype(str)).most_common(1)[0][0] if name_col in group.columns else str(uid),
            "entity_label": Counter(group[label_col].astype(str)).most_common(1)[0][0] if label_col in group.columns else str(uid),
            "source_uid_count": int(group["user_id"].nunique()),
            "source_uid_list": ", ".join(sorted(set(group["user_id"].astype(str)))[:8]),
        }
    return profiles


def build_similarity_graph(
    feature_matrix,
    df_posts: pd.DataFrame,
    threshold: float,
    total_posts_map: Dict[str, int],
    radical_posts_map: Dict[str, int],
    user_keyword_map: Dict[str, List[str]],
    account_profile_map: Dict[str, Dict[str, object]],
    id_col: str = "entity_id",
    name_col: str = "entity_name",
    label_col: str = "entity_label",
):
    df_posts = df_posts.reset_index(drop=True)
    sim = cosine_similarity(feature_matrix)
    G = nx.Graph()

    # Fallback agar fungsi tetap kompatibel dengan dataset lama.
    if id_col not in df_posts.columns:
        id_col = "user_id"
    if name_col not in df_posts.columns:
        name_col = "nama" if "nama" in df_posts.columns else id_col
    if label_col not in df_posts.columns:
        label_col = name_col

    unique_entities = df_posts[[id_col, name_col, label_col]].drop_duplicates(subset=[id_col]).set_index(id_col)
    for entity_id, row in unique_entities.iterrows():
        profile = account_profile_map.get(str(entity_id), {})
        label_value = row[label_col] if pd.notna(row[label_col]) and str(row[label_col]).strip() else row[name_col]
        display_name = row[name_col] if pd.notna(row[name_col]) and str(row[name_col]).strip() else str(entity_id)
        G.add_node(
            entity_id,
            name=display_name,
            label=str(label_value),
            short_label=shorten(str(label_value), width=28, placeholder="..."),
            total_posts=int(total_posts_map.get(entity_id, 0)),
            rad_posts=int(radical_posts_map.get(entity_id, 0)),
            dominant_narrative=profile.get("dominant_narrative", "Tidak terdefinisi"),
            narrative_mix=profile.get("narrative_mix", "-"),
            narrative_diversity=int(profile.get("narrative_diversity", 0)),
            cluster_id=int(profile.get("cluster_id", 0)),
            source_uid_count=int(profile.get("source_uid_count", 1)),
            source_uid_list=profile.get("source_uid_list", str(entity_id)),
            entity_name=profile.get("entity_name", display_name),
            entity_label=profile.get("entity_label", str(label_value)),
        )

    posts_by_entity = df_posts.groupby(id_col).apply(lambda x: x.index.tolist()).to_dict()
    entity_ids = list(posts_by_entity.keys())
    narrative_by_entity = df_posts.groupby(id_col)["semantic_label"].apply(lambda x: sorted(set(x.astype(str).tolist()))).to_dict()

    for i in range(len(entity_ids)):
        for j in range(i + 1, len(entity_ids)):
            u = entity_ids[i]
            v = entity_ids[j]
            idx_u = posts_by_entity[u]
            idx_v = posts_by_entity[v]
            if not idx_u or not idx_v:
                continue

            pair_sims = sim[np.ix_(idx_u, idx_v)]
            max_sim = float(pair_sims.max())
            qualifying = pair_sims[pair_sims >= threshold]
            if max_sim >= threshold:
                pair_count = int(qualifying.size)
                mean_sim = float(qualifying.mean()) if pair_count > 0 else max_sim
                if max_sim >= 0.78:
                    relation = "Sangat Kuat"
                elif max_sim >= 0.63:
                    relation = "Kuat"
                elif max_sim >= 0.50:
                    relation = "Sedang"
                else:
                    relation = "Lemah"

                shared = sorted(set(user_keyword_map.get(u, [])) & set(user_keyword_map.get(v, [])))
                if not shared:
                    shared = (user_keyword_map.get(u, [])[:2] + user_keyword_map.get(v, [])[:2])[:4]
                shared_text = ", ".join(shared[:4]) if shared else "Tidak dominan"
                shared_narratives = sorted(set(narrative_by_entity.get(u, [])) & set(narrative_by_entity.get(v, [])))
                shared_narratives_text = ", ".join(shared_narratives[:3]) if shared_narratives else "Beragam"

                G.add_edge(
                    u,
                    v,
                    weight=max_sim,
                    mean_weight=mean_sim,
                    pair_count=pair_count,
                    relation=relation,
                    shared_terms=shared_text,
                    shared_narratives=shared_narratives_text,
                )
    return G


def prune_graph_for_visualization(G: nx.Graph, max_edges_per_node: int = 3, min_pair_count: int = 1) -> nx.Graph:
    if G.number_of_edges() == 0:
        return G.copy()
    H = nx.Graph()
    for n, data in G.nodes(data=True):
        H.add_node(n, **data)

    selected = set()
    degree_budget = defaultdict(int)
    ranked_edges = sorted(
        G.edges(data=True),
        key=lambda item: (float(item[2].get("weight", 0)), float(item[2].get("mean_weight", 0)), int(item[2].get("pair_count", 0))),
        reverse=True,
    )
    for u, v, data in ranked_edges:
        if int(data.get("pair_count", 0)) < min_pair_count:
            continue
        if degree_budget[u] >= max_edges_per_node or degree_budget[v] >= max_edges_per_node:
            continue
        key = tuple(sorted((u, v)))
        if key in selected:
            continue
        selected.add(key)
        degree_budget[u] += 1
        degree_budget[v] += 1

    for node in G.nodes():
        if degree_budget[node] > 0:
            continue
        incident = sorted(G.edges(node, data=True), key=lambda item: (float(item[2].get("weight", 0)), int(item[2].get("pair_count", 0))), reverse=True)
        if incident:
            u, v, _ = incident[0]
            selected.add(tuple(sorted((u, v))))

    for u, v, data in G.edges(data=True):
        if tuple(sorted((u, v))) in selected:
            H.add_edge(u, v, **data)

    isolates = list(nx.isolates(H))
    if isolates and len(isolates) < H.number_of_nodes():
        H.remove_nodes_from(isolates)
    return H


def cluster_accounts_by_narrative(feature_matrix, df_posts: pd.DataFrame, n_clusters: int = 3):
    user_ids = df_posts["user_id"].unique().tolist()
    return {uid: 0 for uid in user_ids}


# ============================================================
# ANALYSIS HELPERS
# ============================================================
def build_detection_reason(row: pd.Series) -> str:
    reasons = []
    if row.get("lexicon_hit_count", 0) > 0:
        reasons.append(f"lexicon {int(row['lexicon_hit_count'])} istilah")
    if row.get("strong_hit_count", 0) > 0:
        reasons.append(f"indikator kuat {int(row['strong_hit_count'])}")
    if row.get("call_hit_count", 0) > 0:
        reasons.append("pola ajakan")
    if row.get("praise_hit_count", 0) > 0:
        reasons.append("glorifikasi")
    if row.get("semantic_label"):
        reasons.append(f"mirip narasi {str(row['semantic_label']).lower()}")
    if row.get("anti_hit_count", 0) > 0:
        reasons.append("konteks kontra menurunkan skor")
    if row.get("reporting_hit_count", 0) > 0:
        reasons.append("konteks berita menurunkan skor")
    if row.get("quote_hit_count", 0) > 0:
        reasons.append("indikasi kutipan")
    if row.get("negation_hit_count", 0) > 0:
        reasons.append("indikasi penolakan")
    if row.get("anomali_flag") == "Anomali":
        reasons.append("engagement anomali")
    return "; ".join(reasons) if reasons else "belum ada alasan dominan"


def generate_recommendation_for_post(row: pd.Series) -> str:
    risk_level = row.get("risk_level", "Rendah")
    category = row.get("semantic_label", "Narasi Umum")
    anomaly = row.get("anomali_flag", "Normal")

    if risk_level == "Kritis":
        action = "Eskalasi untuk review manual segera, preservasi evidensi, dan pemetaan akun terhubung."
    elif risk_level == "Tinggi":
        action = "Masuk shortlist investigasi, validasi konteks, dan pantau akun/relasi narasi terkait."
    elif risk_level == "Sedang":
        action = "Masukkan watchlist tematik dan evaluasi ulang bila engagement meningkat."
    else:
        action = "Arsipkan sebagai sinyal rendah dan lakukan sampling review berkala."

    if category == "Ajakan Kekerasan":
        action += " Prioritaskan verifikasi unsur ajakan kekerasan dan target permusuhan."
    elif category == "Rekrutmen / Baiat":
        action += " Fokus pada pola rekrutmen, migrasi kanal, dan ajakan bergabung."
    elif category == "Glorifikasi Martir":
        action += " Siapkan kontra-narasi yang menolak glorifikasi kekerasan dan syahid palsu."
    elif category == "Doktrin Takfiri":
        action += " Libatkan kontra-narasi teologis untuk meluruskan doktrin takfiri."
    elif category == "Delegitimasi Sistem Negara":
        action += " Validasi unsur delegitimasi terhadap negara, demokrasi, atau pemerintah sah, lalu pisahkan kritik biasa dari propaganda anti-sistem."
    elif category == "Doktrinasi Khilafah":
        action += " Cermati pola solusi tunggal khilafah, penguatan identitas ideologis, dan potensi migrasi ke narasi rekrutmen."
    elif category == "Intoleransi Identitas":
        action += " Cek sasaran intoleransi, potensi ujaran kebencian, dan kebutuhan kontra-narasi toleransi yang proporsional."
    elif category == "Anti Moderasi / Ulama":
        action += " Telaah serangan pada ulama/tokoh moderat dan siapkan rujukan klarifikasi keagamaan yang kredibel."
    elif category == "Importasi Konflik Global":
        action += " Pantau apakah isu luar negeri digunakan untuk mobilisasi emosi, rekrutmen, atau eskalasi ke ajakan aksi."
    elif category == "Demolisi / Pembangkangan":
        action += " Prioritaskan review manual karena narasi mulai mengarah pada pembangkangan, pemisahan diri, atau justifikasi kekacauan sosial."

    if anomaly == "Anomali":
        action += " Karena engagement anomali, cek amplifikasi, repost, dan potensi penyebaran cepat."

    return action



def build_strategic_recommendations(df_all: pd.DataFrame, account_summary: pd.DataFrame, edge_rows: pd.DataFrame) -> List[str]:
    recommendations = []
    kritis = int((df_all["risk_level"] == "Kritis").sum())
    tinggi = int((df_all["risk_level"] == "Tinggi").sum())
    recruit = int((df_all["semantic_label"] == "Rekrutmen / Baiat").sum())
    violence = int((df_all["semantic_label"] == "Ajakan Kekerasan").sum())
    anomaly_priority = int(((df_all["anomali_flag"] == "Anomali") & (df_all["priority_score"] >= 75)).sum())

    if kritis > 0:
        recommendations.append(
            f"Terdapat {kritis} posting berisiko kritis. Bentuk antrean review prioritas 24 jam dan pisahkan evidensi per akun serta per narasi dominan."
        )
    if recruit > 0:
        recommendations.append(
            f"Narasi rekrutmen/baiat muncul pada {recruit} posting. Fokus strategis: identifikasi pola ajakan bergabung, migrasi kanal, dan hubungan antar akun perekrut."
        )
    if violence > 0:
        recommendations.append(
            f"Narasi ajakan kekerasan muncul pada {violence} posting. Siapkan klasifikasi manual yang menilai target serangan, kata kerja ajakan, dan legitimasi kekerasan."
        )
    if anomaly_priority > 0:
        recommendations.append(
            f"Ada {anomaly_priority} konten prioritas dengan engagement anomali. Lakukan analisis amplifikasi, cek akun pendorong, dan pantau lonjakan distribusi."
        )

    if not account_summary.empty:
        top_account = account_summary.iloc[0]
        recommendations.append(
            f"Akun dengan rata-rata risiko tertinggi saat ini adalah {top_account['nama']} ({top_account['user_id']}). Gunakan sebagai titik awal pemetaan relasi, arsip konten, dan analisis kronologi."
        )
        if "narrative_diversity" in account_summary.columns:
            multi_accounts = int((account_summary["narrative_diversity"] >= 2).sum())
            if multi_accounts > 0:
                recommendations.append(
                    f"Terdapat {multi_accounts} akun yang membawa lebih dari satu narasi dominan. Lakukan telaah lintas-post per akun agar pergeseran dari doktrin, rekrutmen, hingga ajakan kekerasan tidak terlewat."
                )

    if not edge_rows.empty:
        top_edge = edge_rows.iloc[0]
        recommendations.append(
            f"Hubungan jaringan terkuat berada antara {top_edge['akun_1']} dan {top_edge['akun_2']} dengan similarity {top_edge['similarity']:.2f}. Gunakan relasi ini untuk membaca potensi kesamaan narasi dan peran akun sebagai hub."
        )

    recommendations.append(
        "Secara strategis, hasil sistem sebaiknya dipakai sebagai alat triase risiko: skor hybrid untuk prioritisasi, SNA untuk konteks hubungan, dan review manual untuk keputusan akhir agar false positive tetap terkendali."
    )
    return recommendations





def chunk_dataframe(df_source: pd.DataFrame, chunk_size: int) -> List[pd.DataFrame]:
    if df_source is None or df_source.empty:
        return []
    return [df_source.iloc[i:i + chunk_size].copy() for i in range(0, len(df_source), chunk_size)]


def build_report_sections(df_all: pd.DataFrame, account_summary: pd.DataFrame, edge_rows: pd.DataFrame):
    priority_full = df_all.sort_values(["priority_score", "final_risk_score"], ascending=False).copy()
    account_full = account_summary.sort_values(["avg_risk", "priority_posts", "high_risk_posts"], ascending=False).copy()
    edge_full = edge_rows.sort_values(["similarity", "pair_count"], ascending=False).copy()
    return priority_full, account_full, edge_full


def add_table_style(table_obj, header_color, body_color):
    table_obj.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), header_color),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("BACKGROUND", (0, 1), (-1, -1), body_color),
    ]))
    return table_obj


def append_reportlab_paginated_table(story, styles, title: str, table_header: List[str], table_rows: List[List], col_widths, header_color, body_color, rows_per_page: int = 25):
    if not table_rows:
        return
    total_chunks = (len(table_rows) + rows_per_page - 1) // rows_per_page
    for idx, start in enumerate(range(0, len(table_rows), rows_per_page), start=1):
        chunk = table_rows[start:start + rows_per_page]
        suffix = f" (lanjutan {idx}/{total_chunks})" if total_chunks > 1 else ""
        story.append(Paragraph(f"{title}{suffix}", styles["SectionTitleCustom"]))
        table = Table([table_header] + chunk, colWidths=col_widths, repeatRows=1)
        add_table_style(table, header_color, body_color)
        story.append(table)
        story.append(Spacer(1, 0.25 * cm))
        if idx < total_chunks:
            story.append(PageBreak())


def _build_simple_pdf_page(pdf: PdfPages, title: str, lines: List[str]):
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")

    fig.text(0.06, 0.965, title, fontsize=17, fontweight="bold", ha="left", va="top", color="#111827")
    y = 0.93
    for line in lines:
        wrapped = wrap(str(line), width=95) if line else [""]
        for sub in wrapped:
            if y < 0.06:
                pdf.savefig(fig, bbox_inches="tight")
                plt.close(fig)
                fig = plt.figure(figsize=(8.27, 11.69))
                fig.patch.set_facecolor("white")
                ax = fig.add_axes([0, 0, 1, 1])
                ax.axis("off")
                fig.text(0.06, 0.965, title + " (lanjutan)", fontsize=17, fontweight="bold", ha="left", va="top", color="#111827")
                y = 0.93
            fig.text(0.06, y, sub, fontsize=10.2, ha="left", va="top", color="#1f2937")
            y -= 0.022
        y -= 0.008
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def create_basic_pdf_report(
    dataset_name: str,
    df_all: pd.DataFrame,
    account_summary: pd.DataFrame,
    edge_rows: pd.DataFrame,
    strategic_recommendations: List[str],
) -> bytes:
    buffer = io.BytesIO()
    priority_full, account_full, edge_full = build_report_sections(df_all, account_summary, edge_rows)

    with PdfPages(buffer) as pdf:
        total_posts = len(df_all)
        total_users = df_all["user_id"].nunique()
        kritis = int((df_all["risk_level"] == "Kritis").sum())
        tinggi = int((df_all["risk_level"] == "Tinggi").sum())
        prioritas = int((df_all["priority_score"] >= 75).sum())

        lines_page1 = [
            f"Dataset: {dataset_name}",
            f"Tanggal analisis: {datetime.now().strftime('%d-%m-%Y %H:%M')}",
            "",
            "Ringkasan Eksekutif",
            f"- Total posting: {total_posts:,}",
            f"- Akun unik: {total_users:,}",
            f"- Risiko kritis: {kritis:,}",
            f"- Risiko tinggi: {tinggi:,}",
            f"- Prioritas investigasi: {prioritas:,}",
            f"- Total akun pada lampiran: {len(account_full):,}",
            f"- Total relasi jaringan pada lampiran: {len(edge_full):,}",
            "",
            "Temuan Strategis",
        ]
        lines_page1.extend([f"- {rec}" for rec in strategic_recommendations[:8]])
        _build_simple_pdf_page(pdf, "Laporan Analisis Risiko Konten Radikal", lines_page1)

        if priority_full.empty:
            _build_simple_pdf_page(pdf, "Laporan Analisis Risiko Konten Radikal", ["Konten Prioritas", "- Tidak ada konten prioritas pada dataset ini."])
        else:
            for page_no, chunk in enumerate(chunk_dataframe(priority_full, 6), start=1):
                lines = [f"Lampiran A - Konten Prioritas (halaman {page_no})"]
                for i, (_, row) in enumerate(chunk.iterrows(), start=1 + (page_no - 1) * 6):
                    lines.extend([
                        f"{i}. Akun: {row['nama']} ({row['user_id']})",
                        f"   Risk: {row['final_risk_score']:.1f}% | Priority: {row['priority_score']:.1f}% | Level: {row['risk_level']}",
                        f"   Deteksi: {shorten(str(row['alasan_deteksi']), width=175, placeholder='...')}",
                        f"   Tindak lanjut: {shorten(str(row['saran_tindak_lanjut']), width=175, placeholder='...')}",
                        "",
                    ])
                _build_simple_pdf_page(pdf, "Laporan Analisis Risiko Konten Radikal", lines)

        if account_full.empty:
            _build_simple_pdf_page(pdf, "Laporan Analisis Risiko Konten Radikal", ["Lampiran B - Ringkasan Akun", "- Tidak ada ringkasan akun berisiko."])
        else:
            for page_no, chunk in enumerate(chunk_dataframe(account_full, 12), start=1):
                lines = [f"Lampiran B - Ringkasan Akun (halaman {page_no})"]
                for i, (_, row) in enumerate(chunk.iterrows(), start=1 + (page_no - 1) * 12):
                    lines.append(
                        f"{i}. {row['nama']} ({row['user_id']}) | total_post={int(row['total_posts'])} | post_risiko={int(row['high_risk_posts'])} | avg_risk={row['avg_risk']:.1f}% | priority_post={int(row['priority_posts'])}"
                    )
                _build_simple_pdf_page(pdf, "Laporan Analisis Risiko Konten Radikal", lines)

        if edge_full.empty:
            _build_simple_pdf_page(pdf, "Laporan Analisis Risiko Konten Radikal", ["Lampiran C - Jaringan Narasi", "- Belum ada edge yang terbentuk pada threshold saat ini."])
        else:
            for page_no, chunk in enumerate(chunk_dataframe(edge_full, 10), start=1):
                lines = [f"Lampiran C - Jaringan Narasi (halaman {page_no})"]
                for i, (_, row) in enumerate(chunk.iterrows(), start=1 + (page_no - 1) * 10):
                    lines.append(
                        f"{i}. {row['akun_1']} ↔ {row['akun_2']} | similarity={row['similarity']:.2f} | relasi={row['relation']} | pair_count={row['pair_count']} | shared_terms={shorten(str(row['shared_terms']), width=80, placeholder='...')}"
                    )
                _build_simple_pdf_page(pdf, "Laporan Analisis Risiko Konten Radikal", lines)

    buffer.seek(0)
    return buffer.getvalue()


def create_pdf_report(
    dataset_name: str,
    df_all: pd.DataFrame,
    account_summary: pd.DataFrame,
    edge_rows: pd.DataFrame,
    strategic_recommendations: List[str],
) -> bytes:
    if not HAS_REPORTLAB:
        return create_basic_pdf_report(
            dataset_name=dataset_name,
            df_all=df_all,
            account_summary=account_summary,
            edge_rows=edge_rows,
            strategic_recommendations=strategic_recommendations,
        )

    priority_full, account_full, edge_full = build_report_sections(df_all, account_summary, edge_rows)
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=1.3 * cm,
        rightMargin=1.3 * cm,
        topMargin=1.1 * cm,
        bottomMargin=1.1 * cm,
    )
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="BodySmall", fontSize=8.5, leading=11))
    styles.add(ParagraphStyle(name="SectionTitleCustom", parent=styles["Heading2"], textColor=colors.HexColor("#0f172a")))

    story = []
    story.append(Paragraph("Laporan Analisis Risiko Konten Radikal", styles["Title"]))
    story.append(Spacer(1, 0.2 * cm))
    story.append(Paragraph(f"Dataset: {dataset_name}", styles["BodyText"]))
    story.append(Paragraph(f"Tanggal analisis: {datetime.now().strftime('%d-%m-%Y %H:%M')}", styles["BodyText"]))
    story.append(Spacer(1, 0.35 * cm))

    total_posts = len(df_all)
    total_users = df_all["user_id"].nunique()
    kritis = int((df_all["risk_level"] == "Kritis").sum())
    tinggi = int((df_all["risk_level"] == "Tinggi").sum())
    prioritas = int((df_all["priority_score"] >= 75).sum())

    summary_data = [
        ["Metrik", "Nilai"],
        ["Total posting", f"{total_posts:,}"],
        ["Akun unik", f"{total_users:,}"],
        ["Risiko kritis", f"{kritis:,}"],
        ["Risiko tinggi", f"{tinggi:,}"],
        ["Prioritas investigasi", f"{prioritas:,}"],
        ["Lampiran konten prioritas", f"{len(priority_full):,}"],
        ["Lampiran akun", f"{len(account_full):,}"],
        ["Lampiran relasi jaringan", f"{len(edge_full):,}"],
    ]
    summary_table = Table(summary_data, colWidths=[7 * cm, 5 * cm])
    add_table_style(summary_table, colors.HexColor("#0f172a"), colors.HexColor("#f8fafc"))
    story.append(Paragraph("Ringkasan Eksekutif", styles["SectionTitleCustom"]))
    story.append(summary_table)
    story.append(Spacer(1, 0.25 * cm))

    story.append(Paragraph("Temuan Strategis", styles["SectionTitleCustom"]))
    for rec in strategic_recommendations[:8]:
        story.append(Paragraph(f"• {rec}", styles["BodySmall"]))
        story.append(Spacer(1, 0.06 * cm))
    story.append(Spacer(1, 0.18 * cm))

    priority_rows = []
    for _, row in priority_full.iterrows():
        priority_rows.append([
            shorten(str(row["nama"]), width=18, placeholder="..."),
            f"{row['final_risk_score']:.1f}",
            f"{row['priority_score']:.1f}",
            str(row["risk_level"]),
            shorten(str(row["alasan_deteksi"]), width=46, placeholder="..."),
            shorten(str(row["saran_tindak_lanjut"]), width=44, placeholder="..."),
        ])
    append_reportlab_paginated_table(
        story, styles, "Lampiran A - Konten Prioritas Lengkap",
        ["Akun", "Risk %", "Priority %", "Level", "Deteksi", "Tindak Lanjut"],
        priority_rows,
        [2.6 * cm, 1.7 * cm, 2.0 * cm, 1.8 * cm, 4.8 * cm, 4.8 * cm],
        colors.HexColor("#7f1d1d"), colors.HexColor("#fff7f7"), rows_per_page=18
    )

    account_rows = []
    for _, row in account_full.iterrows():
        account_rows.append([
            shorten(str(row["nama"]), width=20, placeholder="..."),
            str(row["user_id"]),
            int(row["total_posts"]),
            int(row["high_risk_posts"]),
            f"{row['avg_risk']:.1f}",
            int(row["priority_posts"]),
            shorten(str(row.get("dominant_narrative", "-")), width=18, placeholder="..."),
        ])
    if priority_rows and account_rows:
        story.append(PageBreak())
    append_reportlab_paginated_table(
        story, styles, "Lampiran B - Ringkasan Akun Lengkap",
        ["Akun", "UID", "Post Total", "Post Risiko", "Avg Risk", "Priority", "Narasi Dominan"],
        account_rows,
        [2.7 * cm, 2.2 * cm, 1.7 * cm, 1.9 * cm, 1.8 * cm, 1.6 * cm, 4.4 * cm],
        colors.HexColor("#0f172a"), colors.HexColor("#f8fafc"), rows_per_page=20
    )

    edge_rows_data = []
    for _, row in edge_full.iterrows():
        edge_rows_data.append([
            shorten(str(row["akun_1"]), width=16, placeholder="..."),
            shorten(str(row["akun_2"]), width=16, placeholder="..."),
            f"{row['similarity']:.2f}",
            str(row["relation"]),
            int(row.get("pair_count", 0)),
            shorten(str(row.get("shared_terms", "-")), width=26, placeholder="..."),
        ])
    if (priority_rows or account_rows) and edge_rows_data:
        story.append(PageBreak())
    append_reportlab_paginated_table(
        story, styles, "Lampiran C - Relasi Jaringan Lengkap",
        ["Akun 1", "Akun 2", "Similarity", "Relasi", "Pairs", "Shared Terms"],
        edge_rows_data,
        [3.0 * cm, 3.0 * cm, 1.8 * cm, 2.2 * cm, 1.4 * cm, 5.2 * cm],
        colors.HexColor("#0f172a"), colors.HexColor("#f8fafc"), rows_per_page=22
    )

    doc.build(story)
    buffer.seek(0)
    return buffer.getvalue()


def _pdf_render_text_page(pdf: PdfPages, title: str, subtitle: str | None = None, bullets: List[str] | None = None):
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")

    fig.text(0.06, 0.965, title, fontsize=20, fontweight="bold", ha="left", va="top", color="#0f172a")
    y = 0.92
    if subtitle:
        for line in wrap(str(subtitle), width=95):
            fig.text(0.06, y, line, fontsize=10.8, ha="left", va="top", color="#334155")
            y -= 0.022
        y -= 0.012

    for bullet in bullets or []:
        wrapped = wrap(str(bullet), width=96)
        if not wrapped:
            y -= 0.015
            continue
        fig.text(0.07, y, f"• {wrapped[0]}", fontsize=10.5, ha="left", va="top", color="#111827")
        y -= 0.022
        for sub in wrapped[1:]:
            fig.text(0.092, y, sub, fontsize=10.2, ha="left", va="top", color="#1f2937")
            y -= 0.020
        y -= 0.006
        if y < 0.08:
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)
            fig = plt.figure(figsize=(8.27, 11.69))
            fig.patch.set_facecolor("white")
            ax = fig.add_axes([0, 0, 1, 1])
            ax.axis("off")
            fig.text(0.06, 0.965, title + " (lanjutan)", fontsize=20, fontweight="bold", ha="left", va="top", color="#0f172a")
            y = 0.92
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def _pdf_save_fig(pdf: PdfPages, fig):
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def _pdf_make_wordcloud_figure(series: pd.Series, title: str):
    fig = plt.figure(figsize=(11.69, 8.27))
    fig.patch.set_facecolor("white")
    ax = fig.add_subplot(111)
    txt = " ".join(series.dropna().astype(str).tolist())
    if not txt.strip():
        ax.axis("off")
        ax.text(0.5, 0.5, "Tidak ada teks yang dapat divisualisasikan.", ha="center", va="center", fontsize=14, color="#334155")
        ax.set_title(title, fontsize=18, fontweight="bold", color="#0f172a")
        return fig

    wc = WordCloud(
        width=1400,
        height=800,
        background_color="white",
        stopwords=STOPWORDS_WORDCLOUD,
        collocations=False,
    ).generate(txt)
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    ax.set_title(title, fontsize=18, fontweight="bold", color="#0f172a")
    return fig


def _pdf_add_dataframe_table_pages(
    pdf: PdfPages,
    df_source: pd.DataFrame,
    title: str,
    column_map: Dict[str, str],
    rows_per_page: int = 18,
    landscape: bool = True,
    width_map: Dict[str, int] | None = None,
):
    if df_source is None or df_source.empty:
        _pdf_render_text_page(pdf, title, bullets=["Tidak ada data untuk bagian ini."])
        return

    disp = df_source[list(column_map.keys())].copy().rename(columns=column_map)
    width_map = width_map or {}
    for col in disp.columns:
        max_w = width_map.get(col, 26)
        disp[col] = disp[col].apply(lambda x: shorten(str(x), width=max_w, placeholder="..."))

    total_pages = (len(disp) + rows_per_page - 1) // rows_per_page
    for idx, start in enumerate(range(0, len(disp), rows_per_page), start=1):
        chunk = disp.iloc[start:start + rows_per_page]
        fig = plt.figure(figsize=(11.69, 8.27) if landscape else (8.27, 11.69))
        fig.patch.set_facecolor("white")
        ax = fig.add_subplot(111)
        ax.axis("off")
        ax.set_title(f"{title} ({idx}/{total_pages})", fontsize=18, fontweight="bold", color="#0f172a", loc="left", pad=14)
        table = ax.table(
            cellText=chunk.values,
            colLabels=chunk.columns,
            cellLoc="left",
            colLoc="left",
            loc="upper center",
            bbox=[0.0, 0.01, 1.0, 0.93],
        )
        table.auto_set_font_size(False)
        table.set_fontsize(7.7)
        table.scale(1, 1.35)
        for (r, c), cell in table.get_celld().items():
            cell.set_edgecolor("#cbd5e1")
            cell.set_linewidth(0.5)
            if r == 0:
                cell.set_facecolor("#0f172a")
                cell.get_text().set_color("white")
                cell.get_text().set_fontweight("bold")
            else:
                cell.set_facecolor("#f8fafc")
                cell.get_text().set_color("#111827")
        _pdf_save_fig(pdf, fig)


def create_visual_pdf_report(
    dataset_name: str,
    df_all: pd.DataFrame,
    account_summary: pd.DataFrame,
    edge_rows: pd.DataFrame,
    strategic_recommendations: List[str],
    G: nx.Graph | None,
    account_clusters: Dict[str, int],
    cluster_info: Dict[int, Dict[str, str]],
    risk_threshold: float,
    priority_threshold: float,
    sim_threshold: float,
    node_size_base: int,
    include_appendices: bool = True,
) -> bytes:
    buffer = io.BytesIO()
    priority_full, account_full, edge_full = build_report_sections(df_all, account_summary, edge_rows)

    total_posts = len(df_all)
    total_users = df_all["user_id"].nunique()
    kritis = int((df_all["risk_level"] == "Kritis").sum())
    tinggi = int((df_all["risk_level"] == "Tinggi").sum())
    prioritas = int((df_all["priority_score"] >= priority_threshold).sum())
    n_anomali = int((df_all["anomali_flag"] == "Anomali").sum())

    with PdfPages(buffer) as pdf:
        info = pdf.infodict()
        info["Title"] = "Laporan Analisis Risiko Konten Radikal"
        info["Author"] = "ChatGPT"
        info["Subject"] = "Laporan visual lengkap dari dashboard analisis risiko konten radikal"

        # Cover / executive summary
        summary_bullets = [
            f"Dataset: {dataset_name}",
            f"Tanggal analisis: {datetime.now().strftime('%d-%m-%Y %H:%M')}",
            f"Total posting: {total_posts:,} | Akun unik: {total_users:,} | Post anomali: {n_anomali:,}",
            f"Risiko kritis: {kritis:,} | Risiko tinggi: {tinggi:,} | Prioritas investigasi: {prioritas:,}",
            f"Threshold risiko final: {risk_threshold:.0f}% | Threshold prioritas: {priority_threshold:.0f}% | Threshold similarity SNA: {sim_threshold:.2f}",
            "Laporan ini menyatukan isi dashboard ke dalam bentuk dokumen: ringkasan, grafik analitik, wordcloud, distribusi skor hybrid, jaringan narasi, dan lampiran tabel lengkap.",
        ]
        summary_bullets.extend(str(x) for x in strategic_recommendations[:8])
        _pdf_render_text_page(
            pdf,
            "Laporan Analisis Risiko Konten Radikal",
            subtitle="Dokumen ini dirancang sebagai versi laporan dari dashboard sehingga pengguna dapat langsung mengunduh hasil analisis lengkap beserta visual utamanya.",
            bullets=summary_bullets,
        )

        # Dashboard visuals page
        fig, axes = plt.subplots(2, 2, figsize=(11.69, 8.27))
        fig.patch.set_facecolor("white")
        fig.suptitle("Ringkasan Dashboard", fontsize=20, fontweight="bold", color="#0f172a")

        comp_means = pd.Series({
            "Rule": df_all["rule_score"].mean(),
            "IndoBERT": df_all["indobert_score"].mean(),
            "Semantic": df_all["semantic_score"].mean(),
            "Final": df_all["final_risk_score"].mean(),
        })
        axes[0, 0].bar(comp_means.index, comp_means.values, color=["#ef4444", "#3b82f6", "#f59e0b", "#7c3aed"])
        axes[0, 0].set_title("Rata-rata Komponen Risiko")
        axes[0, 0].set_ylim(0, 100)
        axes[0, 0].grid(axis="y", alpha=0.2)

        risk_counts = df_all["risk_level"].value_counts()
        if not risk_counts.empty:
            colors_r = ["#991b1b", "#dc2626", "#f59e0b", "#22c55e"][:len(risk_counts)]
            axes[0, 1].pie(risk_counts.values, labels=risk_counts.index, autopct="%1.1f%%", colors=colors_r, startangle=90)
        axes[0, 1].set_title("Distribusi Level Risiko")

        top_accounts = account_full.head(10).sort_values("avg_risk")
        if not top_accounts.empty:
            axes[1, 0].barh(top_accounts["nama"], top_accounts["avg_risk"], color="#ef4444")
            axes[1, 0].set_title("Top Akun Berdasarkan Avg Risk")
            axes[1, 0].set_xlabel("Avg Risk Score")
        else:
            axes[1, 0].text(0.5, 0.5, "Tidak ada data akun", ha="center", va="center")
            axes[1, 0].set_title("Top Akun Berdasarkan Avg Risk")

        cat_counts = df_all["dominant_rule_category"].fillna("Tidak ada").value_counts().head(8)
        axes[1, 1].bar(cat_counts.index, cat_counts.values, color="#3b82f6")
        axes[1, 1].set_title("Kategori Lexicon Dominan")
        axes[1, 1].tick_params(axis="x", rotation=30)
        axes[1, 1].grid(axis="y", alpha=0.2)
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        _pdf_save_fig(pdf, fig)

        # Narrative and context page
        fig, axes = plt.subplots(2, 2, figsize=(11.69, 8.27))
        fig.patch.set_facecolor("white")
        fig.suptitle("Analisis Narasi dan False Positive Control", fontsize=20, fontweight="bold", color="#0f172a")

        context_counts = pd.Series({
            "Kontra/Edukatif": int((df_all["anti_hit_count"] > 0).sum()),
            "Pemberitaan": int((df_all["reporting_hit_count"] > 0).sum()),
            "Tanpa Context": int(((df_all["anti_hit_count"] == 0) & (df_all["reporting_hit_count"] == 0)).sum()),
        })
        axes[0, 0].pie(context_counts.values, labels=context_counts.index, autopct="%1.1f%%", colors=["#22c55e", "#38bdf8", "#94a3b8"], startangle=90)
        axes[0, 0].set_title("Konteks yang Menekan False Positive")

        semantic_counts = df_all["semantic_label"].fillna("Tidak terdefinisi").value_counts().head(8)
        axes[0, 1].bar(semantic_counts.index, semantic_counts.values, color="#f59e0b")
        axes[0, 1].set_title("Narasi Semantik Dominan")
        axes[0, 1].tick_params(axis="x", rotation=30)
        axes[0, 1].grid(axis="y", alpha=0.2)

        sent_counts = df_all["llm_sentiment_label"].fillna("none").value_counts()
        axes[1, 0].bar(sent_counts.index, sent_counts.values, color=["#ef4444", "#38bdf8", "#22c55e", "#94a3b8"][:len(sent_counts)])
        axes[1, 0].set_title("Distribusi Label IndoBERT")
        axes[1, 0].grid(axis="y", alpha=0.2)

        prio_counts = df_all["priority_level"].fillna("-").value_counts()
        axes[1, 1].bar(prio_counts.index, prio_counts.values, color="#7c3aed")
        axes[1, 1].set_title("Distribusi Priority Level")
        axes[1, 1].grid(axis="y", alpha=0.2)
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        _pdf_save_fig(pdf, fig)

        # Wordcloud pages
        _pdf_save_fig(pdf, _pdf_make_wordcloud_figure(df_all["clean_text"], "WordCloud - Seluruh Postingan"))
        high_risk_subset = df_all[df_all["final_risk_score"] >= risk_threshold]
        _pdf_save_fig(pdf, _pdf_make_wordcloud_figure(high_risk_subset["clean_text"], "WordCloud - Postingan Risiko Tinggi"))

        # Priority and hybrid analysis page
        fig, axes = plt.subplots(2, 2, figsize=(11.69, 8.27))
        fig.patch.set_facecolor("white")
        fig.suptitle("Prioritas Risiko dan Skor Hybrid", fontsize=20, fontweight="bold", color="#0f172a")

        scatter = axes[0, 0].scatter(
            df_all["total_engagement"],
            df_all["final_risk_score"],
            c=df_all["priority_score"],
            cmap="Reds",
            alpha=0.75,
            s=28,
        )
        axes[0, 0].set_title("Risk Score vs Engagement")
        axes[0, 0].set_xlabel("Total Engagement")
        axes[0, 0].set_ylabel("Final Risk Score (%)")
        fig.colorbar(scatter, ax=axes[0, 0], fraction=0.046, pad=0.04, label="Priority Score")

        axes[0, 1].hist(df_all["priority_score"], bins=20, color="#7c3aed", alpha=0.85)
        axes[0, 1].axvline(priority_threshold, color="#ef4444", linestyle="--", linewidth=1.5)
        axes[0, 1].set_title("Distribusi Priority Score")
        axes[0, 1].set_xlabel("Priority Score (%)")
        axes[0, 1].set_ylabel("Jumlah Postingan")

        box_data = [df_all["rule_score"], df_all["indobert_score"], df_all["semantic_score"], df_all["final_risk_score"]]
        axes[1, 0].boxplot(box_data, labels=["Rule", "IndoBERT", "Semantic", "Final"], patch_artist=True)
        axes[1, 0].set_title("Sebaran Empat Komponen Skor")
        axes[1, 0].set_ylim(0, 100)
        axes[1, 0].grid(axis="y", alpha=0.2)

        relation_counts = edge_full["relation"].value_counts() if not edge_full.empty else pd.Series(dtype=int)
        if not relation_counts.empty:
            axes[1, 1].bar(relation_counts.index, relation_counts.values, color="#38bdf8")
            axes[1, 1].set_title("Distribusi Kekuatan Relasi Edge")
            axes[1, 1].grid(axis="y", alpha=0.2)
        else:
            axes[1, 1].axis("off")
            axes[1, 1].text(0.5, 0.5, "Belum ada edge pada threshold saat ini.", ha="center", va="center", fontsize=12, color="#334155")
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        _pdf_save_fig(pdf, fig)

        # SNA page
        fig = plt.figure(figsize=(11.69, 8.27))
        fig.patch.set_facecolor("white")
        ax = fig.add_subplot(111)
        ax.set_title("Peta Jaringan Narasi (SNA)", fontsize=20, fontweight="bold", color="#0f172a")
        ax.axis("off")
        if G is None or G.number_of_nodes() == 0:
            ax.text(0.5, 0.5, "Belum cukup data untuk membentuk jaringan narasi pada threshold saat ini.", ha="center", va="center", fontsize=13, color="#334155")
        else:
            pos = nx.spring_layout(G, seed=42, k=0.65)
            edge_weights = [0.8 + 2.2 * float(G[u][v].get("weight", 0)) for u, v in G.edges()]
            nx.draw_networkx_edges(G, pos, ax=ax, width=edge_weights, edge_color="#94a3b8", alpha=0.7)

            for cid, info_map in cluster_info.items():
                nodes = [n for n in G.nodes() if int(G.nodes[n].get("cluster_id", account_clusters.get(n, 0))) == cid]
                if not nodes:
                    continue
                sizes = [node_size_base + np.sqrt(max(G.nodes[n].get("total_posts", 1), 1)) * 45 for n in nodes]
                nx.draw_networkx_nodes(
                    G,
                    pos,
                    nodelist=nodes,
                    node_color=info_map["color"],
                    node_size=sizes,
                    alpha=0.9,
                    linewidths=1,
                    edgecolors="#111827",
                    ax=ax,
                    label=info_map["label"],
                )
            top_label_nodes = [uid for uid, _ in sorted(G.degree, key=lambda x: x[1], reverse=True)[:15]]
            labels = {uid: G.nodes[uid].get("label", uid) for uid in top_label_nodes}
            nx.draw_networkx_labels(G, pos, labels=labels, font_size=8.5, font_color="#111827", ax=ax)
            ax.legend(loc="upper right", frameon=False)
            note = (
                f"Node size merepresentasikan total posting akun. Warna node mengikuti narasi dominan akun. Edge pada halaman visual sudah disederhanakan untuk keterbacaan, tetapi lampiran full report tetap menyimpan relasi lengkap pada threshold {sim_threshold:.2f}."
            )
            fig.text(0.05, 0.04, note, fontsize=10, color="#334155")
        _pdf_save_fig(pdf, fig)

        # Recommendations page
        account_bullets = []
        for _, row in account_full.head(8).iterrows():
            account_bullets.append(
                f"{row['nama']} ({row['user_id']}) | avg_risk={row['avg_risk']:.1f}% | total_post={int(row['total_posts'])} | priority_post={int(row['priority_posts'])}"
            )
        _pdf_render_text_page(
            pdf,
            "Rekomendasi Strategis dan Akun Prioritas",
            subtitle="Bagian ini menerjemahkan hasil skor dan jaringan ke dalam tindak lanjut yang lebih operasional dan strategis.",
            bullets=strategic_recommendations[:10] + ["Akun prioritas:"] + account_bullets,
        )

        # Full appendices
        if include_appendices:
            priority_export = priority_full.copy()
            priority_export["final_risk_score"] = priority_export["final_risk_score"].map(lambda x: f"{x:.1f}")
            priority_export["priority_score"] = priority_export["priority_score"].map(lambda x: f"{x:.1f}")
            _pdf_add_dataframe_table_pages(
                pdf,
                priority_export,
                "Lampiran A - Konten Prioritas Lengkap",
                {
                    "nama": "Akun",
                    "user_id": "UID",
                    "final_risk_score": "Risk %",
                    "priority_score": "Priority %",
                    "risk_level": "Level",
                    "dominant_rule_category": "Narasi",
                    "alasan_deteksi": "Deteksi",
                    "saran_tindak_lanjut": "Tindak Lanjut",
                },
                rows_per_page=14,
                landscape=True,
                width_map={"Deteksi": 44, "Tindak Lanjut": 44, "UID": 14, "Akun": 18, "Narasi": 18},
            )

            account_export = account_full.copy()
            account_export["avg_risk"] = account_export["avg_risk"].map(lambda x: f"{x:.1f}")
            account_export["max_risk"] = account_export["max_risk"].map(lambda x: f"{x:.1f}")
            _pdf_add_dataframe_table_pages(
                pdf,
                account_export,
                "Lampiran B - Ringkasan Akun Lengkap",
                {
                    "nama": "Akun",
                    "user_id": "UID",
                    "total_posts": "Total Post",
                    "high_risk_posts": "Post Risiko",
                    "priority_posts": "Priority Post",
                    "avg_risk": "Avg Risk",
                    "max_risk": "Max Risk",
                    "total_engagement": "Total Engagement",
                },
                rows_per_page=18,
                landscape=True,
                width_map={"Akun": 18, "UID": 14, "Total Engagement": 18},
            )

            edge_export = edge_full.copy()
            if not edge_export.empty:
                edge_export["similarity"] = edge_export["similarity"].map(lambda x: f"{x:.2f}")
                edge_export["mean_similarity"] = edge_export["mean_similarity"].map(lambda x: f"{x:.2f}")
            _pdf_add_dataframe_table_pages(
                pdf,
                edge_export,
                "Lampiran C - Relasi Jaringan Lengkap",
                {
                    "akun_1": "Akun 1",
                    "akun_2": "Akun 2",
                    "similarity": "Max Sim",
                    "mean_similarity": "Mean Sim",
                    "relation": "Relasi",
                    "pair_count": "Pairs",
                    "shared_terms": "Shared Terms",
                },
                rows_per_page=18,
                landscape=True,
                width_map={"Akun 1": 18, "Akun 2": 18, "Shared Terms": 36},
            )

    buffer.seek(0)
    return buffer.getvalue()


def create_executive_summary_pdf_report(
    dataset_name: str,
    df_all: pd.DataFrame,
    account_summary: pd.DataFrame,
    edge_rows: pd.DataFrame,
    strategic_recommendations: List[str],
    G: nx.Graph | None,
    account_clusters: Dict[str, int],
    cluster_info: Dict[int, Dict[str, str]],
    risk_threshold: float,
    priority_threshold: float,
    sim_threshold: float,
    node_size_base: int,
) -> bytes:
    return create_visual_pdf_report(
        dataset_name=dataset_name,
        df_all=df_all,
        account_summary=account_summary,
        edge_rows=edge_rows,
        strategic_recommendations=strategic_recommendations,
        G=G,
        account_clusters=account_clusters,
        cluster_info=cluster_info,
        risk_threshold=risk_threshold,
        priority_threshold=priority_threshold,
        sim_threshold=sim_threshold,
        node_size_base=node_size_base,
        include_appendices=False,
    )


# ============================================================
# SIDEBAR / CONTROL PANEL
# ============================================================
st.sidebar.markdown("## Control Panel")
with st.sidebar:
    st.markdown("### Sistem")
    tokenizer_indobert, model_indobert, id2label_indobert = load_indobert_model()
    embedding_model = load_embedding_model()

    if tokenizer_indobert is not None:
        st.markdown('<span class="status-pill status-ok">IndoBERT Active</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="status-pill status-danger">IndoBERT Inactive</span>', unsafe_allow_html=True)

    if embedding_model is not None:
        st.markdown('<span class="status-pill status-ok">MiniLM Active</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="status-pill status-warn">MiniLM Fallback TF-IDF</span>', unsafe_allow_html=True)

    st.caption("Skor risiko utama dibangun dari rule-based, IndoBERT, dan MiniLM/TF-IDF semantic similarity.")
    st.markdown("---")

    uploaded = st.file_uploader(
        "Upload dataset CSV",
        type=["csv"],
        help="Format umum: Fb Name, UID, Follower, Post ID, Konten, Jmh Like, Jmh Comment, Jmh Share",
    )

    st.markdown("### Parameter Analisis")
    sim_threshold = st.slider("Ambang cosine similarity", 0.10, 0.80, 0.35, 0.01)
    node_size_base = st.slider("Ukuran dasar node", 10, 60, 22, 1)
    risk_threshold = st.slider("Threshold risiko final (%)", 40, 90, 65, 1)
    priority_threshold = st.slider("Threshold prioritas investigasi (%)", 50, 95, 75, 1)
    anomaly_contamination = st.slider("Proporsi anomali engagement", 0.05, 0.25, 0.12, 0.01)
    max_edges_per_node = st.slider("Maks edge visual per akun", 1, 6, 3, 1)
    min_pair_count_visual = st.slider("Min pasangan post per edge", 1, 4, 1, 1)
    label_top_n = st.slider("Jumlah label node yang ditampilkan", 6, 25, 14, 1)

    st.markdown("### Format Laporan")
    report_mode = st.radio(
        "Pilih jenis PDF",
        ["Full Report", "Executive Summary"],
        index=0,
        help="Full Report memuat visual + lampiran tabel lengkap. Executive Summary memuat ringkasan visual inti tanpa lampiran tabel panjang.",
    )

if not uploaded:
    render_front_header(
        indobert_active=tokenizer_indobert is not None,
        embedding_active=embedding_model is not None,
        semantic_source_label="MiniLM embeddings" if embedding_model is not None else "MiniLM / TF-IDF fallback",
    )
    section_intro(
        "Unggah dataset untuk memulai analisis",
        "Aplikasi akan membangun skor hybrid rule-based + IndoBERT + MiniLM, menekan false positive melalui konteks kontra/pemberitaan, serta menghasilkan PDF report.",
    )
    render_landing_cards()
    st.stop()


df = load_csv_safe(uploaded)
if df is None:
    st.stop()

has_canonical_account = df["canonical_account_id"].astype(str).str.strip().ne("").any() if "canonical_account_id" in df.columns else False
with st.sidebar:
    st.markdown("### Analisis Akun")
    account_identity_mode = st.radio(
        "Identitas akun untuk ringkasan & SNA",
        ["UID Asli", "Canonical Entity"] if has_canonical_account else ["UID Asli"],
        index=0,
        help="Gunakan UID asli untuk menjaga integritas data. Gunakan Canonical Entity bila dataset sudah memiliki pemetaan alias/canonical_account_id yang tervalidasi.",
    )
    st.caption("Mode ini mempengaruhi ringkasan akun, SNA, dan briefing operasional.")

use_canonical_entity = has_canonical_account and account_identity_mode == "Canonical Entity"
df = prepare_entity_columns(df, use_canonical=use_canonical_entity)

# ============================================================
# PREPROCESSING & FEATURE ENGINEERING
# ============================================================
df["clean_text"] = df["isi_postingan"].apply(preprocess_text)
df["total_engagement"] = df["jumlah_like"] + df["jumlah_komentar"] + df["jumlah_share"]
df["sentimen_rule"] = df["isi_postingan"].apply(detect_sentiment_rule)

# Rule-based signals
rule_signal_rows = []
rule_reasons = []
rule_scores = []
for text in df["isi_postingan"].tolist():
    signals = extract_rule_signals(text)
    score, reason = compute_rule_score(signals)
    rule_signal_rows.append(signals)
    rule_scores.append(score)
    rule_reasons.append(reason)

rule_df = pd.DataFrame([
    {
        "lexicon_hit_count": s["lexicon_hit_count"],
        "category_hit_count": s["category_hit_count"],
        "anti_hit_count": s["anti_hit_count"],
        "reporting_hit_count": s["reporting_hit_count"],
        "quote_hit_count": s["quote_hit_count"],
        "negation_hit_count": s["negation_hit_count"],
        "call_hit_count": s["call_hit_count"],
        "praise_hit_count": s["praise_hit_count"],
        "strong_hit_count": s["strong_hit_count"],
        "weak_hit_count": s["weak_hit_count"],
        "dominant_rule_category": s["dominant_rule_category"],
        "lexicon_hits_str": ", ".join(s["lexicon_hits"][:8]),
        "anti_hits_str": ", ".join(s["anti_hits"][:5]),
        "reporting_hits_str": ", ".join(s["reporting_hits"][:5]),
        "quote_hits_str": ", ".join(s["quote_hits"][:4]),
        "negation_hits_str": ", ".join(s["negation_hits"][:4]),
    }
    for s in rule_signal_rows
])

for col in rule_df.columns:
    df[col] = rule_df[col]

df["rule_score"] = rule_scores
df["rule_reason"] = rule_reasons
df["indikator_radikal_rule"] = (df["rule_score"] >= 55).astype(int)

# TF-IDF for fallback and keyword extraction
STOPWORDS_TFIDF = list(stopwords_id_manual)

tfidf = TfidfVectorizer(max_features=2500, ngram_range=(1, 2), stop_words=STOPWORDS_TFIDF)
X_tfidf = tfidf.fit_transform(df["clean_text"])

# IndoBERT sentiment probabilities
llm_result = indo_sentiment_predict(df["clean_text"].tolist(), tokenizer_indobert, model_indobert, id2label_indobert)
df["llm_sentiment_label"] = llm_result["label"]
df["llm_sentiment_score"] = llm_result["score"]
df["negative_prob"] = llm_result["negative_prob"]
df["neutral_prob"] = llm_result["neutral_prob"]
df["positive_prob"] = llm_result["positive_prob"]

# Semantic score via MiniLM or fallback
semantic_result = compute_semantic_scores(
    df["clean_text"].tolist(),
    embedding_model,
    tfidf,
    X_tfidf,
)
df["semantic_score"] = semantic_result["semantic_score"]
df["semantic_similarity"] = semantic_result["semantic_similarity"]
df["semantic_anti_score"] = semantic_result["semantic_anti_score"]
df["semantic_margin"] = semantic_result["semantic_margin"]
df["semantic_label"] = semantic_result["semantic_label"]
feature_matrix_sna = semantic_result["feature_matrix"]
sna_source = semantic_result["semantic_source"]

# IndoBERT-based risk interpretation
indobert_scores = []
for _, row in df.iterrows():
    score = 100 * (0.82 * row["negative_prob"] + 0.40 * row["neutral_prob"] + 0.12 * row["positive_prob"])
    if row["praise_hit_count"] > 0 or row["call_hit_count"] > 0:
        score += row["positive_prob"] * 18
    if row["anti_hit_count"] > 0 and row["call_hit_count"] == 0 and row["praise_hit_count"] == 0:
        score -= 10
    if row["reporting_hit_count"] > 0 and row["call_hit_count"] == 0 and row["praise_hit_count"] == 0:
        score -= 8
    if row["quote_hit_count"] > 0 and row["call_hit_count"] == 0 and row["praise_hit_count"] == 0:
        score -= 6
    indobert_scores.append(clamp(score))

df["indobert_score"] = indobert_scores

# Final hybrid risk
final_scores = []
for _, row in df.iterrows():
    score = 0.48 * row["rule_score"] + 0.26 * row["indobert_score"] + 0.26 * row["semantic_score"]
    if row["call_hit_count"] > 0 and row["semantic_label"] in ["Ajakan Kekerasan", "Rekrutmen / Baiat"]:
        score += 8
    if row["praise_hit_count"] > 0 and row["semantic_label"] == "Glorifikasi Martir":
        score += 5
    if row["strong_hit_count"] >= 2:
        score += 5
    if row["semantic_margin"] >= 20:
        score += 3

    suppression_context = row["anti_hit_count"] + row["reporting_hit_count"] + row["quote_hit_count"] + row["negation_hit_count"]
    if suppression_context > 0 and row["call_hit_count"] == 0 and row["praise_hit_count"] == 0 and row["strong_hit_count"] == 0:
        score -= min(6 + suppression_context * 2, 16)
    if row["anti_hit_count"] > 0 and row["semantic_anti_score"] >= 35 and row["semantic_margin"] < 12 and row["call_hit_count"] == 0:
        score = min(score, 38)
    if row["reporting_hit_count"] > 0 and row["semantic_margin"] < 10 and row["call_hit_count"] == 0 and row["praise_hit_count"] == 0:
        score = min(score, 44)
    if row["quote_hit_count"] > 0 and row["semantic_margin"] < 12 and row["call_hit_count"] == 0 and row["praise_hit_count"] == 0:
        score = min(score, 46)
    if row["negation_hit_count"] > 0 and row["semantic_margin"] < 12 and row["call_hit_count"] == 0:
        score = min(score, 42)

    final_scores.append(clamp(score))

df["final_risk_score"] = final_scores
df["risk_level"] = df["final_risk_score"].apply(assign_risk_level)
df["indikator_radikal_final"] = (df["final_risk_score"] >= risk_threshold).astype(int)

# Anomaly on engagement
iso = IsolationForest(contamination=anomaly_contamination, random_state=42)
try:
    df["anomali_numeric"] = iso.fit_predict(df[["total_engagement"]])
    df["anomali_flag"] = df["anomali_numeric"].map({1: "Normal", -1: "Anomali"})
except Exception as e:
    st.warning(f"Anomaly detection gagal: {e}")
    df["anomali_numeric"] = 1
    df["anomali_flag"] = "Unknown"

# Priority score adds engagement and anomaly lift
engagement_pct = df["total_engagement"].rank(pct=True).fillna(0)
df["engagement_percentile"] = engagement_pct
df["priority_score"] = df["final_risk_score"] + (df["anomali_flag"].eq("Anomali") * 10) + df["engagement_percentile"] * 8
df["priority_score"] = df["priority_score"].clip(0, 100)
df["priority_level"] = df["priority_score"].apply(assign_priority_level)
df["prioritas_flag"] = (df["priority_score"] >= priority_threshold).astype(int)

df["alasan_deteksi"] = df.apply(build_detection_reason, axis=1)
df["saran_tindak_lanjut"] = df.apply(generate_recommendation_for_post, axis=1)

# User/account summaries
account_narrative_profiles = build_account_narrative_profiles(df, id_col="entity_id", name_col="entity_name", label_col="entity_label")
for uid, profile in account_narrative_profiles.items():
    mask = df["entity_id"].astype(str) == str(uid)
    df.loc[mask, "account_dominant_narrative"] = profile.get("dominant_narrative", "Tidak terdefinisi")
    df.loc[mask, "account_narrative_mix"] = profile.get("narrative_mix", "-")
    df.loc[mask, "account_narrative_diversity"] = profile.get("narrative_diversity", 0)
    df.loc[mask, "account_entity_label"] = profile.get("entity_label", str(uid))
    df.loc[mask, "account_source_uid_count"] = profile.get("source_uid_count", 1)
    df.loc[mask, "account_source_uid_list"] = profile.get("source_uid_list", str(uid))

account_summary = (
    df.groupby(["entity_id", "entity_name"], as_index=False)
    .agg(
        total_posts=("post_id", "count"),
        high_risk_posts=("indikator_radikal_final", "sum"),
        priority_posts=("prioritas_flag", "sum"),
        avg_risk=("final_risk_score", "mean"),
        max_risk=("final_risk_score", "max"),
        total_engagement=("total_engagement", "sum"),
        dominant_narrative=("account_dominant_narrative", lambda x: Counter([v for v in x if pd.notna(v)]).most_common(1)[0][0] if len([v for v in x if pd.notna(v)]) > 0 else "Tidak terdefinisi"),
        narrative_mix=("account_narrative_mix", lambda x: Counter([v for v in x if pd.notna(v)]).most_common(1)[0][0] if len([v for v in x if pd.notna(v)]) > 0 else "-"),
        narrative_diversity=("account_narrative_diversity", "max"),
        source_uid_count=("user_id", "nunique"),
        source_uid_list=("user_id", lambda x: ", ".join(sorted(set(map(str, x)))[:8])),
    )
    .rename(columns={"entity_id": "user_id", "entity_name": "nama"})
    .sort_values(["avg_risk", "high_risk_posts", "total_engagement"], ascending=False)
)

# Priority subsets
high_risk_df = df[df["final_risk_score"] >= risk_threshold].copy().sort_values(["priority_score", "final_risk_score", "total_engagement"], ascending=False)
priority_df = df[df["priority_score"] >= priority_threshold].copy().sort_values(["priority_score", "final_risk_score", "total_engagement"], ascending=False)
negative_radical_df = df[(df["negative_prob"] >= 0.50) & (df["final_risk_score"] >= risk_threshold)].copy().sort_values("priority_score", ascending=False)
borderline_review_df = df[(df["final_risk_score"].between(max(risk_threshold - 15, 40), risk_threshold - 0.01)) & ((df["anti_hit_count"] > 0) | (df["reporting_hit_count"] > 0) | (df["quote_hit_count"] > 0) | (df["negation_hit_count"] > 0))].copy().sort_values("final_risk_score", ascending=False)

# SNA prep
user_keyword_map = get_user_keyword_map(df, tfidf, top_n=8, id_col="entity_id")
df_rad = df[df["final_risk_score"] >= risk_threshold].copy()
radical_posts_map = df_rad.groupby("entity_id").size().to_dict() if not df_rad.empty else {}
total_posts_map = df.groupby("entity_id").size().to_dict()
alias_review_df = build_alias_review_table(df)

edge_rows = pd.DataFrame(columns=["akun_1", "akun_2", "similarity", "relation", "pair_count", "shared_terms"])
edge_rows_visual = pd.DataFrame(columns=["akun_1", "akun_2", "similarity", "relation", "pair_count", "shared_terms"])
G = nx.Graph()
G_visual = nx.Graph()
account_clusters = {}
cluster_info = {
    0: {"color": "#ef4444", "label": "Delegitimasi / Doktrin"},
    1: {"color": "#3b82f6", "label": "Ajakan / Demolisi"},
    2: {"color": "#facc15", "label": "Rekrutmen / Baiat"},
    3: {"color": "#a855f7", "label": "Glorifikasi Martir"},
    4: {"color": "#fb7185", "label": "Intoleransi Identitas"},
    5: {"color": "#14b8a6", "label": "Anti Moderasi / Ulama"},
    6: {"color": "#f97316", "label": "Importasi Konflik"},
}

if len(df_rad) >= 2:
    rad_idx = df_rad.index.tolist()
    feature_rad = feature_matrix_sna[rad_idx]
    df_posts_rad = df_rad[["entity_id", "entity_name", "entity_label", "clean_text", "semantic_label"]].reset_index(drop=True)
    G = build_similarity_graph(
        feature_rad,
        df_posts_rad,
        threshold=sim_threshold,
        total_posts_map=total_posts_map,
        radical_posts_map=radical_posts_map,
        user_keyword_map=user_keyword_map,
        account_profile_map=account_narrative_profiles,
        id_col="entity_id",
        name_col="entity_name",
        label_col="entity_label",
    )
    if G.number_of_nodes() > 0:
        account_clusters = {uid: int(G.nodes[uid].get("cluster_id", 0)) for uid in G.nodes()}
        G_visual = prune_graph_for_visualization(G, max_edges_per_node=max_edges_per_node, min_pair_count=min_pair_count_visual)
        edge_rows = pd.DataFrame([
            {
                "akun_1": G.nodes[u].get("label", u),
                "akun_2": G.nodes[v].get("label", v),
                "uid_1": u,
                "uid_2": v,
                "similarity": data.get("weight", 0),
                "mean_similarity": data.get("mean_weight", 0),
                "relation": data.get("relation", "-"),
                "pair_count": data.get("pair_count", 0),
                "shared_terms": data.get("shared_terms", "-"),
                "shared_narratives": data.get("shared_narratives", "-"),
            }
            for u, v, data in G.edges(data=True)
        ]).sort_values(["similarity", "pair_count"], ascending=False)
        edge_rows_visual = pd.DataFrame([
            {
                "akun_1": G_visual.nodes[u].get("label", u),
                "akun_2": G_visual.nodes[v].get("label", v),
                "uid_1": u,
                "uid_2": v,
                "similarity": data.get("weight", 0),
                "mean_similarity": data.get("mean_weight", 0),
                "relation": data.get("relation", "-"),
                "pair_count": data.get("pair_count", 0),
                "shared_terms": data.get("shared_terms", "-"),
                "shared_narratives": data.get("shared_narratives", "-"),
            }
            for u, v, data in G_visual.edges(data=True)
        ]).sort_values(["similarity", "pair_count"], ascending=False)

# Strategic recommendations and PDF report
strategic_recommendations = build_strategic_recommendations(df, account_summary, edge_rows)
operational_queue_df = build_operational_queue(priority_df if not priority_df.empty else high_risk_df)
biltus_bullets = build_biltus_bullets(df, account_summary, edge_rows, risk_threshold, priority_threshold)
dataset_name = getattr(uploaded, "name", "dataset.csv")

if report_mode == "Executive Summary":
    pdf_bytes = create_executive_summary_pdf_report(
        dataset_name,
        df,
        account_summary,
        edge_rows,
        strategic_recommendations,
        G_visual,
        account_clusters,
        cluster_info,
        risk_threshold,
        priority_threshold,
        sim_threshold,
        node_size_base,
    )
    report_download_label = "⬇️ Download Executive Summary"
    report_file_name = f"executive_summary_analisis_radikal_{datetime.now().strftime('%Y%m%d_%H%M')}.pdf"
    report_caption = "Mode ringkas untuk pimpinan: memuat halaman ringkasan, grafik utama, wordcloud, SNA, dan rekomendasi strategis tanpa lampiran tabel panjang."
else:
    pdf_bytes = create_visual_pdf_report(
        dataset_name,
        df,
        account_summary,
        edge_rows,
        strategic_recommendations,
        G_visual,
        account_clusters,
        cluster_info,
        risk_threshold,
        priority_threshold,
        sim_threshold,
        node_size_base,
        include_appendices=True,
    )
    report_download_label = "⬇️ Download Full Report"
    report_file_name = f"full_report_analisis_radikal_{datetime.now().strftime('%Y%m%d_%H%M')}.pdf"
    report_caption = "Mode lengkap: memuat seluruh halaman visual dashboard beserta lampiran tabel lengkap konten prioritas, akun, dan relasi jaringan."


# ============================================================
# HERO HEADER
# ============================================================
render_front_header(
    indobert_active=tokenizer_indobert is not None,
    embedding_active=embedding_model is not None,
    semantic_source_label=sna_source,
)

st.markdown('<div class="download-box">', unsafe_allow_html=True)
dl_col1, dl_col2 = st.columns([3.5, 1.5])
with dl_col1:
    st.markdown("**Download Laporan PDF**  ")
    st.caption(report_caption)
    st.caption(f"Format terpilih: {report_mode}")
    if not HAS_REPORTLAB:
        st.caption("Mode fallback aktif: PDF dibuat tanpa reportlab agar aplikasi tetap berjalan.")
with dl_col2:
    st.download_button(
        label=report_download_label,
        data=pdf_bytes,
        file_name=report_file_name,
        mime="application/pdf",
        use_container_width=True,
    )
st.markdown('</div>', unsafe_allow_html=True)


# ============================================================
# SUMMARY METRICS
# ============================================================
total_posts = len(df)
total_users = df["user_id"].nunique()
n_rule = int(df["indikator_radikal_rule"].sum())
n_high_risk = int((df["final_risk_score"] >= risk_threshold).sum())
n_priority = int((df["priority_score"] >= priority_threshold).sum())
n_anomaly = int((df["anomali_flag"] == "Anomali").sum())
mean_rule = float(df["rule_score"].mean())
mean_indobert = float(df["indobert_score"].mean())
mean_semantic = float(df["semantic_score"].mean())
mean_final = float(df["final_risk_score"].mean())


# ============================================================
# TABS
# ============================================================
tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
    "Dashboard",
    "Analisis Narasi",
    "Prioritas Risiko",
    "Skor Hybrid",
    "Peta Jaringan",
    "Biltus Operasional",
    "Rekomendasi",
])


# ------------------------------------------------------------
# TAB 1 — DASHBOARD
# ------------------------------------------------------------
with tab1:
    section_intro(
        "Ringkasan Eksekutif",
        "Panel ini memberi gambaran cepat mengenai volume data, hasil deteksi hybrid, komponen skor, dan akun yang paling perlu diperhatikan. Prioritas kini tidak hanya berbasis sentimen negative, tetapi berbasis persentase risiko final.",
    )

    cols = st.columns(6)
    cards = [
        ("Total Postingan", f"{total_posts:,}", "Seluruh baris data yang berhasil dimuat"),
        ("Akun Unik", f"{total_users:,}", "Jumlah user_id unik pada dataset"),
        ("Rule Trigger", f"{n_rule:,}", "Posting yang lolos ambang rule score"),
        ("High Risk", f"{n_high_risk:,}", "Posting dengan risk score final di atas threshold"),
        ("Prioritas", f"{n_priority:,}", "Posting dengan priority score investigasi"),
        ("Anomali", f"{n_anomaly:,}", "Engagement tidak wajar menurut IsolationForest"),
    ]
    for col, (label, value, desc) in zip(cols, cards):
        with col:
            metric_card(label, value, desc)

    st.caption(f"Mode identitas akun: {'Canonical Entity' if use_canonical_entity else 'UID Asli'} | Entitas multi-post: {int((account_summary['total_posts'] >= 2).sum())} | Kandidat alias display name: {len(alias_review_df)}")

    with st.expander("Ringkasan kualitas data", expanded=False):
        st.dataframe(build_data_quality_summary(df), use_container_width=True, hide_index=True)

    top_left, top_right = st.columns([1.05, 1.15], gap="large")
    with top_left:
        section_intro(
            "Komposisi Skor Rata-rata",
            "Rata-rata komponen risiko memperlihatkan kontribusi rule-based, IndoBERT, dan semantic similarity pada keseluruhan dataset."
        )
        comp_df = pd.DataFrame({
            "Komponen": ["Rule-based", "IndoBERT", "Semantik", "Final"],
            "Skor": [mean_rule, mean_indobert, mean_semantic, mean_final],
        })
        fig_comp = px.bar(
            comp_df,
            x="Komponen",
            y="Skor",
            text="Skor",
            color="Komponen",
            color_discrete_map={
                "Rule-based": "#ef4444",
                "IndoBERT": "#38bdf8",
                "Semantik": "#f59e0b",
                "Final": "#22c55e",
            },
        )
        apply_plotly_theme(fig_comp, "Rata-rata Komponen Risiko (%)")
        fig_comp.update_yaxes(range=[0, 100], title="Skor")
        st.plotly_chart(fig_comp, use_container_width=True)

    with top_right:
        section_intro(
            "Distribusi Level Risiko",
            "Distribusi ini lebih relevan untuk pengambilan keputusan karena memperlihatkan sebaran risiko akhir, bukan sekadar label sentimen."
        )
        risk_dist = df["risk_level"].value_counts().reindex(["Kritis", "Tinggi", "Sedang", "Rendah"], fill_value=0).reset_index()
        risk_dist.columns = ["Level", "Jumlah"]
        fig_risk = px.pie(
            risk_dist,
            names="Level",
            values="Jumlah",
            hole=0.55,
            color="Level",
            color_discrete_map={
                "Kritis": "#ef4444",
                "Tinggi": "#fb7185",
                "Sedang": "#f59e0b",
                "Rendah": "#22c55e",
            },
        )
        apply_plotly_theme(fig_risk, "Distribusi Level Risiko Akhir")
        fig_risk.update_traces(textposition="inside", textinfo="percent+label")
        st.plotly_chart(fig_risk, use_container_width=True)

    bottom_left, bottom_right = st.columns([1.2, 1.0], gap="large")
    with bottom_left:
        section_intro(
            "Konten Prioritas Investigasi",
            "Lima posting dengan skor prioritas tertinggi. Panel ini sudah memasukkan komponen hybrid, pengaruh engagement, dan status anomali."
        )
        render_priority_cards(priority_df if not priority_df.empty else high_risk_df, limit=5)

    with bottom_right:
        section_intro(
            "Akun dengan Paparan Risiko Tertinggi",
            "Akun dirangking berdasarkan rata-rata risk score, jumlah posting high risk, dan akumulasi engagement."
        )
        top_accounts = account_summary.head(10)
        if not top_accounts.empty:
            fig_top_users = px.bar(
                top_accounts.sort_values("avg_risk", ascending=True),
                x="avg_risk",
                y="nama",
                orientation="h",
                text="high_risk_posts",
                color="avg_risk",
                color_continuous_scale="Reds",
            )
            apply_plotly_theme(fig_top_users, "Top Akun berdasarkan Rata-rata Risk Score")
            fig_top_users.update_layout(yaxis_title="", xaxis_title="Avg Risk Score")
            fig_top_users.update_coloraxes(showscale=False)
            st.plotly_chart(fig_top_users, use_container_width=True)
        else:
            st.info("Belum ada akun yang memenuhi ambang risiko.")


# ------------------------------------------------------------
# TAB 2 — ANALISIS NARASI
# ------------------------------------------------------------
with tab2:
    section_intro(
        "Analisis Narasi dan Lexicon",
        "Selain WordCloud, panel ini memperlihatkan kategori lexicon yang paling sering muncul dan konteks yang menurunkan false positive, seperti narasi kontra-radikalisme atau pemberitaan."
    )

    narasi_left, narasi_right = st.columns(2, gap="large")
    with narasi_left:
        category_counts = pd.Series({
            group: int(df["dominant_rule_category"].eq(group).sum()) for group in LEXICON_GROUPS.keys()
        }).reset_index()
        category_counts.columns = ["Kategori", "Jumlah"]
        fig_cat = px.bar(
            category_counts,
            x="Kategori",
            y="Jumlah",
            color="Kategori",
            color_discrete_sequence=["#ef4444", "#3b82f6", "#f59e0b", "#22c55e", "#a855f7"],
        )
        apply_plotly_theme(fig_cat, "Kategori Lexicon Dominan")
        st.plotly_chart(fig_cat, use_container_width=True)

    with narasi_right:
        context_df = pd.DataFrame({
            "Konteks": ["Kontra / Edukatif", "Pemberitaan / Aparat", "Tanpa konteks penekan"],
            "Jumlah": [
                int((df["anti_hit_count"] > 0).sum()),
                int((df["reporting_hit_count"] > 0).sum()),
                int(((df["anti_hit_count"] == 0) & (df["reporting_hit_count"] == 0)).sum()),
            ],
        })
        fig_ctx = px.pie(
            context_df,
            names="Konteks",
            values="Jumlah",
            hole=0.50,
            color="Konteks",
            color_discrete_map={
                "Kontra / Edukatif": "#22c55e",
                "Pemberitaan / Aparat": "#38bdf8",
                "Tanpa konteks penekan": "#ef4444",
            },
        )
        apply_plotly_theme(fig_ctx, "Konteks yang Mempengaruhi False Positive")
        fig_ctx.update_traces(textposition="inside", textinfo="percent+label")
        st.plotly_chart(fig_ctx, use_container_width=True)

    wc1, wc2 = st.columns(2, gap="large")
    with wc1:
        section_intro("WordCloud Semua Postingan", "Kata dominan dari keseluruhan dataset setelah pembersihan teks.")
        plot_wordcloud_from_series(df["clean_text"], title="WordCloud - Semua Postingan")

    with wc2:
        section_intro("WordCloud High Risk", "Kata dominan dari posting dengan risk score final di atas threshold.")
        plot_wordcloud_from_series(high_risk_df["clean_text"], title="WordCloud - High Risk")

    section_intro(
        "Sampel Lexicon dan Konteks",
        "Tabel ini membantu memeriksa mengapa suatu posting dinaikkan atau diturunkan skornya oleh rule engine."
    )
    st.dataframe(
        df[[
            "user_id", "nama", "isi_postingan", "lexicon_hits_str", "anti_hits_str",
            "reporting_hits_str", "dominant_rule_category", "rule_score", "final_risk_score"
        ]].sort_values("final_risk_score", ascending=False).head(50),
        use_container_width=True,
        hide_index=True,
    )


# ------------------------------------------------------------
# TAB 3 — PRIORITAS RISIKO
# ------------------------------------------------------------
with tab3:
    section_intro(
        "Prioritas Risiko Operasional",
        "Panel ini memusatkan perhatian pada posting dengan risk score dan priority score tertinggi. Fokus utamanya adalah risiko hybrid, bukan hanya sentimen negative."
    )

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric("High Risk", int(len(high_risk_df)))
    with m2:
        st.metric("Prioritas Investigasi", int(len(priority_df)))
    with m3:
        st.metric("Negative + High Risk", int(len(negative_radical_df)))
    with m4:
        st.metric("Engagement Tertinggi", int(df["total_engagement"].max()) if not df.empty else 0)

    pr_left, pr_right = st.columns([1.05, 1.0], gap="large")
    with pr_left:
        section_intro(
            "Daftar Prioritas Investigasi",
            "Urutan berikut memperhitungkan final risk, anomali engagement, dan percentile engagement."
        )
        render_priority_cards(priority_df if not priority_df.empty else high_risk_df, limit=8)

    with pr_right:
        section_intro(
            "Sebaran Risk vs Engagement",
            "Scatter ini membantu melihat konten berisiko tinggi yang sekaligus mendapat jangkauan tidak wajar."
        )
        scatter_df = df.copy()
        fig_scatter = px.scatter(
            scatter_df,
            x="total_engagement",
            y="final_risk_score",
            color="anomali_flag",
            size="priority_score",
            hover_data=["nama", "user_id", "semantic_label", "risk_level"],
            color_discrete_map={
                "Anomali": "#ef4444",
                "Normal": "#38bdf8",
                "Unknown": "#94a3b8",
            },
        )
        apply_plotly_theme(fig_scatter, "Sebaran Risk Score vs Engagement")
        fig_scatter.update_layout(xaxis_title="Total Engagement", yaxis_title="Final Risk Score (%)")
        st.plotly_chart(fig_scatter, use_container_width=True)

        hist_df = priority_df if not priority_df.empty else high_risk_df
        if not hist_df.empty:
            fig_hist = px.histogram(
                hist_df,
                x="priority_score",
                color="risk_level",
                nbins=15,
                color_discrete_map={
                    "Kritis": "#ef4444",
                    "Tinggi": "#fb7185",
                    "Sedang": "#f59e0b",
                    "Rendah": "#22c55e",
                },
            )
            apply_plotly_theme(fig_hist, "Distribusi Priority Score")
            fig_hist.update_layout(xaxis_title="Priority Score (%)", yaxis_title="Jumlah Postingan")
            st.plotly_chart(fig_hist, use_container_width=True)

    if not borderline_review_df.empty:
        section_intro(
            "Konten Borderline yang Perlu Review Manual",
            "Subset ini membantu meminimalkan false positive: skor berada di bawah threshold final tetapi ada konteks kontra, berita, kutipan, atau negasi."
        )
        st.dataframe(
            borderline_review_df[[
                "user_id", "nama", "isi_postingan", "final_risk_score", "rule_score",
                "semantic_score", "semantic_label", "anti_hits_str", "reporting_hits_str",
                "quote_hits_str", "negation_hits_str"
            ]].head(40),
            use_container_width=True,
            hide_index=True,
        )

    section_intro(
        "Tabel Lengkap Prioritas",
        "Gunakan tabel ini untuk penelaahan manual secara lebih detail."
    )
    table_source = priority_df if not priority_df.empty else high_risk_df
    if not table_source.empty:
        st.dataframe(
            table_source[[
                "user_id", "nama", "isi_postingan", "risk_level", "priority_level",
                "rule_score", "indobert_score", "semantic_score", "final_risk_score",
                "priority_score", "anomali_flag", "alasan_deteksi", "saran_tindak_lanjut"
            ]].head(100),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("Belum ada posting yang melewati threshold risiko.")


# ------------------------------------------------------------
# TAB 4 — SKOR HYBRID
# ------------------------------------------------------------
with tab4:
    section_intro(
        "Skor Hybrid Rule-based + IndoBERT + Semantik",
        "Tab ini menjelaskan bagaimana tiga komponen diubah menjadi persentase risiko. Pendekatan ini lebih mendalam daripada formula lama yang hanya menggabungkan rule-based dan IndoBERT secara sederhana."
    )

    hy_left, hy_right = st.columns([1.1, 1.0], gap="large")
    with hy_left:
        comp_table = (
            df.sort_values(["final_risk_score", "priority_score"], ascending=False)[[
                "user_id", "nama", "isi_postingan", "rule_score", "indobert_score",
                "semantic_score", "final_risk_score", "priority_score", "risk_level",
                "semantic_label", "alasan_deteksi"
            ]].head(120)
        )
        st.dataframe(comp_table, use_container_width=True, hide_index=True)

    with hy_right:
        dist_components = pd.DataFrame({
            "Komponen": np.repeat(["Rule-based", "IndoBERT", "Semantik"], len(df)),
            "Skor": np.concatenate([df["rule_score"], df["indobert_score"], df["semantic_score"]]),
        })
        fig_box = px.box(
            dist_components,
            x="Komponen",
            y="Skor",
            color="Komponen",
            color_discrete_map={
                "Rule-based": "#ef4444",
                "IndoBERT": "#38bdf8",
                "Semantik": "#f59e0b",
            },
        )
        apply_plotly_theme(fig_box, "Sebaran Tiga Komponen Skor")
        fig_box.update_layout(showlegend=False)
        st.plotly_chart(fig_box, use_container_width=True)

        semantic_dist = df["semantic_label"].value_counts().reset_index()
        semantic_dist.columns = ["Label Semantik", "Jumlah"]
        fig_sem = px.bar(
            semantic_dist,
            x="Label Semantik",
            y="Jumlah",
            color="Label Semantik",
            color_discrete_sequence=["#ef4444", "#f59e0b", "#3b82f6", "#22c55e"],
        )
        apply_plotly_theme(fig_sem, "Narasi Semantik Dominan")
        st.plotly_chart(fig_sem, use_container_width=True)

        st.markdown(
            """
            <div class="section-card">
                <div class="section-title">Formula Hybrid</div>
                <div class="section-subtitle">
                    <ul>
                        <li><b>Rule score</b>: intensitas lexicon, ajakan, glorifikasi, dan konteks penekan.</li>
                        <li><b>IndoBERT score</b>: probabilitas negative/neutral/positive yang diterjemahkan ke risiko.</li>
                        <li><b>Semantic score</b>: kemiripan dengan prototype narasi ajakan kekerasan, rekrutmen, glorifikasi, dan takfiri.</li>
                        <li><b>Final risk</b>: 48% rule-based + 26% IndoBERT + 26% semantik, lalu disesuaikan lagi bila konteks kontra atau pemberitaan kuat.</li>
                    </ul>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ------------------------------------------------------------
# TAB 5 — PETA JARINGAN
# ------------------------------------------------------------
with tab5:
    section_intro(
        "Peta Jaringan Narasi",
        f"Graph visual dibangun dari entitas analitik yang memiliki posting dengan final risk di atas {risk_threshold}%. Pembacaan dibagi menjadi empat panel: overview network, detail ego network, heatmap akun-vs-narasi, dan review alias agar lebih mudah dipakai operator.",
    )

    sna_tab1, sna_tab2, sna_tab3, sna_tab4 = st.tabs([
        "Overview Network", "Detail Akun", "Heatmap Narasi", "Review Alias"
    ])

    with sna_tab1:
        st.markdown(
            """
            <div class="section-card">
                <div class="section-subtitle">
                    <span class="legend-dot" style="background:#ef4444;"></span>Delegitimasi / Doktrin &nbsp;&nbsp;
                    <span class="legend-dot" style="background:#3b82f6;"></span>Ajakan / Demolisi &nbsp;&nbsp;
                    <span class="legend-dot" style="background:#facc15;"></span>Rekrutmen / Baiat &nbsp;&nbsp;
                    <span class="legend-dot" style="background:#a855f7;"></span>Glorifikasi &nbsp;&nbsp;
                    <span class="legend-dot" style="background:#fb7185;"></span>Intoleransi &nbsp;&nbsp;
                    <span class="legend-dot" style="background:#14b8a6;"></span>Anti Moderasi &nbsp;&nbsp;
                    <span class="legend-dot" style="background:#f97316;"></span>Konflik Global
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if G.number_of_nodes() == 0:
            st.info("Belum cukup data untuk membangun graph SNA pada threshold saat ini.")
        else:
            graph_cols = st.columns(5)
            with graph_cols[0]:
                st.metric("Node Penuh", G.number_of_nodes())
            with graph_cols[1]:
                st.metric("Edge Penuh", G.number_of_edges())
            with graph_cols[2]:
                st.metric("Node Visual", G_visual.number_of_nodes() if G_visual.number_of_nodes() else G.number_of_nodes())
            with graph_cols[3]:
                st.metric("Edge Visual", G_visual.number_of_edges() if G_visual.number_of_edges() else G.number_of_edges())
            with graph_cols[4]:
                st.metric("Sumber Similarity", sna_source)

            graph_to_draw = G_visual if G_visual.number_of_nodes() > 0 else G
            pos = nx.spring_layout(graph_to_draw, seed=42, k=0.92)
            edge_traces = []
            relation_color_map = {"Sangat Kuat": "#f8fafc", "Kuat": "#cbd5e1", "Sedang": "#94a3b8", "Lemah": "#64748b"}
            for u, v, data in graph_to_draw.edges(data=True):
                x0, y0 = pos[u]
                x1, y1 = pos[v]
                width = 1.0 + data.get("weight", 0.0) * 3.0
                rel = data.get("relation", "Lemah")
                hover_text = (
                    f"{graph_to_draw.nodes[u].get('label', u)} ↔ {graph_to_draw.nodes[v].get('label', v)}"
                    f"<br>Similarity maksimum: {data.get('weight', 0):.2f}"
                    f"<br>Similarity rata-rata: {data.get('mean_weight', 0):.2f}"
                    f"<br>Relasi: {rel}"
                    f"<br>Pasangan post mirip: {data.get('pair_count', 0)}"
                    f"<br>Shared terms: {data.get('shared_terms', '-')}"
                    f"<br>Shared narratives: {data.get('shared_narratives', '-')}"
                )
                edge_traces.append(
                    go.Scatter(
                        x=[x0, x1, None],
                        y=[y0, y1, None],
                        mode="lines",
                        line=dict(width=width, color=relation_color_map.get(rel, "#94a3b8")),
                        hoverinfo="text",
                        text=[hover_text, hover_text, hover_text],
                        showlegend=False,
                    )
                )

            node_traces = []
            degree_rank = dict(sorted(graph_to_draw.degree, key=lambda x: x[1], reverse=True)[:label_top_n])
            for cid, info in cluster_info.items():
                xs, ys, texts, hovers, sizes = [], [], [], [], []
                for node, attrs in graph_to_draw.nodes(data=True):
                    if int(attrs.get("cluster_id", account_clusters.get(node, 0))) != cid:
                        continue
                    x, y = pos[node]
                    xs.append(x)
                    ys.append(y)
                    total_posts = int(attrs.get("total_posts", 0))
                    rad_posts = int(attrs.get("rad_posts", 0))
                    sizes.append(min(node_size_base + np.sqrt(max(total_posts, 1)) * 10 + rad_posts * 2.5, 95))
                    texts.append(attrs.get("short_label", "") if node in degree_rank else "")
                    hovers.append(
                        f"{attrs.get('label','')}"
                        f"<br>Total posting: {total_posts}"
                        f"<br>Posting high risk: {rad_posts}"
                        f"<br>Narasi dominan: {attrs.get('dominant_narrative', '-')}"
                        f"<br>Campuran narasi: {attrs.get('narrative_mix', '-')}"
                        f"<br>Diversitas narasi: {attrs.get('narrative_diversity', 0)}"
                        f"<br>UID sumber: {attrs.get('source_uid_list', node)}"
                    )
                node_traces.append(
                    go.Scatter(
                        x=xs,
                        y=ys,
                        mode="markers+text",
                        name=info["label"],
                        text=texts,
                        textposition="top center",
                        hovertext=hovers,
                        hoverinfo="text",
                        marker=dict(
                            size=sizes,
                            color=info["color"],
                            line=dict(width=1, color="#111827"),
                            opacity=0.92,
                        ),
                    )
                )

            fig_sna = go.Figure(
                data=edge_traces + node_traces,
                layout=go.Layout(
                    title=f"Overview Network (Visual Disederhanakan)<br><sup>Threshold similarity = {sim_threshold:.2f} | Max edge per entitas = {max_edges_per_node} | Label top {label_top_n} node</sup>",
                    showlegend=True,
                    hovermode="closest",
                    margin=dict(b=20, l=5, r=5, t=70),
                    xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                    yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(15,23,42,0.50)",
                    font=dict(color="#e2e8f0"),
                ),
            )
            st.plotly_chart(fig_sna, use_container_width=True)

            net_left, net_right = st.columns([1.0, 1.1], gap="large")
            with net_left:
                section_intro(
                    "Entitas dengan Konektivitas Tertinggi",
                    "Degree tinggi menunjukkan entitas yang terhubung ke lebih banyak entitas lain. Kolom narasi_mix membantu membaca bila satu entitas menyebarkan lebih dari satu tipe narasi."
                )
                top_deg = sorted(graph_to_draw.degree, key=lambda x: x[1], reverse=True)[:10]
                top_deg_rows = []
                for uid, deg in top_deg:
                    top_deg_rows.append({
                        "user_id": uid,
                        "nama": graph_to_draw.nodes[uid].get("label", ""),
                        "degree": deg,
                        "total_posts": graph_to_draw.nodes[uid].get("total_posts", 0),
                        "high_risk_posts": graph_to_draw.nodes[uid].get("rad_posts", 0),
                        "narasi_dominan": graph_to_draw.nodes[uid].get("dominant_narrative", "-"),
                        "narasi_mix": graph_to_draw.nodes[uid].get("narrative_mix", "-"),
                    })
                st.dataframe(pd.DataFrame(top_deg_rows), use_container_width=True, hide_index=True)

            with net_right:
                section_intro(
                    "Relasi Edge Terkuat",
                    "Tabel di bawah mengikuti edge visual yang tampil pada graph. Relasi lengkap tetap masuk ke PDF full report."
                )
                if not edge_rows_visual.empty:
                    st.dataframe(edge_rows_visual.head(15), use_container_width=True, hide_index=True)
                elif not edge_rows.empty:
                    st.dataframe(edge_rows.head(15), use_container_width=True, hide_index=True)
                else:
                    st.info("Belum ada edge pada threshold saat ini.")

    with sna_tab2:
        section_intro(
            "Detail Akun / Ego Network",
            "Panel ini lebih efektif untuk operator karena hanya menampilkan satu entitas dan tetangga terdekatnya, beserta profil narasi dan kronologi posting." 
        )
        if G.number_of_nodes() == 0:
            st.info("Belum ada node untuk dianalisis.")
        else:
            account_options = {G.nodes[n].get("label", n): n for n in G.nodes()}
            selected_label = st.selectbox("Pilih entitas", list(account_options.keys()))
            selected_node = account_options[selected_label]
            ego = build_ego_graph(G, selected_node, radius=1)
            attrs = G.nodes[selected_node]
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Total posting", int(attrs.get("total_posts", 0)))
            c2.metric("High risk posts", int(attrs.get("rad_posts", 0)))
            c3.metric("Narasi dominan", attrs.get("dominant_narrative", "-"))
            c4.metric("Diversitas narasi", int(attrs.get("narrative_diversity", 0)))
            st.caption(f"UID sumber: {attrs.get('source_uid_list', selected_node)}")
            st.caption(f"Campuran narasi: {attrs.get('narrative_mix', '-')}")

            if ego.number_of_nodes() > 0:
                pos = nx.spring_layout(ego, seed=42, k=1.1)
                fig_ego = go.Figure()
                for u, v, data in ego.edges(data=True):
                    x0, y0 = pos[u]
                    x1, y1 = pos[v]
                    fig_ego.add_trace(go.Scatter(
                        x=[x0, x1, None], y=[y0, y1, None], mode="lines",
                        line=dict(width=1.2 + data.get("weight", 0) * 3.0, color="#94a3b8"),
                        hoverinfo="text",
                        text=[f"{ego.nodes[u].get('label', u)} ↔ {ego.nodes[v].get('label', v)}<br>Similarity: {data.get('weight', 0):.2f}<br>Shared terms: {data.get('shared_terms', '-')}<br>Shared narratives: {data.get('shared_narratives', '-')}" ] * 3,
                        showlegend=False,
                    ))
                for cid, info in cluster_info.items():
                    xs, ys, texts, hover, sizes = [], [], [], [], []
                    for node, node_attr in ego.nodes(data=True):
                        if int(node_attr.get("cluster_id", 0)) != cid:
                            continue
                        x, y = pos[node]
                        xs.append(x); ys.append(y)
                        texts.append(node_attr.get("short_label", node_attr.get("label", node)))
                        hover.append(f"{node_attr.get('label', node)}<br>Total posting: {node_attr.get('total_posts', 0)}<br>High risk posts: {node_attr.get('rad_posts', 0)}<br>Campuran narasi: {node_attr.get('narrative_mix', '-')}<br>UID sumber: {node_attr.get('source_uid_list', node)}")
                        sizes.append(min(node_size_base + np.sqrt(max(node_attr.get("total_posts", 1), 1)) * 12, 90))
                    if xs:
                        fig_ego.add_trace(go.Scatter(
                            x=xs, y=ys, mode="markers+text", text=texts, textposition="top center",
                            name=info["label"], hovertext=hover, hoverinfo="text",
                            marker=dict(size=sizes, color=info["color"], line=dict(width=1, color="#111827"), opacity=0.94),
                        ))
                fig_ego.update_layout(
                    title="Ego Network Entitas Terpilih",
                    showlegend=True,
                    hovermode="closest",
                    xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                    yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(15,23,42,0.50)",
                    font=dict(color="#e2e8f0"),
                    margin=dict(l=10, r=10, t=60, b=10),
                )
                st.plotly_chart(fig_ego, use_container_width=True)

            entity_posts = df[df["entity_id"].astype(str) == str(selected_node)].copy().sort_values(["final_risk_score", "priority_score"], ascending=False)
            if not entity_posts.empty:
                st.dataframe(
                    entity_posts[[
                        "post_id", "nama", "user_id", "content_type", "is_repost", "semantic_label", "final_risk_score",
                        "priority_score", "anomali_flag", "alasan_deteksi"
                    ]],
                    use_container_width=True,
                    hide_index=True,
                )

    with sna_tab3:
        section_intro(
            "Heatmap Akun vs Narasi",
            "Visual ini lebih stabil dibaca daripada graph penuh ketika satu entitas menyebarkan beberapa narasi."
        )
        heatmap_fig = build_account_narrative_heatmap(df, account_id_col="entity_id", account_name_col="entity_name")
        if heatmap_fig is not None:
            st.plotly_chart(heatmap_fig, use_container_width=True)
        else:
            st.info("Belum ada data yang cukup untuk heatmap.")

    with sna_tab4:
        section_intro(
            "Review Alias dan Entity Resolution",
            "Display name yang sama tidak otomatis digabung. Jika dataset menyediakan canonical_account_id tervalidasi, Anda dapat berpindah ke mode Canonical Entity di sidebar."
        )
        if not alias_review_df.empty:
            st.dataframe(alias_review_df, use_container_width=True, hide_index=True)
        else:
            st.info("Tidak ada kandidat alias pada dataset saat ini.")

# ------------------------------------------------------------
# TAB 6 — BILTUS OPERASIONAL
# ------------------------------------------------------------
with tab6:
    section_intro(
        "Ringkasan Biltus Operasional",
        "Tab ini disusun untuk memudahkan paparan singkat kepada pimpinan atau petugas lapangan. Fokusnya adalah temuan inti, antrean prioritas, akun yang harus dicermati, dan catatan false positive control."
    )

    for bullet in biltus_bullets:
        st.markdown(f"- {bullet}")

    b1, b2 = st.columns([1.05, 1.0], gap="large")
    with b1:
        section_intro(
            "Antrean Prioritas Operasional",
            "Tabel ini siap dipakai untuk briefing singkat. Urutan sudah mengikuti priority score tertinggi."
        )
        if not operational_queue_df.empty:
            st.dataframe(
                operational_queue_df[[
                    "urutan", "nama", "user_id", "final_risk_score", "priority_score", "risk_level",
                    "priority_level", "semantic_label", "anomali_flag", "total_engagement", "alasan_deteksi"
                ]].head(25),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("Belum ada antrean prioritas operasional.")

    with b2:
        section_intro(
            "Akun Multi-Post yang Perlu Telaah Lintas Konten",
            "Panel ini membantu petugas membaca akun yang membawa lebih dari satu narasi atau memiliki banyak posting high risk."
        )
        multi_post_accounts = account_summary[(account_summary["total_posts"] >= 2) | (account_summary["narrative_diversity"] >= 2)].copy()
        if not multi_post_accounts.empty:
            st.dataframe(
                multi_post_accounts[[
                    "nama", "user_id", "total_posts", "high_risk_posts", "priority_posts", "avg_risk",
                    "dominant_narrative", "narrative_diversity", "source_uid_count"
                ]].head(20),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("Belum ada akun multi-post yang menonjol pada threshold saat ini.")


# ------------------------------------------------------------
# TAB 7 — REKOMENDASI
# ------------------------------------------------------------
with tab7:
    section_intro(
        "Rekomendasi Mendalam dan Strategis",
        "Rekomendasi di bawah tidak hanya teknis. Setiap saran diturunkan dari skor hybrid, pola akun, konteks anomali, dan struktur jaringan narasi sehingga lebih konkret untuk tindak lanjut."
    )

    rec1, rec2, rec3, rec4 = st.columns(4)
    with rec1:
        st.metric("Rata-rata Risk Score", f"{mean_final:.1f}%")
    with rec2:
        st.metric("Posting Kritis", int((df["risk_level"] == "Kritis").sum()))
    with rec3:
        st.metric("Prioritas Investigasi", n_priority)
    with rec4:
        st.metric("Akun High Risk", int((account_summary["high_risk_posts"] > 0).sum()))

    left_rec, right_rec = st.columns([1.0, 1.08], gap="large")
    with left_rec:
        section_intro(
            "Akun dengan Indikasi Risiko Tertinggi",
            "Akun berikut memiliki rata-rata risk score tinggi dan jumlah posting high risk terbesar."
        )
        st.dataframe(account_summary.head(10), use_container_width=True, hide_index=True)
        st.caption("Kolom source_uid_count membantu melihat apakah satu entitas merupakan penggabungan canonical entity dari beberapa UID sumber.")

        section_intro(
            "Rekomendasi per Konten Prioritas",
            "Panel ini memetakan konten prioritas ke tindakan yang lebih konkret."
        )
        rec_table = (priority_df if not priority_df.empty else high_risk_df).copy()
        if not rec_table.empty:
            st.dataframe(
                rec_table[[
                    "nama", "user_id", "risk_level", "priority_level", "final_risk_score",
                    "priority_score", "semantic_label", "anomali_flag", "saran_tindak_lanjut"
                ]].head(20),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("Belum ada konten prioritas untuk ditindaklanjuti.")

    with right_rec:
        section_intro(
            "Saran Strategis Utama",
            "Setiap saran di bawah kini dilengkapi drill-down agar operator bisa langsung melihat akun terkait, posting terkait, relasi jaringan, dan evidensi deteksi."
        )

        critical_posts_df = df[df["risk_level"] == "Kritis"].copy().sort_values(["priority_score", "final_risk_score"], ascending=False)
        recruitment_posts_df = df[df["semantic_label"] == "Rekrutmen / Baiat"].copy().sort_values(["priority_score", "final_risk_score"], ascending=False)

        top_account_focus_ids = []
        top_account_posts_df = pd.DataFrame()
        if not account_summary.empty:
            top_account_entity_id = str(account_summary.iloc[0]["user_id"])
            top_account_focus_ids = [top_account_entity_id]
            top_account_posts_df = df[df["entity_id"].astype(str) == top_account_entity_id].copy()

        strongest_edge_pair = None
        strongest_edge_posts_df = pd.DataFrame()
        if not edge_rows.empty:
            strongest_edge_pair = (str(edge_rows.iloc[0]["uid_1"]), str(edge_rows.iloc[0]["uid_2"]))
            strongest_edge_posts_df = df[df["entity_id"].astype(str).isin(list(strongest_edge_pair))].copy()

        render_strategy_drilldown(
            title="Saran 1 — Risiko Kritis",
            summary_text=f"Terdapat {len(critical_posts_df):,} posting berisiko kritis. Fokuskan review 24 jam pada akun pembawa, posting dengan priority score tertinggi, dan bukti deteksinya.",
            posts_df=critical_posts_df,
            account_summary_df=account_summary,
            edge_df=edge_rows,
        )

        render_strategy_drilldown(
            title="Saran 2 — Rekrutmen / Baiat",
            summary_text=f"Narasi rekrutmen/baiat muncul pada {len(recruitment_posts_df):,} posting. Gunakan panel ini untuk melihat akun perekrut utama, isi posting, dan relasi jaringan yang mengarah pada pola ajakan bergabung.",
            posts_df=recruitment_posts_df,
            account_summary_df=account_summary,
            edge_df=edge_rows,
        )

        render_strategy_drilldown(
            title="Saran 3 — Akun Risiko Tertinggi",
            summary_text=(
                f"Akun dengan rata-rata risiko tertinggi saat ini adalah {account_summary.iloc[0]['nama']} ({account_summary.iloc[0]['user_id']}). "
                "Panel ini menampilkan profil akun, daftar posting, dan evidensi yang mendasari rekomendasi."
            ) if not account_summary.empty else "Belum ada akun dominan pada hasil saat ini.",
            posts_df=top_account_posts_df,
            account_summary_df=account_summary,
            edge_df=edge_rows,
            focus_entity_ids=top_account_focus_ids,
        )

        render_strategy_drilldown(
            title="Saran 4 — Hubungan Jaringan Terkuat",
            summary_text=(
                f"Relasi terkuat saat ini berada antara {edge_rows.iloc[0]['akun_1']} dan {edge_rows.iloc[0]['akun_2']} dengan similarity {edge_rows.iloc[0]['similarity']:.2f}. "
                "Panel ini membantu menelaah pasangan akun, shared terms, shared narratives, dan posting pembentuk edge."
            ) if not edge_rows.empty else "Belum ada relasi jaringan yang cukup kuat pada threshold saat ini.",
            posts_df=strongest_edge_posts_df,
            account_summary_df=account_summary,
            edge_df=edge_rows,
            focus_entity_ids=list(strongest_edge_pair) if strongest_edge_pair else None,
            exact_pair=strongest_edge_pair,
        )

        st.markdown(
            """
            <div class="section-card">
                <div class="section-title">Kerangka Tindak Lanjut</div>
                <div class="section-subtitle">
                    <ol>
                        <li><b>Triage risiko:</b> gunakan <i>final risk score</i> untuk menentukan antrian review dan <i>priority score</i> untuk urutan penanganan.</li>
                        <li><b>Validasi manual:</b> cek konteks kutipan, berita, atau kontra-narasi sebelum menyimpulkan status final agar false positive tetap rendah.</li>
                        <li><b>Analisis akun:</b> akun dengan rata-rata risk tinggi dan degree besar layak diperlakukan sebagai hub observasi.</li>
                        <li><b>Intervensi narasi:</b> sesuaikan kontra-narasi dengan label semantik dominan: kekerasan, rekrutmen, glorifikasi, atau takfiri.</li>
                        <li><b>Pelaporan:</b> gunakan PDF report untuk dokumentasi paparan, audit hasil, dan pelacakan tindak lanjut.</li>
                    </ol>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

st.success("Analisis selesai. Sistem telah diperbarui dengan scoring hybrid, rekomendasi strategis, PDF report, dan SNA yang lebih informatif.")
