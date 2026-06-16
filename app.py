# Jalankan dengan: streamlit run app.py

import streamlit as st
from model.inference import get_recommendation
from model.inference import (
    load_classifier,
    load_keybert,
    load_sentence_transformer,
    analyze,
)

# Konfigurasi Dashboard
st.set_page_config(
    page_title="DSS Analisis Sentimen MBG",
    page_icon="🧠",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# CSS
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', sans-serif;
}
.stApp {
    background: linear-gradient(135deg, #0f0f1a 0%, #1a1a2e 50%, #0f0f1a 100%);
    min-height: 100vh;
}
.app-header { text-align: center; padding: 2.5rem 0 1.5rem; }
.app-header h1 { font-size: 2.4rem; font-weight: 800; color: #ffffff; letter-spacing: -0.5px; margin-bottom: 0.3rem; }
.app-header .subtitle { color: #8b8fa8; font-size: 0.95rem; font-weight: 500; letter-spacing: 0.3px; }
.accent { background: linear-gradient(90deg, #6c63ff, #a78bfa); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }

.card {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 16px;
    padding: 0.9rem 1.4rem 1.2rem;
    margin-bottom: 1rem;
    backdrop-filter: blur(10px);
    min-height: 180px;
    display: flex;
    flex-direction: column;
    justify-content: flex-start;
}
.card-title { font-size: 0.7rem; font-weight: 700; letter-spacing: 1.5px; text-transform: uppercase; color: #6c63ff; margin-bottom: 0.75rem; }

.badge { display: inline-flex; align-items: center; gap: 0.4rem; padding: 0.45rem 1.1rem; border-radius: 999px; font-weight: 700; font-size: 1rem; letter-spacing: 0.3px; }
.badge-positive  { background: rgba(52,211,153,0.15); color: #34d399; border: 1px solid rgba(52,211,153,0.3); }
.badge-neutral   { background: rgba(251,191,36,0.15);  color: #fbbf24; border: 1px solid rgba(251,191,36,0.3);  }
.badge-negative  { background: rgba(248,113,113,0.15); color: #f87171; border: 1px solid rgba(248,113,113,0.3); }

.stProgress > div > div > div > div { border-radius: 99px; }

.chip-container { display: flex; flex-wrap: wrap; gap: 0.5rem; }
.chip {
    background: rgba(108,99,255,0.15);
    border: 1px solid rgba(108,99,255,0.3);
    color: #a78bfa;
    border-radius: 999px;
    padding: 0.3rem 0.85rem;
    font-size: 0.82rem;
    font-family: 'JetBrains Mono', monospace;
    font-weight: 500;
}

.issue-box {
    display: flex;
    align-items: center;
    justify-content: space-between;
    background: rgba(255,255,255,0.04);
    border-radius: 10px;
    padding: 0.65rem 1rem;
    margin-bottom: 0.5rem;
}

.issue-left {
    display: flex;
    align-items: center;
    gap: 0.5rem;
}

.issue-medal {
    font-size: 1rem;
}

.issue-name {
    font-weight: 700;
    color: #e2e8f0;
    font-size: 0.95rem;
}

.issue-score {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.78rem;
    color: #6c63ff;
    background: rgba(108,99,255,0.1);
    padding: 0.25rem 0.6rem;
    border-radius: 6px;
    white-space: nowrap;
}
.issue-name { font-weight: 700; color: #e2e8f0; font-size: 1rem; }
.issue-score { font-family: 'JetBrains Mono', monospace; font-size: 0.78rem; color: #6c63ff; background: rgba(108,99,255,0.1); padding: 0.2rem 0.6rem; border-radius: 6px; }

.rekom-box { background: rgba(108,99,255,0.08); border-left: 3px solid #6c63ff; border-radius: 0 10px 10px 0; padding: 0.9rem 1.1rem; color: #c4c9e2; line-height: 1.65; font-size: 0.92rem; }

.stTextArea textarea {
    background: rgba(255,255,255,0.05) !important;
    border: 1px solid rgba(255,255,255,0.1) !important;
    border-radius: 12px !important;
    color: #e2e8f0 !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-size: 0.95rem !important;
    resize: vertical !important;
}
.stTextArea textarea:focus {
    border-color: #6c63ff !important;
    box-shadow: 0 0 0 2px rgba(108,99,255,0.2) !important;
}

.stButton > button {
    width: 100%;
    background: linear-gradient(135deg, #6c63ff, #8b5cf6) !important;
    color: white !important;
    border: none !important;
    border-radius: 12px !important;
    padding: 0.75rem 2rem !important;
    font-weight: 700 !important;
    font-size: 0.95rem !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    letter-spacing: 0.3px !important;
    transition: all 0.2s ease !important;
    cursor: pointer !important;
}
.stButton > button:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 8px 25px rgba(108,99,255,0.4) !important;
}

.divider { height: 1px; background: rgba(255,255,255,0.07); margin: 1.5rem 0; }

.info-row { display: flex; gap: 0.5rem; align-items: center; color: #8b8fa8; font-size: 0.8rem; margin-top: 0.4rem; }

.conf-row { display: flex; align-items: center; gap: 0.75rem; margin-bottom: 0.5rem; }
.conf-name { width: 70px; font-size: 0.82rem; font-weight: 600; color: #c4c9e2; }
.conf-pct { font-family: 'JetBrains Mono', monospace; font-size: 0.8rem; color: #6c63ff; width: 44px; text-align: right; }
.conf-bar-wrap { flex: 1; background: rgba(255,255,255,0.07); border-radius: 99px; height: 6px; }
.conf-bar-fill { height: 6px; border-radius: 99px; }
</style>
""", unsafe_allow_html=True)


# Load Model
@st.cache_resource(show_spinner=False)
def get_models():
    tokenizer, model, device = load_classifier()
    kw_model = load_keybert()
    embed_model = load_sentence_transformer()
    return tokenizer, model, device, kw_model, embed_model


# Header
st.markdown("""
<div class="app-header">
    <h1>🧠 <span class="accent">DSS</span> Analisis Sentimen</h1>
    <p class="subtitle">Sistem Pendukung Keputusan · Program Makan Bergizi Gratis (MBG)</p>
</div>
""", unsafe_allow_html=True)

# Loading Model
with st.spinner("Memuat model..."):
    tokenizer, model, device, kw_model, embed_model = get_models()

# Input
st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

input_text = st.text_area(
    "💬 Masukkan komentar publik:",
    placeholder="Contoh: Program makan bergizi gratis sangat membantu anak-anak sekolah di daerah kami...",
    height=130,
    label_visibility="visible",
)

col_btn, col_clear = st.columns([3, 1])
with col_btn:
    analyze_btn = st.button("🔍 Analisis Sentimen", use_container_width=True)
with col_clear:
    clear_btn = st.button("🗑️ Reset", use_container_width=True)

if clear_btn:
    st.rerun()

# Sentiment Konfigurasi
SENTIMENT_CONFIG = {
    "positive": {"emoji": "✅", "label": "Positif",  "color": "positive",  "bar_color": "#34d399"},
    "neutral":  {"emoji": "🔵", "label": "Netral",   "color": "neutral",   "bar_color": "#fbbf24"},
    "negative": {"emoji": "❌", "label": "Negatif",  "color": "negative",  "bar_color": "#f87171"},
}

# Helper: render HTML satu per satu
def render_conf_card(confidence):
    """Render confidence score card dengan markdown per baris."""
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="card-title">Confidence Score</div>', unsafe_allow_html=True)
    for key, pct in confidence.items():
        label   = SENTIMENT_CONFIG[key]["label"]
        color   = SENTIMENT_CONFIG[key]["bar_color"]
        width   = f"{pct * 100:.1f}%"
        pct_str = f"{pct:.1%}"
        st.markdown(
            f'<div class="conf-row">'
            f'  <span class="conf-name">{label}</span>'
            f'  <div class="conf-bar-wrap">'
            f'    <div class="conf-bar-fill" style="width:{width};background:{color};"></div>'
            f'  </div>'
            f'  <span class="conf-pct">{pct_str}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )
    st.markdown('</div>', unsafe_allow_html=True)


def render_issue_card(top_issues_sorted):
    medals = ["🥇", "🥈", "🥉"]

    issue_html = ""

    for i, item in enumerate(top_issues_sorted):
        medal = medals[i] if i < len(medals) else "▪️"

        issue_html += (
            f'<div class="issue-box">'
            f'  <div class="issue-left">'
            f'    <span class="issue-medal">{medal}</span>'
            f'    <span class="issue-name">{item["issue"]}</span>'
            f'  </div>'
            f'  <div class="issue-score">sim: {item["score"]:.3f}</div>'
            f'</div>'
        )

    st.markdown(
        f"""<div class="card">
<div class="card-title">Isu Terdeteksi (Top 3)</div>
{issue_html}
</div>""",
        unsafe_allow_html=True,
    )


# Analisis & Output
if analyze_btn:
    if not input_text.strip():
        st.warning("⚠️ Silakan masukkan teks terlebih dahulu.")
    else:
        with st.spinner("Sedang menganalisis..."):
            result = analyze(input_text, tokenizer, model, device, kw_model, embed_model)

        pred_sentiment = max(result["confidence"], key=result["confidence"].get)
        cfg = SENTIMENT_CONFIG[pred_sentiment]

        st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
        st.markdown("#### 📊 Hasil Analisis")

        # Baris 1: Sentimen + Confidence
        def render_conf_card(confidence):
            conf_html = "".join(f"""
            <div class="conf-row">
                <span class="conf-name">{SENTIMENT_CONFIG[key]["label"]}</span>
                <div class="conf-bar-wrap">
                    <div class="conf-bar-fill"
                        style="width:{pct*100:.1f}%;
                                background:{SENTIMENT_CONFIG[key]["bar_color"]};">
                    </div>
                </div>
                <span class="conf-pct">{pct:.1%}</span>
            </div>
            """ for key, pct in confidence.items())

            st.markdown(
                f"""
            <div class="card">
            <div class="card-title">Confidence Score</div>
            {conf_html}
            </div>
            """, unsafe_allow_html=True)

        col_sent, col_conf = st.columns([1, 1])

        with col_sent:
            st.markdown(
                f'<div class="card">'
                f'  <div class="card-title">Sentimen</div>'
                f'  <div class="badge badge-{cfg["color"]}">{cfg["emoji"]}&nbsp;{cfg["label"]}</div>'
                f'  <div class="info-row" style="margin-top:0.75rem;">'
                f'    Confidence tertinggi:&nbsp;'
                f'    <span style="color:#e2e8f0;font-weight:600;">{result["confidence"][pred_sentiment]:.1%}</span>'
                f'  </div>'
                f'</div>',
                unsafe_allow_html=True,
            )

        with col_conf:
            render_conf_card(result["confidence"])

        # Baris 2: Keyword + Isu
        col_kw, col_issue = st.columns([1, 1])

        with col_kw:
            chips = "".join(f'<span class="chip">{kw}</span>' for kw in result["keywords"])
            st.markdown(
                f'<div class="card">'
                f'  <div class="card-title">Keyword Utama</div>'
                f'  <div class="chip-container">{chips}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

        with col_issue:
            top_issues = result.get(
                "top_issues",
                [{"issue": result["issue"], "score": result["issue_score"]}]
            )
            top_issues_sorted = sorted(top_issues, key=lambda x: x["score"], reverse=True)[:3]
            render_issue_card(top_issues_sorted)

        # Rekomendasi DSS (isu tertinggi sebagai isu utama)
        top_issue_name = top_issues_sorted[0]["issue"] if top_issues_sorted else result["issue"]
        recommendation_text = get_recommendation(pred_sentiment, top_issue_name)
        st.markdown(
            f'<div class="card">'
            f'  <div class="card-title">💡 Rekomendasi DSS</div>'
            f'  <div class="rekom-box">'
            f'    <strong style="color:#e2e8f0;">Isu Utama: {top_issue_name}</strong><br><br>'
            f'    {recommendation_text}'
            f'  </div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        # Input Summary
        preview = result["input"][:120] + ("..." if len(result["input"]) > 120 else "")
        st.markdown(
            f'<div style="margin-top:0.5rem;padding:0.75rem 1rem;'
            f'background:rgba(255,255,255,0.02);border-radius:10px;'
            f'border:1px dashed rgba(255,255,255,0.08);">'
            f'  <span style="font-size:0.72rem;color:#8b8fa8;letter-spacing:1px;'
            f'text-transform:uppercase;font-weight:700;">Input</span>'
            f'  <p style="color:#94a3b8;font-size:0.88rem;margin:0.35rem 0 0;'
            f'line-height:1.55;font-style:italic;">"{preview}"</p>'
            f'</div>',
            unsafe_allow_html=True,
        )

# Footer
st.markdown("""
<div style="text-align:center;margin-top:3rem;padding-bottom:2rem;">
    <p style="color:#3d3f52;font-size:0.78rem;letter-spacing:0.5px;">
        Sistem Pendukung Keputusan · Analisis Sentimen MBG · IndoBERT + KeyBERT + SentenceTransformer
    </p>
</div>
""", unsafe_allow_html=True)
