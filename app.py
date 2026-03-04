import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from collections import Counter

from utils.text_extractor import extract_text
from utils.preprocessing import preprocess_text
from utils.tokenizer import tokenize_text
from utils.keywords import extract_keywords
from utils.summarizer import summarize_text

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="NLP Document Analyzer",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------- SHARED PLOTLY TEMPLATE ----------------
DARK_TEMPLATE = dict(
    layout=go.Layout(
        paper_bgcolor="#0f1117",
        plot_bgcolor="#0f1117",
        font=dict(family="Lato, Calibri, sans-serif", color="#94a3b8", size=12),
        xaxis=dict(gridcolor="#1e2130", linecolor="#1e2130", zerolinecolor="#1e2130"),
        yaxis=dict(gridcolor="#1e2130", linecolor="#1e2130", zerolinecolor="#1e2130"),
        margin=dict(l=16, r=16, t=32, b=16),
        legend=dict(bgcolor="rgba(0,0,0,0)", bordercolor="#1e2130"),
        hoverlabel=dict(bgcolor="#13151f", bordercolor="#6366f1", font_color="#e2e8f0"),
    )
)

COLORS = ["#6366f1", "#8b5cf6", "#10b981", "#f59e0b", "#ec4899",
          "#3b82f6", "#14b8a6", "#f97316", "#a78bfa", "#34d399"]

# ---------------- CSS ----------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Nunito:wght@400;600;700;800&family=Lato:wght@300;400;700&display=swap');

*, *::before, *::after { box-sizing: border-box; }

html, body, [class*="css"], .main {
    font-family: 'Lato', 'Calibri', sans-serif;
    background-color: #0b0c10;
    color: #e2e8f0;
}

section[data-testid="stSidebar"] {
    background-color: #0f1117;
    border-right: 1px solid #1e2130;
    padding-top: 0 !important;
}
section[data-testid="stSidebar"] > div { padding-top: 0 !important; }

#MainMenu, footer, header { visibility: hidden; }
.block-container { padding-top: 0 !important; padding-bottom: 2rem; }

.sidebar-brand {
    background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 50%, #a78bfa 100%);
    padding: 28px 24px 22px;
    margin-bottom: 28px;
    position: relative;
    overflow: hidden;
}
.sidebar-brand::before {
    content:''; position:absolute; top:-30px; right:-30px;
    width:120px; height:120px; background:rgba(255,255,255,0.08); border-radius:50%;
}
.sidebar-brand h2 {
    font-family:'Nunito','Calibri',sans-serif; font-weight:800;
    font-size:18px; color:#fff; margin:0 0 4px; position:relative; z-index:1;
}
.sidebar-brand p {
    font-size:11px; color:rgba(255,255,255,0.75); margin:0;
    letter-spacing:0.5px; position:relative; z-index:1;
}

.sidebar-label {
    font-size:10px; font-weight:500; letter-spacing:1.8px; color:#4b5680;
    text-transform:uppercase; padding:0 0 8px; margin-bottom:4px;
    border-bottom:1px solid #1e2130;
}

.feature-pill {
    display:flex; align-items:center; gap:10px; padding:10px 14px;
    border-radius:8px; margin-bottom:6px; background:#13151f;
    border:1px solid #1e2130; font-size:12px; color:#94a3b8;
}
.feature-pill .dot { width:6px; height:6px; border-radius:50%; flex-shrink:0; }

[data-testid="stFileUploader"] {
    border:2px dashed #2a2d3e !important; border-radius:12px !important;
    background:#13151f !important; padding:12px !important;
}
[data-testid="stFileUploader"]:hover { border-color:#6366f1 !important; }

.page-header {
    padding:40px 40px 32px; border-bottom:1px solid #1e2130; margin-bottom:36px;
    background:linear-gradient(180deg,#0f1117 0%,#0b0c10 100%); position:relative; overflow:hidden;
}
.page-header::before {
    content:''; position:absolute; top:-80px; right:-80px;
    width:300px; height:300px;
    background:radial-gradient(circle,rgba(99,102,241,0.12) 0%,transparent 70%);
}
.page-header .eyebrow {
    font-size:10px; letter-spacing:3px; text-transform:uppercase;
    color:#6366f1; margin-bottom:12px; font-weight:500;
}
.page-header h1 {
    font-family:'Nunito','Calibri',sans-serif; font-weight:800;
    font-size:38px; letter-spacing:-1.2px; line-height:1.1;
    color:#f8fafc; margin:0 0 12px;
}
.page-header h1 span {
    background:linear-gradient(90deg,#818cf8,#a78bfa);
    -webkit-background-clip:text; -webkit-text-fill-color:transparent; background-clip:text;
}
.page-header p { color:#64748b; font-size:13px; margin:0; max-width:480px; line-height:1.6; }

.section-title {
    font-family:'Nunito','Calibri',sans-serif; font-weight:700;
    font-size:13px; letter-spacing:0.5px; color:#94a3b8;
    text-transform:uppercase; margin-bottom:20px;
    display:flex; align-items:center; gap:10px;
}
.section-title::after {
    content:''; flex:1; height:1px;
    background:linear-gradient(90deg,#1e2130,transparent);
}

.metric-card {
    background:#0f1117; border:1px solid #1e2130; border-radius:14px;
    padding:24px 20px; position:relative; overflow:hidden;
    transition:border-color 0.2s ease, transform 0.2s ease;
}
.metric-card:hover { border-color:#6366f1; transform:translateY(-2px); }
.metric-card::before {
    content:''; position:absolute; top:0; left:0; right:0;
    height:2px; border-radius:14px 14px 0 0;
}
.metric-card.c1::before { background:linear-gradient(90deg,#6366f1,#818cf8); }
.metric-card.c2::before { background:linear-gradient(90deg,#10b981,#34d399); }
.metric-card.c3::before { background:linear-gradient(90deg,#8b5cf6,#a78bfa); }
.metric-card.c4::before { background:linear-gradient(90deg,#f59e0b,#fbbf24); }
.metric-card .icon { font-size:20px; margin-bottom:16px; display:block; opacity:0.85; }
.metric-card .value {
    font-family:'Nunito','Calibri',sans-serif; font-weight:800;
    font-size:36px; color:#f8fafc; line-height:1; margin-bottom:6px;
}
.metric-card .label { font-size:11px; color:#4b5680; letter-spacing:0.8px; text-transform:uppercase; }

.panel {
    background:#0f1117; border:1px solid #1e2130; border-radius:16px;
    padding:28px; margin-bottom:24px; position:relative; overflow:hidden;
}
.panel::before {
    content:''; position:absolute; top:0; left:0; right:0; height:1px;
    background:linear-gradient(90deg,transparent,rgba(99,102,241,0.3),transparent);
}
.chart-title {
    font-family:'Nunito','Calibri',sans-serif; font-weight:700;
    font-size:14px; color:#94a3b8; margin-bottom:16px;
    display:flex; align-items:center; gap:8px;
}

.empty-state {
    background:#0f1117; border:2px dashed #1e2130; border-radius:20px;
    padding:64px 40px; text-align:center; margin:40px 0;
}
.empty-state .emoji { font-size:52px; margin-bottom:20px; display:block; }
.empty-state h3 {
    font-family:'Nunito','Calibri',sans-serif; font-weight:700;
    font-size:22px; color:#e2e8f0; margin-bottom:10px;
}
.empty-state p { color:#4b5680; font-size:13px; max-width:380px; margin:0 auto 28px; line-height:1.7; }

.feature-list {
    display:flex; flex-wrap:wrap; gap:10px; justify-content:center;
    list-style:none; padding:0;
}
.feature-list li {
    background:#13151f; border:1px solid #1e2130; border-radius:8px;
    padding:8px 16px; font-size:12px; color:#818cf8;
}

[data-testid="stDataFrame"] { border-radius:10px; overflow:hidden; border:1px solid #1e2130 !important; }
[data-testid="stExpander"] { background:#0f1117 !important; border:1px solid #1e2130 !important; border-radius:12px !important; }
[data-testid="stExpander"] summary { color:#94a3b8 !important; font-size:13px !important; }

::-webkit-scrollbar { width:6px; height:6px; }
::-webkit-scrollbar-track { background:#0b0c10; }
::-webkit-scrollbar-thumb { background:#1e2130; border-radius:3px; }
::-webkit-scrollbar-thumb:hover { background:#6366f1; }
</style>
""", unsafe_allow_html=True)

# ---------------- SIDEBAR ----------------
st.sidebar.markdown("""
<div class="sidebar-brand">
    <h2>📄 NLP Analyzer</h2>
    <p>Powered by Natural Language Processing</p>
</div>
""", unsafe_allow_html=True)

st.sidebar.markdown('<div class="sidebar-label">Upload Document</div>', unsafe_allow_html=True)
uploaded_file = st.sidebar.file_uploader(
    "Drop a file or click to browse",
    type=["txt", "pdf", "docx"],
    label_visibility="collapsed"
)

st.sidebar.markdown("""
<br>
<div class="sidebar-label">Capabilities</div>
<div class="feature-pill"><span class="dot" style="background:#6366f1"></span> Text Extraction</div>
<div class="feature-pill"><span class="dot" style="background:#10b981"></span> Tokenization</div>
<div class="feature-pill"><span class="dot" style="background:#8b5cf6"></span> TF-IDF Keywords</div>
<div class="feature-pill"><span class="dot" style="background:#f59e0b"></span> Extractive Summary</div>
""", unsafe_allow_html=True)

# ---------------- HEADER ----------------
st.markdown("""
<div class="page-header">
    <div class="eyebrow">● Document Intelligence</div>
    <h1>NLP <span>Document</span> Analyzer</h1>
    <p>Upload any document to instantly extract structure, keywords, and meaning using natural language processing.</p>
</div>
""", unsafe_allow_html=True)

# ---------------- EMPTY STATE ----------------
if not uploaded_file:
    st.markdown("""
    <div class="empty-state">
        <span class="emoji">🗂</span>
        <h3>No document uploaded yet</h3>
        <p>Upload a TXT, PDF, or DOCX file from the sidebar to begin analysis. Results appear instantly.</p>
        <ul class="feature-list">
            <li>📊 Word Statistics</li>
            <li>🔑 Keyword Extraction</li>
            <li>📈 Frequency Analysis</li>
            <li>📝 Auto Summary</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)
    st.stop()

# ---------------- PROCESS DOCUMENT ----------------
with st.spinner("Analyzing document…"):
    file_type    = uploaded_file.name.split(".")[-1]
    raw_text     = extract_text(uploaded_file, file_type)

    if raw_text.strip() == "":
        st.error("The uploaded document contains no readable text.")
        st.stop()

    cleaned_text = preprocess_text(raw_text)
    token_data   = tokenize_text(cleaned_text)
    keywords     = extract_keywords(cleaned_text)
    summary      = summarize_text(raw_text)

# ── File badge ──
st.markdown(f"""
<div style="display:inline-flex;align-items:center;gap:8px;background:#13151f;border:1px solid #1e2130;
border-radius:8px;padding:8px 16px;margin-bottom:28px;font-size:12px;color:#818cf8;">
    📎 &nbsp;<strong style="color:#e2e8f0;">{uploaded_file.name}</strong>
    &nbsp;·&nbsp; {file_type.upper()}
</div>
""", unsafe_allow_html=True)

# ---------------- METRIC CARDS ----------------
st.markdown('<div class="section-title">Overview</div>', unsafe_allow_html=True)

c1, c2, c3, c4 = st.columns(4)
with c1:
    st.markdown(f"""<div class="metric-card c1"><span class="icon">🔤</span>
    <div class="value">{token_data['total_tokens']:,}</div><div class="label">Total Words</div></div>""",
    unsafe_allow_html=True)
with c2:
    st.markdown(f"""<div class="metric-card c2"><span class="icon">✨</span>
    <div class="value">{token_data['unique_tokens']:,}</div><div class="label">Unique Words</div></div>""",
    unsafe_allow_html=True)
with c3:
    st.markdown(f"""<div class="metric-card c3"><span class="icon">🔑</span>
    <div class="value">{len(keywords)}</div><div class="label">Keywords</div></div>""",
    unsafe_allow_html=True)
with c4:
    st.markdown(f"""<div class="metric-card c4"><span class="icon">📝</span>
    <div class="value">{len(summary.split('.'))}</div><div class="label">Summary Lines</div></div>""",
    unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ================================================================
# CHARTS
# ================================================================

# ── Prepare data ──
top10_df = pd.DataFrame(token_data["word_freq"].most_common(10), columns=["Word", "Frequency"])
kw_df    = pd.DataFrame(keywords, columns=["Keyword", "Score"])
total    = token_data["total_tokens"]
unique   = token_data["unique_tokens"]
repeated = total - unique

all_words  = [w for w, _ in token_data["word_freq"].items()]
len_counts = Counter(len(w) for w in all_words)
len_df     = pd.DataFrame(sorted(len_counts.items()), columns=["Length", "Count"])

# ── ROW 1 — Bar + Donut ──
st.markdown('<div class="section-title">Word Analysis</div>', unsafe_allow_html=True)
col_bar, col_donut = st.columns([3, 2], gap="large")

with col_bar:
    st.markdown('<div class="panel"><div class="chart-title">📊 Top 10 Word Frequencies</div>', unsafe_allow_html=True)
    fig_bar = go.Figure(go.Bar(
        x=top10_df["Word"], y=top10_df["Frequency"],
        marker=dict(color=top10_df["Frequency"],
                    colorscale=[[0,"#3730a3"],[0.5,"#6366f1"],[1,"#a78bfa"]],
                    line=dict(width=0)),
        hovertemplate="<b>%{x}</b><br>Count: %{y}<extra></extra>",
    ))
    fig_bar.update_layout(**DARK_TEMPLATE["layout"].to_plotly_json(),
                          height=280, xaxis_title=None, yaxis_title="Count", bargap=0.3)
    st.plotly_chart(fig_bar, use_container_width=True, theme=None)
    st.markdown('</div>', unsafe_allow_html=True)

with col_donut:
    st.markdown('<div class="panel"><div class="chart-title">🍩 Vocabulary Composition</div>', unsafe_allow_html=True)
    fig_donut = go.Figure(go.Pie(
        labels=["Unique Words", "Repeated Words"],
        values=[unique, repeated], hole=0.62,
        marker=dict(colors=["#6366f1","#1e2130"], line=dict(color="#0b0c10", width=3)),
        textinfo="percent",
        hovertemplate="<b>%{label}</b><br>%{value:,} words (%{percent})<extra></extra>",
    ))
    fig_donut.add_annotation(
        text=f"<b>{unique:,}</b><br><span style='font-size:11px'>unique</span>",
        x=0.5, y=0.5, showarrow=False,
        font=dict(size=18, color="#f8fafc", family="Nunito, Calibri, sans-serif"),
        align="center",
    )
    # Fix: override legend separately to avoid duplicate keyword error
    donut_layout = DARK_TEMPLATE["layout"].to_plotly_json()
    donut_layout["legend"] = dict(orientation="h", yanchor="bottom", y=-0.15, xanchor="center", x=0.5)
    fig_donut.update_layout(**donut_layout, height=280, showlegend=True)
    st.plotly_chart(fig_donut, use_container_width=True, theme=None)
    st.markdown('</div>', unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── ROW 2 — Word Length Histogram + Keyword Scores ──
st.markdown('<div class="section-title">Deep Insights</div>', unsafe_allow_html=True)
col_hist, col_kw = st.columns([1, 1], gap="large")

with col_hist:
    st.markdown('<div class="panel"><div class="chart-title">📏 Word Length Distribution</div>', unsafe_allow_html=True)
    fig_hist = go.Figure(go.Bar(
        x=len_df["Length"], y=len_df["Count"],
        marker=dict(color=len_df["Count"],
                    colorscale=[[0,"#064e3b"],[0.5,"#10b981"],[1,"#6ee7b7"]],
                    line=dict(width=0)),
        hovertemplate="Length %{x} chars<br>Count: %{y}<extra></extra>",
    ))
    fig_hist.update_layout(**DARK_TEMPLATE["layout"].to_plotly_json(),
                           height=270, xaxis_title="Characters", yaxis_title="# Words", bargap=0.15)
    st.plotly_chart(fig_hist, use_container_width=True, theme=None)
    st.markdown('</div>', unsafe_allow_html=True)

with col_kw:
    st.markdown('<div class="panel"><div class="chart-title">🔑 Keyword TF-IDF Scores</div>', unsafe_allow_html=True)
    top_kw = kw_df.head(10).sort_values("Score")
    fig_kw = go.Figure(go.Bar(
        x=top_kw["Score"], y=top_kw["Keyword"], orientation="h",
        marker=dict(color=top_kw["Score"],
                    colorscale=[[0,"#4c1d95"],[0.5,"#8b5cf6"],[1,"#ddd6fe"]],
                    line=dict(width=0)),
        hovertemplate="<b>%{y}</b><br>Score: %{x:.4f}<extra></extra>",
    ))
    kw_layout = DARK_TEMPLATE["layout"].to_plotly_json()
    kw_layout["yaxis"] = dict(tickfont=dict(size=11), gridcolor="#1e2130")
    fig_kw.update_layout(**kw_layout, height=270, xaxis_title="TF-IDF Score", yaxis_title=None)
    st.plotly_chart(fig_kw, use_container_width=True, theme=None)
    st.markdown('</div>', unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── ROW 3 — Keywords Table + Summary ──
st.markdown('<div class="section-title">Insights</div>', unsafe_allow_html=True)
left, right = st.columns([1, 1], gap="large")

with left:
    st.markdown('<div class="panel"><div class="chart-title">🔑 Extracted Keywords</div></div>', unsafe_allow_html=True)
    display_kw = kw_df.copy()
    display_kw["Score"] = display_kw["Score"].map(lambda x: f"{x:.4f}")
    st.dataframe(display_kw, use_container_width=True, hide_index=True)

with right:
    st.markdown('<div class="panel"><div class="chart-title">📝 Document Summary</div></div>', unsafe_allow_html=True)
    st.markdown(f"""
    <div style="background:#13151f;border:1px solid #1e2130;border-radius:10px;
    padding:20px;font-size:13px;color:#94a3b8;line-height:1.8;font-family:'Lato','Calibri',sans-serif;">
        {summary}
    </div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ---------------- ORIGINAL TEXT ----------------
with st.expander("🗒  View Original Text"):
    st.markdown(f"""
    <div style="background:#0b0c10;border-radius:8px;padding:20px;font-size:12px;
    color:#64748b;line-height:1.8;font-family:'Lato','Calibri',sans-serif;
    max-height:400px;overflow-y:auto;white-space:pre-wrap;">
{raw_text[:5000]}{"…" if len(raw_text) > 5000 else ""}
    </div>""", unsafe_allow_html=True)