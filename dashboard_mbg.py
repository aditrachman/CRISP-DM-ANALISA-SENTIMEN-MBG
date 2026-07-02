"""
Dashboard Analisis Sentimen MBG
CRISP-DM Framework — Data Mining SMT 4
Tailwind CSS + Dark Mode
"""
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os

BASE = os.path.dirname(os.path.abspath(__file__))

st.set_page_config(
    page_title="Analisis Sentimen MBG",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Tailwind CSS + Dark Mode Styles ──
st.markdown("""<script src="https://cdn.tailwindcss.com"></script>""", unsafe_allow_html=True)
st.markdown("""
<style>
    /* ── Global Dark Mode ── */
    .stApp {
        background: #0f172a !important;
    }
    .stApp > header {
        background: transparent !important;
    }
    /* Scrollbar */
    ::-webkit-scrollbar { width: 6px; }
    ::-webkit-scrollbar-track { background: #1e293b; }
    ::-webkit-scrollbar-thumb { background: #475569; border-radius: 8px; }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f172a 0%, #1e293b 100%) !important;
        border-right: 1px solid #1e293b;
    }
    section[data-testid="stSidebar"] .stMarkdown {
        color: #f1f5f9;
    }

    /* Cards — Tailwind-like glassmorphism */
    .tw-card {
        background: linear-gradient(135deg, rgba(30,41,59,0.8), rgba(15,23,42,0.6));
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        border: 1px solid rgba(148,163,184,0.1);
        border-radius: 16px;
        padding: 24px;
        box-shadow: 0 4px 24px rgba(0,0,0,0.3);
        transition: all 0.2s ease;
    }
    .tw-card:hover {
        border-color: rgba(129,140,248,0.3);
        box-shadow: 0 8px 32px rgba(129,140,248,0.1);
    }
    .tw-card-accent {
        border-left: 4px solid #818cf8;
    }

    /* Metric display */
    .metric-value {
        font-size: 2.5rem;
        font-weight: 700;
        background: linear-gradient(135deg, #818cf8, #c084fc);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        line-height: 1.2;
    }
    .metric-value-green {
        background: linear-gradient(135deg, #34d399, #10b981);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }
    .metric-value-red {
        background: linear-gradient(135deg, #f87171, #ef4444);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }
    .metric-label {
        font-size: 0.85rem;
        color: #94a3b8;
        font-weight: 500;
        letter-spacing: 0.02em;
        text-transform: uppercase;
    }

    /* Headers */
    .tw-title {
        font-size: 2rem;
        font-weight: 700;
        background: linear-gradient(135deg, #f1f5f9, #818cf8);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin-bottom: 0.5rem;
    }
    .tw-subtitle {
        color: #94a3b8;
        font-size: 0.95rem;
        margin-bottom: 1.5rem;
    }
    .tw-section {
        font-size: 1.25rem;
        font-weight: 600;
        color: #e2e8f0;
        border-left: 4px solid #818cf8;
        padding-left: 14px;
        margin: 28px 0 16px 0;
    }

    /* Dataframes */
    [data-testid="stDataFrame"] {
        background: transparent !important;
    }
    [data-testid="stDataFrame"] div[data-testid="stTable"] {
        background: #1e293b !important;
        border-radius: 12px;
        border: 1px solid #334155;
    }

    /* Expander */
    .streamlit-expanderHeader {
        background: #1e293b !important;
        border-radius: 10px !important;
        border: 1px solid #334155 !important;
        color: #e2e8f0 !important;
    }
    .streamlit-expanderContent {
        background: #1e293b !important;
        border-radius: 0 0 10px 10px !important;
        border: 1px solid #334155 !important;
        border-top: none !important;
    }

    /* Tabs / Radio */
    .stRadio label {
        color: #cbd5e1 !important;
    }
    .stRadio label:hover {
        color: #818cf8 !important;
    }

    /* Buttons */
    .stButton button {
        background: linear-gradient(135deg, #818cf8, #6366f1) !important;
        color: white !important;
        border: none !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
        transition: all 0.2s !important;
    }
    .stButton button:hover {
        transform: translateY(-1px);
        box-shadow: 0 4px 16px rgba(129,140,248,0.4) !important;
    }

    /* Info / Warning boxes */
    .stAlert {
        background: #1e293b !important;
        border: 1px solid #334155 !important;
        color: #e2e8f0 !important;
        border-radius: 12px !important;
    }

    /* Select / Multiselect */
    div[data-baseweb="select"] {
        background: #1e293b !important;
        border-radius: 10px !important;
        border-color: #334155 !important;
    }

    /* Links */
    a { color: #818cf8 !important; }
    a:hover { color: #a5b4fc !important; }

    /* Number input */
    input[type="number"] {
        background: #1e293b !important;
        border: 1px solid #334155 !important;
        border-radius: 10px !important;
        color: #f1f5f9 !important;
    }

    /* Divider */
    hr {
        border-color: #334155 !important;
        opacity: 0.5;
    }

    /* Caption */
    .stCaption {
        color: #64748b !important;
    }

    /* Badge */
    .badge {
        display: inline-block;
        padding: 2px 12px;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
        letter-spacing: 0.02em;
    }
    .badge-pos { background: rgba(52,211,153,0.15); color: #34d399; border: 1px solid rgba(52,211,153,0.3); }
    .badge-net { background: rgba(148,163,184,0.15); color: #94a3b8; border: 1px solid rgba(148,163,184,0.3); }
    .badge-neg { background: rgba(239,68,68,0.15); color: #f87171; border: 1px solid rgba(239,68,68,0.3); }

    /* Table styling */
    table {
        background: #1e293b !important;
        border-radius: 12px !important;
        overflow: hidden;
    }
    th {
        background: #334155 !important;
        color: #e2e8f0 !important;
        font-weight: 600 !important;
    }
    td {
        background: #1e293b !important;
        color: #cbd5e1 !important;
        border-bottom: 1px solid #334155 !important;
    }

    /* Fix padding */
    .block-container {
        padding-top: 1.5rem !important;
        padding-bottom: 2rem !important;
    }

    /* Tooltip */
    .tw-tip {
        font-size: 0.8rem;
        color: #64748b;
        font-style: italic;
    }
</style>
""", unsafe_allow_html=True)


# ── Plotly Dark Theme ──
PLOTLY_BASE = {
    'paper_bgcolor': 'rgba(0,0,0,0)',
    'plot_bgcolor': 'rgba(0,0,0,0)',
    'font': {'color': '#cbd5e1', 'family': 'Inter, system-ui, sans-serif'},
    'title': {'font': {'color': '#f1f5f9', 'size': 16}, 'x': 0, 'xanchor': 'left'},
    'xaxis': {
        'gridcolor': '#1e293b', 'zerolinecolor': '#334155',
        'tickfont': {'color': '#94a3b8'}, 'title': {'font': {'color': '#94a3b8'}}
    },
    'yaxis': {
        'gridcolor': '#1e293b', 'zerolinecolor': '#334155',
        'tickfont': {'color': '#94a3b8'}, 'title': {'font': {'color': '#94a3b8'}}
    },
    'hoverlabel': {
        'bgcolor': '#1e293b', 'font': {'color': '#f1f5f9'},
        'bordercolor': '#334155'
    },
    'margin': {'t': 30, 'b': 30, 'l': 40, 'r': 20},
}

def layout(**kw):
    """Merge PLOTLY_BASE with overrides — avoids duplicate kwarg conflicts."""
    d = dict(PLOTLY_BASE)
    d.update(kw)
    return d

COLORS = {'positif': '#34d399', 'netral': '#94a3b8', 'negatif': '#f87171'}
COLORS_DISCRETE = ['#818cf8', '#34d399', '#fbbf24', '#f87171', '#60a5fa', '#a78bfa']


# ── Load Data ──
@st.cache_data
def load_data():
    df = pd.read_csv(os.path.join(BASE, "DatasetMBG_labeled.csv"), dtype=str)
    df['created_at_dt'] = pd.to_datetime(
        df['created_at'], format='%a %b %d %H:%M:%S %z %Y', utc=True, errors='coerce'
    )
    df['date'] = df['created_at_dt'].dt.date
    return df

@st.cache_data
def load_model_comparison():
    return pd.read_csv(os.path.join(BASE, "perbandingan_model.csv"))

df = load_data()
df_models = load_model_comparison()

total_tweets = len(df)
sentiment_counts = df['sentimen'].value_counts()
pct_pos = sentiment_counts.get('positif', 0) / total_tweets * 100
pct_net = sentiment_counts.get('netral', 0) / total_tweets * 100
pct_neg = sentiment_counts.get('negatif', 0) / total_tweets * 100
best_model = df_models.loc[df_models['F1-Score (macro)'].idxmax()]
date_min = df['date'].min()
date_max = df['date'].max()
total_days = (date_max - date_min).days


# ── Sidebar ──
with st.sidebar:
    st.markdown("""
    <div class="flex items-center gap-3 mb-6 mt-2">
        <div class="w-10 h-10 rounded-xl bg-gradient-to-br from-indigo-400 to-purple-500 flex items-center justify-center text-white text-lg font-bold">📊</div>
        <div>
            <div class="text-white font-bold text-lg leading-tight">Analisis Sentimen</div>
            <div class="text-indigo-300 text-xs font-medium">Program MBG</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <nav class="space-y-1">
    """, unsafe_allow_html=True)

    menu = st.radio(
        "Menu",
        ["🏠 Overview", "📈 Distribusi Sentimen", "🤖 Performa Model",
         "🔍 Confusion Matrix", "☁️ Wordcloud", "📋 Data Explorer", "📝 Insights"],
        label_visibility="collapsed",
    )

    st.markdown("</nav>", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown(f"""
    <div class="text-slate-400 text-xs space-y-1">
        <div class="flex justify-between"><span>Dataset</span><span class="text-white font-medium">{total_tweets:,} tweet</span></div>
        <div class="flex justify-between"><span>Periode</span><span class="text-white font-medium">{total_days} hari</span></div>
        <div class="flex justify-between"><span>Model Terbaik</span><span class="text-indigo-400 font-medium">{best_model['Model']}</span></div>
        <div class="flex justify-between"><span>F1-Score</span><span class="text-white font-medium">{best_model['F1-Score (macro)']:.2%}</span></div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("---")
    st.markdown('<div class="text-slate-600 text-xs text-center italic">CRISP-DM • Data Mining SMT 4</div>', unsafe_allow_html=True)


# ================================================================
# HELPERS
# ================================================================
def make_metric(value, label, gradient=""):
    grad_class = f"metric-value-{gradient}" if gradient else ""
    return f"""
    <div class="tw-card text-center">
        <div class="metric-value {grad_class}">{value}</div>
        <div class="metric-label mt-1">{label}</div>
    </div>
    """

def make_badge(sentimen):
    m = {'positif': 'badge-pos', 'netral': 'badge-net', 'negatif': 'badge-neg'}
    return f'<span class="badge {m.get(sentimen, "badge-net")}">{sentimen}</span>'


# ================================================================
# PAGE: OVERVIEW
# ================================================================
if menu == "🏠 Overview":
    st.markdown('<div class="tw-title">📊 Dashboard Analisis Sentimen MBG</div>', unsafe_allow_html=True)
    st.markdown('<div class="tw-subtitle">Program <strong>Makan Bergizi Gratis</strong> — Analisis opini publik dari Twitter/X menggunakan framework CRISP-DM dengan 4 algoritma Machine Learning.</div>', unsafe_allow_html=True)

    st.markdown("---")

    # Top metrics
    cols = st.columns(4)
    with cols[0]: st.markdown(make_metric(f"{total_tweets:,}", "Total Tweet Dianalisis"), unsafe_allow_html=True)
    with cols[1]: st.markdown(make_metric(f"{total_days}", "Hari Analisis", "green"), unsafe_allow_html=True)
    with cols[2]: st.markdown(make_metric(f"{pct_pos:.1f}%", "Sentimen Positif", "green"), unsafe_allow_html=True)
    with cols[3]: st.markdown(make_metric(f"🏆 {best_model['Model']}", f"F1: {best_model['F1-Score (macro)']:.2%}"), unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    col_a, col_b = st.columns([1.2, 1])

    with col_a:
        st.markdown('<div class="tw-section">🌸 Distribusi Sentimen</div>', unsafe_allow_html=True)
        fig = px.pie(
            names=sentiment_counts.index,
            values=sentiment_counts.values,
            color=sentiment_counts.index,
            color_discrete_map=COLORS,
            hole=0.45,
        )
        fig.update_traces(
            textinfo='label+percent', textfont_size=14,
            marker=dict(line=dict(color='#0f172a', width=3)),
            hovertemplate='<b>%{label}</b><br>%{value} tweet (%{percent})<extra></extra>',
        )
        fig.update_layout(**layout(height=360, showlegend=False))
        st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': False})

    with col_b:
        st.markdown('<div class="tw-section">📈 Tren Sentimen Harian</div>', unsafe_allow_html=True)
        daily = df.groupby(['date', 'sentimen']).size().reset_index(name='count')
        fig2 = px.area(
            daily, x='date', y='count', color='sentimen',
            color_discrete_map=COLORS,
            line_group='sentimen',
        )
        fig2.update_layout(**layout(
            height=360,
            legend=dict(orientation='h', y=1.12, x=0, xanchor='left'),
            xaxis_title=None, yaxis_title='Jumlah Tweet',
        ))
        fig2.update_traces(opacity=0.85)
        st.plotly_chart(fig2, use_container_width=True, config={'displayModeBar': False})

    # Detail table
    with st.expander("📋 Detail Distribusi Sentimen"):
        dist_df = sentiment_counts.reset_index()
        dist_df.columns = ['Sentimen', 'Jumlah']
        dist_df['Persentase'] = (dist_df['Jumlah'] / total_tweets * 100).round(1).astype(str) + '%'
        dist_df['Visual'] = dist_df['Sentimen'].map(lambda x: '🟢' if x == 'positif' else '🔴' if x == 'negatif' else '⚪')
        st.dataframe(dist_df[['Visual', 'Sentimen', 'Jumlah', 'Persentase']], use_container_width=True, hide_index=True)


# ================================================================
# PAGE: SENTIMENT DISTRIBUTION
# ================================================================
elif menu == "📈 Distribusi Sentimen":
    st.markdown('<div class="tw-title">📈 Distribusi Sentimen</div>', unsafe_allow_html=True)
    st.markdown('<div class="tw-subtitle">Visualisasi distribusi opini publik terhadap program <strong>Makan Bergizi Gratis</strong> dari Twitter/X.</div>', unsafe_allow_html=True)
    st.markdown("---")

    col1, col2 = st.columns([1, 1.3])
    with col1:
        st.markdown('<div class="tw-section">🥧 Proporsi Sentimen</div>', unsafe_allow_html=True)
        fig = px.pie(
            names=sentiment_counts.index,
            values=sentiment_counts.values,
            color=sentiment_counts.index,
            color_discrete_map=COLORS,
            hole=0.4,
        )
        fig.update_traces(
            textinfo='label+percent', textfont_size=15,
            marker=dict(line=dict(color='#0f172a', width=3)),
            hovertemplate='<b>%{label}</b><br>%{value} tweet (%{percent})<extra></extra>',
        )
        fig.update_layout(**layout(height=420, showlegend=False))
        st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': False})

    with col2:
        st.markdown('<div class="tw-section">📊 Jumlah per Sentimen</div>', unsafe_allow_html=True)
        fig2 = px.bar(
            x=sentiment_counts.index,
            y=sentiment_counts.values,
            color=sentiment_counts.index,
            color_discrete_map=COLORS,
            text=sentiment_counts.values,
        )
        fig2.update_traces(
            textposition='outside', textfont_size=16,
            marker=dict(line=dict(color='#0f172a', width=2)),
            hovertemplate='<b>%{x}</b><br>%{y} tweet<extra></extra>',
        )
        fig2.update_layout(**layout(
            height=420,
            showlegend=False, xaxis_title=None, yaxis_title='Jumlah Tweet',
        ))
        st.plotly_chart(fig2, use_container_width=True, config={'displayModeBar': False})

    st.markdown("---")
    st.markdown('<div class="tw-section">📅 Tren Sentimen Harian (35 Hari)</div>', unsafe_allow_html=True)
    daily = df.groupby(['date', 'sentimen']).size().reset_index(name='count')
    fig3 = px.bar(
        daily, x='date', y='count', color='sentimen',
        color_discrete_map=COLORS,
        barmode='stack',
    )
    fig3.update_layout(**layout(
        height=420,
        xaxis_title='Tanggal', yaxis_title='Jumlah Tweet',
        legend=dict(orientation='h', y=1.08, x=0.5, xanchor='center'),
        hovermode='x unified',
    ))
    st.plotly_chart(fig3, use_container_width=True, config={'displayModeBar': False})

    st.markdown("---")
    st.markdown('<div class="tw-section">📋 Statistik Harian</div>', unsafe_allow_html=True)
    daily_stats = df.groupby('date').agg(
        Total=('sentimen', 'count'),
        Positif=('sentimen', lambda x: (x == 'positif').sum()),
        Netral=('sentimen', lambda x: (x == 'netral').sum()),
        Negatif=('sentimen', lambda x: (x == 'negatif').sum()),
    ).reset_index()
    daily_stats['Positif %'] = (daily_stats['Positif'] / daily_stats['Total'] * 100).round(1).astype(str) + '%'
    st.dataframe(
        daily_stats.sort_values('date', ascending=False).style
        .map(lambda v: 'color: #34d399' if isinstance(v, str) and '%' in v and float(v.replace('%','')) > 70 else ''),
        use_container_width=True, hide_index=True,
    )


# ================================================================
# PAGE: MODEL PERFORMANCE
# ================================================================
elif menu == "🤖 Performa Model":
    st.markdown('<div class="tw-title">🤖 Perbandingan Performa Model</div>', unsafe_allow_html=True)
    st.markdown('<div class="tw-subtitle">Empat algoritma ML dibandingkan — <strong>Naive Bayes, SVM (Linear), Logistic Regression, Random Forest</strong></div>', unsafe_allow_html=True)
    st.markdown("---")

    # Highlight card: Best model
    st.markdown(f"""
    <div class="tw-card tw-card-accent mb-6">
        <div class="flex items-center justify-between">
            <div>
                <div class="text-indigo-400 text-sm font-semibold uppercase tracking-wider">🏆 Model Terbaik</div>
                <div class="text-white text-2xl font-bold mt-1">{best_model['Model']}</div>
                <div class="text-slate-400 text-sm mt-1">Keseimbangan precision-recall terbaik untuk semua kelas sentimen</div>
            </div>
            <div class="flex gap-6">
                <div class="text-center">
                    <div class="text-indigo-400 text-2xl font-bold">{best_model['Accuracy']:.2%}</div>
                    <div class="text-slate-500 text-xs">Accuracy</div>
                </div>
                <div class="text-center">
                    <div class="text-green-400 text-2xl font-bold">{best_model['F1-Score (macro)']:.2%}</div>
                    <div class="text-slate-500 text-xs">F1-Score</div>
                </div>
                <div class="text-center">
                    <div class="text-yellow-400 text-2xl font-bold">{best_model['ROC-AUC']:.2%}</div>
                    <div class="text-slate-500 text-xs">ROC-AUC</div>
                </div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns([1, 1.3])
    with col1:
        st.markdown('<div class="tw-section">📊 Tabel Perbandingan</div>', unsafe_allow_html=True)
        display = df_models.copy()
        for c in ['Accuracy', 'Precision (macro)', 'Recall (macro)', 'F1-Score (macro)', 'ROC-AUC']:
            display[c] = display[c].apply(lambda x: f"{x:.2%}")
        display['Rank'] = range(1, len(display)+1)
        display = display[['Rank', 'Model', 'Accuracy', 'F1-Score (macro)', 'ROC-AUC']]
        st.dataframe(display, use_container_width=True, hide_index=True)

    with col2:
        st.markdown('<div class="tw-section">📊 Visualisasi Metrik</div>', unsafe_allow_html=True)
        metrics_to_plot = ['Accuracy', 'F1-Score (macro)', 'ROC-AUC']
        df_melt = df_models.melt(id_vars='Model', value_vars=metrics_to_plot, var_name='Metric', value_name='Score')
        fig = px.bar(
            df_melt, x='Model', y='Score', color='Metric', barmode='group',
            text_auto='.2%',
            color_discrete_sequence=['#818cf8', '#34d399', '#fbbf24'],
        )
        fig.update_traces(textfont_size=11)
        fig.update_layout(**layout(
            height=350,
            yaxis_title='Score', yaxis=dict(tickformat='.0%'),
            legend=dict(orientation='h', y=1.08, x=0.5, xanchor='center'),
        ))
        st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': False})

    st.markdown("---")
    st.markdown('<div class="tw-section">📋 Analisis per Model</div>', unsafe_allow_html=True)

    cm_data = {
        'Naive Bayes': {'acc': 0.7892, 'note': 'Terendah — asumsi independensi fitur tidak terpenuhi pada data teks. Cocok sebagai baseline.'},
        'SVM (Linear)': {'acc': 0.8328, 'note': '🏆 Terbaik — F1 tertinggi (0.613) dan ROC-AUC tertinggi (0.923). Paling optimal untuk klasifikasi teks.'},
        'Logistic Regression': {'acc': 0.8358, 'note': 'Akurasi tertinggi (83.58%), tapi F1 lebih rendah dari SVM. Model stabil dan interpretable.'},
        'Random Forest': {'acc': 0.8328, 'note': 'Akurasi setara SVM, tapi F1 lebih rendah. Kurang optimal untuk data teks sparse berdimensi tinggi.'},
    }
    for name, info in cm_data.items():
        with st.expander(f"{'🏆 ' if 'SVM' in name else ''}{name} — Accuracy: {info['acc']:.2%}"):
            st.markdown(f"<div class='text-slate-300'>{info['note']}</div>", unsafe_allow_html=True)


# ================================================================
# PAGE: CONFUSION MATRIX
# ================================================================
elif menu == "🔍 Confusion Matrix":
    st.markdown('<div class="tw-title">🔍 Confusion Matrix</div>', unsafe_allow_html=True)
    st.markdown('<div class="tw-subtitle">Matriks prediksi vs aktual untuk keempat algoritma — evaluasi kemampuan klasifikasi per kelas sentimen.</div>', unsafe_allow_html=True)
    st.markdown("---")

    if os.path.exists(os.path.join(BASE, "confusion_matrix_all.png")):
        st.image(os.path.join(BASE, "confusion_matrix_all.png"), use_container_width=True)
    else:
        st.warning("File confusion_matrix_all.png tidak ditemukan.")

    st.markdown("---")
    st.markdown('<div class="tw-section">📋 Interpretasi — SVM (Model Terbaik)</div>', unsafe_allow_html=True)

    col1, col2 = st.columns([1, 1.5])
    with col1:
        st.markdown("""
        <div class="tw-card">
            <table class="w-full text-sm">
                <thead><tr><th>Aktual ↓</th><th>Positif</th><th>Netral</th><th>Negatif</th></tr></thead>
                <tbody>
                    <tr><td><b>Positif (478)</b></td><td class="text-green-400 font-bold">445 ✅</td><td class="text-red-400">24 ❌</td><td class="text-red-400">9 ❌</td></tr>
                    <tr><td><b>Netral (138)</b></td><td class="text-red-400">49 ❌</td><td class="text-green-400 font-bold">75 ✅</td><td class="text-red-400">14 ❌</td></tr>
                    <tr><td><b>Negatif (48)</b></td><td class="text-red-400">11 ❌</td><td class="text-red-400">4 ❌</td><td class="text-green-400 font-bold">33 ✅</td></tr>
                </tbody>
            </table>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="tw-card h-full flex flex-col justify-center">
            <div class="space-y-4">
                <div class="flex items-center gap-3">
                    <div class="w-2 h-2 rounded-full bg-green-400"></div>
                    <div><span class="text-green-400 font-bold">93.1%</span> <span class="text-slate-300">Positif terdeteksi benar — sangat baik</span></div>
                </div>
                <div class="flex items-center gap-3">
                    <div class="w-2 h-2 rounded-full bg-yellow-400"></div>
                    <div><span class="text-yellow-400 font-bold">54.3%</span> <span class="text-slate-300">Netral — cukup banyak tertukar dengan positif (35.5%)</span></div>
                </div>
                <div class="flex items-center gap-3">
                    <div class="w-2 h-2 rounded-full bg-green-400"></div>
                    <div><span class="text-green-400 font-bold">68.8%</span> <span class="text-slate-300">Negatif — cukup baik, 22.9% salah sebagai positif</span></div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)


# ================================================================
# PAGE: WORDCLOUD
# ================================================================
elif menu == "☁️ Wordcloud":
    st.markdown('<div class="tw-title">☁️ Wordcloud per Sentimen</div>', unsafe_allow_html=True)
    st.markdown('<div class="tw-subtitle">Visualisasi kata yang paling sering muncul di setiap kelas sentimen — semakin besar kata, semakin sering muncul.</div>', unsafe_allow_html=True)
    st.markdown("---")

    if os.path.exists(os.path.join(BASE, "wordcloud_per_sentimen.png")):
        st.image(os.path.join(BASE, "wordcloud_per_sentimen.png"), use_container_width=True)
    else:
        st.warning("File wordcloud_per_sentimen.png tidak ditemukan.")

    st.markdown("---")

    cols = st.columns(3)
    insights = [
        ("🟢 Positif", "#34d399", [
            ("program", "gratis", "makan", "anak", "sekolah"),
            ("bergizi", "sehat", "presiden", "baik", "bagus"),
        ], "Masyarakat mengapresiasi program karena memberikan makanan bergizi gratis untuk anak sekolah."),
        ("🔴 Negatif", "#f87171", [
            ("program", "anggaran", "korupsi", "dana", "rakyat"),
            ("masalah", "gagal", "pemerintah", "susah", "macet"),
        ], "Kekhawatiran publik: potensi korupsi anggaran & masalah distribusi. Bersifat antisipatif karena data di bulan pertama."),
        ("⚪ Netral", "#94a3b8", [
            ("program", "makan", "gratis", "anak", "pemerintah"),
            ("hari", "lihat", "orang", "berita", "data"),
        ], "Tweet informatif/berita yang tidak mengandung opini kuat."),
    ]

    for col, (title, color, words, insight) in zip(cols, insights):
        with col:
            st.markdown(f"""
            <div class="tw-card h-full">
                <div class="text-{'' if 'Positif' in title else ''} font-bold text-lg mb-2" style="color: {color}">{title}</div>
                <div class="flex flex-wrap gap-2 mb-4">
                    {"".join(f'<span class="px-2 py-1 rounded-md text-xs font-medium" style="background: {color}20; color: {color}; border: 1px solid {color}30;">{w}</span>' for w in words[0])}
                </div>
                <div class="flex flex-wrap gap-2 mb-4">
                    {"".join(f'<span class="px-2 py-1 rounded-md text-xs font-medium" style="background: {color}20; color: {color}; border: 1px solid {color}30;">{w}</span>' for w in words[1])}
                </div>
                <div class="text-slate-400 text-xs leading-relaxed">{insight}</div>
            </div>
            """, unsafe_allow_html=True)


# ================================================================
# PAGE: DATA EXPLORER
# ================================================================
elif menu == "📋 Data Explorer":
    st.markdown('<div class="tw-title">📋 Data Explorer</div>', unsafe_allow_html=True)
    st.markdown('<div class="tw-subtitle">Jelajahi dataset <strong>{:,}</strong> tweet berlabel hasil analisis sentimen.</div>'.format(total_tweets), unsafe_allow_html=True)
    st.markdown("---")

    col_f1, col_f2 = st.columns([1, 1.5])
    with col_f1:
        sentiment_filter = st.multiselect(
            "🎯 Filter Sentimen",
            options=['positif', 'netral', 'negatif'],
            default=['positif', 'netral', 'negatif'],
        )
    with col_f2:
        search = st.text_input("🔍 Cari Teks", placeholder="Ketik kata kunci dalam tweet...")

    filtered = df[df['sentimen'].isin(sentiment_filter)].copy()
    if search:
        filtered = filtered[filtered['full_text'].str.contains(search, case=False, na=False)]

    st.markdown(f'<div class="text-slate-400 text-sm mb-3">Menampilkan <span class="text-white font-semibold">{len(filtered):,}</span> dari <span class="text-white font-semibold">{total_tweets:,}</span> tweet</div>', unsafe_allow_html=True)

    page_size = 20
    total_pages = max(1, (len(filtered) + page_size - 1) // page_size)
    page = st.number_input("Halaman", min_value=1, max_value=total_pages, value=1)
    start_idx = (page - 1) * page_size
    end_idx = min(start_idx + page_size, len(filtered))
    page_data = filtered.iloc[start_idx:end_idx][['full_text', 'sentimen', 'date', 'favorite_count', 'retweet_count']].copy()

    # Format with badges
    page_data_display = []
    for _, row in page_data.iterrows():
        badge = make_badge(row['sentimen'])
        page_data_display.append({
            'Tweet': row['full_text'][:120] + ('...' if len(str(row['full_text'])) > 120 else ''),
            'Sentimen': badge,
            'Tanggal': row['date'],
            '❤️': row['favorite_count'],
            '🔄': row['retweet_count'],
        })

    # Manual table for badges
    st.markdown(f"""
    <div class="tw-card overflow-x-auto">
        <table class="w-full text-sm">
            <thead><tr><th>Tweet</th><th>Sentimen</th><th>Tanggal</th><th>❤️</th><th>🔄</th></tr></thead>
            <tbody>
                {''.join(f'<tr><td class="text-slate-300 max-w-md truncate">{r["Tweet"]}</td><td>{r["Sentimen"]}</td><td class="text-slate-400">{r["Tanggal"]}</td><td class="text-slate-300">{r["❤️"]}</td><td class="text-slate-300">{r["🔄"]}</td></tr>' for r in page_data_display)}
            </tbody>
        </table>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(f'<div class="text-slate-500 text-xs text-center mt-2">Halaman {page} dari {total_pages} (data {start_idx+1}–{end_idx})</div>', unsafe_allow_html=True)


# ================================================================
# PAGE: INSIGHTS
# ================================================================
elif menu == "📝 Insights":
    st.markdown('<div class="tw-title">📝 Insights & Rekomendasi</div>', unsafe_allow_html=True)
    st.markdown('<div class="tw-subtitle">Ringkasan temuan analisis, rekomendasi kebijakan, dan arah penelitian lanjutan.</div>', unsafe_allow_html=True)
    st.markdown("---")

    st.markdown('<div class="tw-section">🎯 Temuan Utama</div>', unsafe_allow_html=True)

    cols = st.columns(3)
    findings = [
        ("🟢", "72.1% Positif", "Publik dominan mendukung program MBG. Apresiasi pada aspek gizi anak sekolah & makanan gratis.", "green"),
        ("🔴", "7.1% Negatif", "Kekhawatiran terbesar: korupsi anggaran, distribusi tidak merata, & kualitas makanan.", "red"),
        ("🏆", "SVM Model Terbaik", f"Accuracy {best_model['Accuracy']:.2%} · F1 {best_model['F1-Score (macro)']:.2%} · ROC-AUC {best_model['ROC-AUC']:.2%}", "indigo"),
    ]
    for col, (emoji, title, desc, color) in zip(cols, findings):
        with col:
            st.markdown(f"""
            <div class="tw-card h-full">
                <div class="text-3xl mb-2">{emoji}</div>
                <div class="text-white font-bold text-lg mb-2">{title}</div>
                <div class="text-slate-400 text-sm leading-relaxed">{desc}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown('<div class="tw-section">📋 Rekomendasi Kebijakan</div>', unsafe_allow_html=True)

    st.markdown("""
    <div class="tw-card overflow-x-auto">
        <table class="w-full text-sm">
            <thead><tr><th class="w-2/5">Temuan</th><th class="w-3/5">Rekomendasi</th></tr></thead>
            <tbody>
                <tr><td><span class="text-green-400 font-semibold">72.1% sentimen positif</span> (fase awal)</td><td>Program dapat sambutan positif. Perlu <span class="text-indigo-400 font-medium">monitoring berkala</span> (bulanan/kuartalan) untuk melihat tren dukungan.</td></tr>
                <tr><td><span class="text-red-400 font-semibold">Korupsi anggaran</span> (topik negatif dominan)</td><td>Terapkan <span class="text-indigo-400 font-medium">transparansi anggaran</span> dan pengawasan ketat sejak awal program.</td></tr>
                <tr><td><span class="text-red-400 font-semibold">Distribusi tidak merata</span></td><td>Perencanaan logistik matang, terutama untuk <span class="text-indigo-400 font-medium">daerah terpencil</span>.</td></tr>
                <tr><td><span class="text-red-400 font-semibold">Kualitas makanan</span> dipertanyakan</td><td><span class="text-indigo-400 font-medium">Standarisasi gizi</span> sebelum program meluas ke seluruh Indonesia.</td></tr>
                <tr><td><span class="text-yellow-400 font-semibold">Data baru 35 hari pertama</span></td><td>Diperlukan data <span class="text-indigo-400 font-medium">3–6 bulan</span> untuk evaluasi dampak nyata program.</td></tr>
                <tr><td><span class="text-green-400 font-semibold">SVM viable untuk monitoring</span></td><td>Pemerintah dapat gunakan sistem serupa untuk <span class="text-indigo-400 font-medium">real-time sentiment monitoring</span> berkelanjutan.</td></tr>
            </tbody>
        </table>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown('<div class="tw-section">⚠️ Keterbatasan Penelitian</div>', unsafe_allow_html=True)

    st.markdown("""
    <div class="tw-card">
        <ul class="space-y-3 text-slate-300 text-sm">
            <li class="flex items-start gap-3"><span class="text-red-400 mt-0.5">1.</span> <span><strong class="text-white">Sumber data terbatas</strong> — hanya Twitter/X, tidak mewakili seluruh populasi Indonesia</span></li>
            <li class="flex items-start gap-3"><span class="text-red-400 mt-0.5">2.</span> <span><strong class="text-white">Auto-labeling (InSet Lexicon)</strong> — tidak menangkap konteks, sarkasme, atau makna implisit</span></li>
            <li class="flex items-start gap-3"><span class="text-red-400 mt-0.5">3.</span> <span><strong class="text-white">Periode data sangat terbatas</strong> — hanya 35 hari pertama program (8 Jan – 11 Feb 2025)</span></li>
            <li class="flex items-start gap-3"><span class="text-red-400 mt-0.5">4.</span> <span><strong class="text-white">Validasi terbatas</strong> — perlu ground truth manual untuk validasi akurasi labeling</span></li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown('<div class="tw-section">🔬 Saran Penelitian Lanjutan</div>', unsafe_allow_html=True)

    st.markdown("""
    <div class="tw-card overflow-x-auto">
        <table class="w-full text-sm">
            <thead><tr><th class="w-2/5">Saran</th><th class="w-3/5">Tujuan</th></tr></thead>
            <tbody>
                <tr><td><span class="text-indigo-400 font-medium">Analisis temporal (bulanan/kuartalan)</span></td><td>Melacak perubahan opini publik dari fase awal → implementasi → evaluasi</td></tr>
                <tr><td><span class="text-indigo-400 font-medium">Multi-platform (Instagram, TikTok, YouTube)</span></td><td>Cakupan representasi lebih luas</td></tr>
                <tr><td><span class="text-indigo-400 font-medium">Deep learning (IndoBERT, LSTM)</span></td><td>Peningkatan akurasi (potensi >90%)</td></tr>
                <tr><td><span class="text-indigo-400 font-medium">Labeling manual 500–1000 tweet</span></td><td>Ground truth yang lebih akurat</td></tr>
                <tr><td><span class="text-indigo-400 font-medium">Analisis aspek (aspect-based sentiment)</span></td><td>Identifikasi topik spesifik dalam setiap tweet</td></tr>
            </tbody>
        </table>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("""
    <div class="text-center text-slate-500 text-xs space-y-1">
        <p>Dashboard ini dibuat sebagai bagian dari proyek <strong class="text-slate-300">Data Mining — CRISP-DM Framework</strong></p>
        <p>Dataset: Kaggle (publik) • Tools: Python, Streamlit, scikit-learn, Sastrawi</p>
        <p>Periode analisis: 8 Jan – 11 Feb 2025 (35 hari pertama program MBG)</p>
    </div>
    """, unsafe_allow_html=True)
