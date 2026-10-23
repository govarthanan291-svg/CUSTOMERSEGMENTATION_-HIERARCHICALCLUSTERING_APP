import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os

# ── Path resolution (local + Streamlit Cloud) ─────────────────────────────────
def p(filename):
    for path in [
        os.path.join(os.path.dirname(os.path.abspath(__file__)), filename),
        os.path.join(os.getcwd(), filename),
        filename,
    ]:
        if os.path.exists(path):
            return path
    return filename

st.set_page_config(page_title="💳 Credit Card Segmentation", page_icon="💳", layout="wide")

# ── Load Artifacts ─────────────────────────────────────────────────────────────
@st.cache_resource
def load_models():
    with open(p("cc_kmeans.pkl"),"rb")   as f: km  = pickle.load(f)
    with open(p("cc_scaler.pkl"),"rb")   as f: sc  = pickle.load(f)
    with open(p("cc_imputer.pkl"),"rb")  as f: imp = pickle.load(f)
    with open(p("cc_pca.pkl"),"rb")      as f: pca = pickle.load(f)
    with open(p("cc_artifacts.pkl"),"rb") as f: arts = pickle.load(f)
    return km, sc, imp, pca, arts

@st.cache_data
def load_data():
    df = pd.read_csv(p("cc_clustered.csv"))
    return df

km, sc, imp, pca, arts = load_models()
df = load_data()

CLUSTER_NAMES    = arts['cluster_names']
CLUSTER_COLORS   = arts['cluster_colors']
CLUSTER_STRATEGY = arts['cluster_strategies']
CLUSTER_HEX      = {0:"#8b5cf6", 1:"#06b6d4", 2:"#f59e0b"}

CLUSTER_ICONS    = {0:"💳", 1:"😐", 2:"💵"}
CLUSTER_RISK     = {0:"🟢 Low Risk", 1:"🟡 Medium Risk", 2:"🔴 High Risk"}
FEATURE_COLS     = arts['feature_cols']

# ══════════════════════════════════════════════════════════════════════════════
# GLOBAL CSS — Dark, refined, data-dashboard aesthetic
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@300;400;500;600;700&family=IBM+Plex+Mono:wght@400;500&family=Syne:wght@700;800&display=swap');

html, body, [class*="css"], .stApp {
    font-family: 'IBM Plex Sans', sans-serif !important;
    background: #07090f !important;
    color: #dde1ec !important;
}
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 0 2.5rem 4rem !important; max-width: 1400px !important; }

/* ── HERO ── */
.hero {
    background: linear-gradient(160deg, #0e111a 0%, #12101f 60%, #0a1520 100%);
    border: 1px solid #1c2235;
    border-radius: 20px;
    padding: 50px 48px 42px;
    margin: 20px 0 28px;
    position: relative; overflow: hidden;
}
.hero::after {
    content:'';
    position:absolute; top:-60px; right:-40px;
    width:380px; height:380px;
    background:radial-gradient(circle, rgba(139,92,246,0.12) 0%, transparent 70%);
    pointer-events:none;
}
.hero-label {
    font-family:'IBM Plex Mono',monospace;
    font-size:0.7rem; letter-spacing:0.25em; text-transform:uppercase;
    color:#6366f1; margin-bottom:14px;
}
.hero-title {
    font-family:'Syne',sans-serif; font-size:clamp(2rem,3.5vw,3rem);
    font-weight:800; color:#f0f2ff; line-height:1.1; margin:0 0 14px;
}
.hero-sub { font-size:1rem; color:#64748b; max-width:620px; line-height:1.75; margin:0; }
.hero-pills { display:flex; gap:10px; flex-wrap:wrap; margin-top:24px; }
.pill {
    background:rgba(99,102,241,0.12); border:1px solid rgba(99,102,241,0.3);
    border-radius:999px; padding:5px 14px;
    font-size:0.75rem; color:#a5b4fc;
    font-family:'IBM Plex Mono',monospace;
}

/* ── TABS ── */
.stTabs [data-baseweb="tab-list"] {
    background:#0e111a !important; border-radius:14px !important;
    padding:5px !important; border:1px solid #1c2235 !important;
    gap:3px !important; margin-bottom:28px;
}
.stTabs [data-baseweb="tab"] {
    background:transparent !important; color:#475569 !important;
    border-radius:10px !important; font-weight:500 !important;
    font-size:0.86rem !important; padding:8px 20px !important;
}
.stTabs [aria-selected="true"] {
    background:#161929 !important; color:#a5b4fc !important;
    border:1px solid rgba(99,102,241,0.35) !important;
}

/* ── STAT GRID ── */
.kpi-row { display:grid; grid-template-columns:repeat(5,1fr); gap:14px; margin-bottom:24px; }
.kpi {
    background:#0e111a; border:1px solid #1c2235; border-radius:14px;
    padding:20px 16px; text-align:center;
}
.kpi .val {
    font-family:'Syne',sans-serif; font-size:2rem; font-weight:800;
    background:linear-gradient(135deg,#6366f1,#a5b4fc);
    -webkit-background-clip:text; -webkit-text-fill-color:transparent;
    background-clip:text; line-height:1;
}
.kpi .lbl { font-size:0.72rem; color:#475569; margin-top:6px; text-transform:uppercase; letter-spacing:0.07em; }

/* ── CARDS ── */
.card {
    background:#0e111a; border:1px solid #1c2235; border-radius:16px;
    padding:22px; margin-bottom:14px; color:#dde1ec !important;
}
.card * { color:#dde1ec !important; }
.card b, .card strong { color:#f0f2ff !important; }
.card-v  { border-left:3px solid #6366f1; }
.card-c  { border-left:3px solid #06b6d4; }
.card-a  { border-left:3px solid #f59e0b; }
.card-g  { border-left:3px solid #10b981; }
.card-r  { border-left:3px solid #ef4444; }

/* ── SECTION HEADS ── */
.sh {
    font-family:'Syne',sans-serif; font-size:1.25rem; font-weight:700;
    color:#e0e4f5 !important; margin:28px 0 6px;
    padding-bottom:8px; border-bottom:1px solid #1c2235;
}
.ss { font-size:0.85rem; color:#475569 !important; margin-bottom:18px; }

/* ── BAR ── */
.bar-bg  { background:#1c2235; border-radius:8px; height:18px; width:100%; margin:3px 0 10px; }
.bar-fill { height:18px; border-radius:8px; display:flex; align-items:center;
             padding-left:8px; font-size:11px; font-weight:600; color:white !important; }

/* ── CLUSTER CARDS ── */
.ccard {
    border-radius:16px; padding:24px; margin-bottom:14px; position:relative; overflow:hidden;
}
.ccard * { color:white !important; }

/* ── SEGMENT BADGE ── */
.seg-badge {
    display:inline-block; border-radius:999px; padding:4px 14px;
    font-size:0.75rem; font-weight:600;
    font-family:'IBM Plex Mono',monospace;
}

/* ── STEP BOXES ── */
.step {
    display:flex; gap:14px; background:#0e111a; border:1px solid #1c2235;
    border-radius:14px; padding:18px; margin-bottom:10px;
}
.step * { color:#dde1ec !important; }
.step b  { color:#a5b4fc !important; }
.step-n {
    min-width:32px; height:32px;
    background:linear-gradient(135deg,#4f46e5,#6366f1);
    border-radius:50%; display:flex; align-items:center; justify-content:center;
    font-weight:700; font-size:0.85rem; color:white !important; flex-shrink:0;
}
.step-note {
    background:rgba(99,102,241,0.08); border:1px solid rgba(99,102,241,0.2);
    border-radius:8px; padding:7px 12px; font-size:0.78rem;
    color:#818cf8 !important; margin-top:8px;
    font-family:'IBM Plex Mono',monospace;
}

/* ── RESULT ── */
.res-card { border-radius:18px; padding:30px; text-align:center; }
.res-card * { color:white !important; }
.res-title { font-family:'Syne',sans-serif; font-size:1.8rem; font-weight:800; margin:0 0 8px; }
.res-sub   { font-size:0.95rem; opacity:0.85; }

/* ── TABLE ── */
.stDataFrame { border-radius:12px !important; }

/* ── INPUT LABELS ── */
.stSlider label, .stSelectbox label, .stNumberInput label { color:#94a3b8 !important; font-size:0.85rem !important; }

/* ── BUTTON ── */
.stButton>button {
    background:linear-gradient(135deg,#4f46e5,#6366f1) !important;
    color:white !important; border:none !important; border-radius:12px !important;
    font-weight:600 !important; font-size:1rem !important; padding:13px !important;
    width:100% !important; font-family:'IBM Plex Sans',sans-serif !important;
}
.stMarkdown p, .stMarkdown li { color:#dde1ec; }
.stRadio label { color:#94a3b8 !important; }

/* ── DISCLAIMER ── */
.disc {
    background:rgba(245,158,11,0.07); border:1px solid rgba(245,158,11,0.22);
    border-radius:12px; padding:14px 18px; font-size:0.82rem;
    color:#fbbf24 !important; margin-top:18px;
}
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# HERO
# ══════════════════════════════════════════════════════════════════════════════
st.markdown(f"""
<div class="hero">
  <div class="hero-label">⬡ K-Means Clustering · Unsupervised ML · Customer Analytics</div>
  <div class="hero-title">💳 Credit Card Customer<br>Segmentation Dashboard</div>
  <p class="hero-sub">
    Behavioural segmentation of {len(df):,} active credit card holders using K-Means clustering
    across 17 financial & behavioural features — revealing distinct customer archetypes
    to power data-driven marketing strategy.
  </p>
  <div class="hero-pills">
    <span class="pill">K-Means (K={arts['best_k']})</span>
    <span class="pill">9,000 Customers</span>
    <span class="pill">17 Features</span>
    <span class="pill">Silhouette: {arts['silhouette_final']:.3f}</span>
    <span class="pill">PCA 2D Projection</span>
    <span class="pill">3 Segments Found</span>
  </div>
</div>
""", unsafe_allow_html=True)

# ── GLOBAL KPIs ───────────────────────────────────────────────────────────────
c0 = df[df['CLUSTER']==0]
c1 = df[df['CLUSTER']==1]
c2 = df[df['CLUSTER']==2]

st.markdown(f"""
<div class="kpi-row">
  <div class="kpi"><div class="val">{len(df):,}</div><div class="lbl">Total Customers</div></div>
  <div class="kpi"><div class="val">{arts['best_k']}</div><div class="lbl">Segments Found</div></div>
  <div class="kpi"><div class="val">${df['PURCHASES'].mean():,.0f}</div><div class="lbl">Avg Purchases</div></div>
  <div class="kpi"><div class="val">${df['CREDIT_LIMIT'].mean():,.0f}</div><div class="lbl">Avg Credit Limit</div></div>
  <div class="kpi"><div class="val">{arts['silhouette_final']:.3f}</div><div class="lbl">Silhouette Score</div></div>
</div>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# TABS
# ══════════════════════════════════════════════════════════════════════════════
tabs = st.tabs(["📖 Overview", "📊 Data Explorer", "🌀 K-Means Explained",
                "🗂️ Segment Profiles", "📈 Analytics & Charts", "🔍 Classify Customer"])

# ─────────────────────────────────────────────────────────────────────────────
# TAB 1 — OVERVIEW
# ─────────────────────────────────────────────────────────────────────────────
with tabs[0]:
    st.markdown('<div class="sh">🎯 Business Problem & Solution</div>', unsafe_allow_html=True)
    c1c, c2c = st.columns([3,2])
    with c1c:
        st.markdown("""
        <div class="card card-v">
        <b>Why Customer Segmentation?</b><br><br>
        Banks and credit card companies cannot market the same product to every customer — a recent 
        graduate and a high-net-worth professional have completely different financial needs.<br><br>
        <b>Customer segmentation</b> uses ML to automatically discover natural groupings in customer 
        behaviour, allowing hyper-targeted marketing, risk management, and product personalisation.<br><br>
        This app applies <b>K-Means Clustering</b> on 18 months of real credit card transaction data
        to segment 9,000 customers into distinct behavioural archetypes.
        </div>
        <div class="card card-g">
        <b>What We Found — 3 Distinct Customer Archetypes</b><br><br>
        💳 <b>Active Transactors (14.2%)</b> — High-spend, frequent purchasers, premium customers<br>
        😐 <b>Moderate Users (68.3%)</b> — Average behaviour, the core customer base<br>
        💵 <b>Cash Advancers (17.4%)</b> — Heavy cash advance users, high-balance revolvers
        </div>
        """, unsafe_allow_html=True)
    with c2c:
        st.markdown('<div class="sh">Dataset Summary</div>', unsafe_allow_html=True)
        summary_rows = [
            ("Records", f"{len(df):,} customers"),
            ("Features", "17 behavioural variables"),
            ("Time Period", "6 months of activity"),
            ("Missing Values", "CREDIT_LIMIT: 1, MIN_PAYMENTS: 313"),
            ("Imputation", "Median imputation applied"),
            ("Scaling", "StandardScaler (Z-score)"),
            ("Algorithm", "K-Means Clustering"),
            ("Optimal K", f"K={arts['best_k']} (best silhouette)"),
            ("Silhouette Score", f"{arts['silhouette_final']:.4f}"),
            ("PCA Variance", f"{sum(arts['pca_var'])*100:.1f}% (2 components)"),
        ]
        for k, v in summary_rows:
            st.markdown(f"""
            <div style="display:flex;justify-content:space-between;padding:7px 0;border-bottom:1px solid #1c2235;">
              <span style="color:#475569;font-size:0.85rem;">{k}</span>
              <span style="color:#a5b4fc;font-weight:500;font-size:0.85rem;font-family:'IBM Plex Mono',monospace;">{v}</span>
            </div>
            """, unsafe_allow_html=True)

    st.markdown('<div class="sh">🗺️ App Navigation Guide</div>', unsafe_allow_html=True)
    nav_items = [
        ("📊", "Data Explorer", "Raw data preview, feature distributions, null analysis, correlation heatmap"),
        ("🌀", "K-Means Explained", "Full algorithm walkthrough — elbow method, silhouette analysis, PCA, step-by-step build"),
        ("🗂️", "Segment Profiles", "Deep-dive profiles of all 3 segments with radar charts, strategies & marketing actions"),
        ("📈", "Analytics & Charts", "Interactive bar charts, scatter plots, segment comparisons across all 17 features"),
        ("🔍", "Classify Customer", "Input any customer's metrics and get instant segment assignment with personalised strategy"),
    ]
    cols = st.columns(5)
    for col, (icon, title, desc) in zip(cols, nav_items):
        with col:
            st.markdown(f"""
            <div class="card" style="text-align:center;min-height:155px;">
              <div style="font-size:1.8rem;margin-bottom:8px;">{icon}</div>
              <div style="font-weight:700;color:#a5b4fc;margin-bottom:8px;font-size:0.9rem;">{title}</div>
              <div style="font-size:0.78rem;color:#475569;line-height:1.6;">{desc}</div>
            </div>
            """, unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# TAB 2 — DATA EXPLORER
# ─────────────────────────────────────────────────────────────────────────────
with tabs[1]:
    st.markdown('<div class="sh">🗃️ Raw Dataset Preview</div>', unsafe_allow_html=True)
    show_cols = [c for c in df.columns if c not in ['PCA1','PCA2','CLUSTER']]
    with st.expander("View first 20 rows of the original dataset"):
        st.dataframe(df[show_cols].head(20), width='stretch')

    st.markdown('<div class="sh">📐 Feature Descriptions & Statistics</div>', unsafe_allow_html=True)
    feat_info = {
        "BALANCE":                       ("$", "Current balance in account"),
        "BALANCE_FREQUENCY":             ("0-1", "How often balance is updated (1=always)"),
        "PURCHASES":                     ("$", "Total purchases made"),
        "ONEOFF_PURCHASES":              ("$", "Largest single purchase amount"),
        "INSTALLMENTS_PURCHASES":        ("$", "Purchases via installments"),
        "CASH_ADVANCE":                  ("$", "Cash advances taken"),
        "PURCHASES_FREQUENCY":           ("0-1", "How often purchases are made"),
        "ONEOFF_PURCHASES_FREQUENCY":    ("0-1", "One-off purchase frequency"),
        "PURCHASES_INSTALLMENTS_FREQUENCY":("0-1","Installment purchase frequency"),
        "CASH_ADVANCE_FREQUENCY":        ("0-1", "Cash advance frequency"),
        "CASH_ADVANCE_TRX":              ("#", "Number of cash advance transactions"),
        "PURCHASES_TRX":                 ("#", "Number of purchase transactions"),
        "CREDIT_LIMIT":                  ("$", "Credit card limit"),
        "PAYMENTS":                      ("$", "Total payments made"),
        "MINIMUM_PAYMENTS":              ("$", "Minimum payments made"),
        "PRC_FULL_PAYMENT":              ("0-1", "% of months full payment was made"),
        "TENURE":                        ("months","Duration of credit card service"),
    }
    df_stats = df[show_cols].drop(columns=['CUST_ID']).describe().round(2)
    feat_rows = []
    for feat, (unit, desc) in feat_info.items():
        row = {"Feature": feat, "Unit": unit, "Description": desc}
        if feat in df_stats.columns:
            row["Mean"]  = df_stats[feat]["mean"]
            row["Median"]= df_stats[feat]["50%"]
            row["Max"]   = df_stats[feat]["max"]
        feat_rows.append(row)
    feat_df = pd.DataFrame(feat_rows)
    st.dataframe(feat_df, width='stretch', hide_index=True)

    st.markdown('<div class="sh">🔍 Missing Value Analysis</div>', unsafe_allow_html=True)
    c1c, c2c = st.columns(2)
    with c1c:
        st.markdown("""
        <div class="card card-a">
        <b>Missing Values Found:</b><br><br>
        • <b>CREDIT_LIMIT</b>: 1 missing value (0.01%) → imputed with median ($3,000)<br>
        • <b>MINIMUM_PAYMENTS</b>: 313 missing values (3.5%) → imputed with median ($312)<br><br>
        <b>Why Median Imputation?</b><br>
        Both features are right-skewed (a few very high values). Mean imputation would be pulled 
        toward outliers. Median is more robust and representative of the typical customer.
        </div>
        """, unsafe_allow_html=True)
    with c2c:
        null_data = [("CUST_ID",0,"0%"),("BALANCE",0,"0%"),("CREDIT_LIMIT",1,"0.01%"),
                     ("MINIMUM_PAYMENTS",313,"3.50%"),("All Others",0,"0%")]
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<b>Null Value Summary</b><br><br>', unsafe_allow_html=True)
        for feat, cnt, pct in null_data:
            color = "#ef4444" if cnt > 0 else "#10b981"
            st.markdown(f"""
            <div style="display:flex;justify-content:space-between;padding:6px 0;border-bottom:1px solid #1c2235;">
              <span style="font-size:0.85rem;">{feat}</span>
              <span style="color:{color};font-family:'IBM Plex Mono',monospace;font-size:0.82rem;">{cnt} nulls ({pct})</span>
            </div>""", unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="sh">📊 Feature Distribution Profiles</div>', unsafe_allow_html=True)
    st.markdown('<div class="ss">Min / Mean / Median / Max for key financial features across all customers</div>', unsafe_allow_html=True)

    display_feats = ['BALANCE','PURCHASES','CASH_ADVANCE','CREDIT_LIMIT','PAYMENTS','MINIMUM_PAYMENTS']
    for feat in display_feats:
        col_data = df[feat].dropna()
        mn, mean_, med, mx = col_data.min(), col_data.mean(), col_data.median(), col_data.max()
        pct_mean = (mean_ / mx * 100) if mx > 0 else 0
        pct_med  = (med   / mx * 100) if mx > 0 else 0
        st.markdown(f"""
        <div style="margin-bottom:16px;">
          <div style="display:flex;justify-content:space-between;margin-bottom:4px;">
            <span style="font-weight:600;color:#e0e4f5;font-size:0.88rem;">{feat}</span>
            <span style="font-family:'IBM Plex Mono',monospace;font-size:0.75rem;color:#475569;">
              min=${mn:,.0f} · mean=${mean_:,.0f} · median=${med:,.0f} · max=${mx:,.0f}
            </span>
          </div>
          <div class="bar-bg">
            <div class="bar-fill" style="width:{pct_mean:.1f}%;background:linear-gradient(90deg,#6366f1,#818cf8);">Avg ${mean_:,.0f}</div>
          </div>
          <div class="bar-bg" style="height:10px;margin-top:-6px;">
            <div style="height:10px;border-radius:8px;width:{pct_med:.1f}%;background:rgba(6,182,212,0.5);"></div>
          </div>
        </div>
        """, unsafe_allow_html=True)
    st.markdown("<div style='font-size:0.78rem;color:#475569;'>🔵 Purple bar = Mean &nbsp;|&nbsp; Teal bar = Median</div>", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# TAB 3 — K-MEANS EXPLAINED
# ─────────────────────────────────────────────────────────────────────────────
with tabs[2]:
    st.markdown('<div class="sh">🌀 What is K-Means Clustering?</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="card card-v">
    <b>The Core Idea — "Find Natural Groups"</b><br><br>
    K-Means is an <b>unsupervised learning</b> algorithm — there are no labels or "correct answers". 
    It discovers hidden structure in data by grouping similar customers together.<br><br>
    <b>Simple analogy:</b> Imagine 9,000 people at a party. Without knowing anything about them, 
    K-Means would observe their behaviour (dancing vs. sitting, ordering drinks vs. food) and 
    naturally group them: "the dancers", "the talkers", "the quiet ones". No one told it those 
    categories — it found them itself.<br><br>
    In our case, instead of party behaviours, we observe 17 financial metrics and discover 
    <b>3 natural customer archetypes</b>.
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="sh">📋 Step-by-Step: How We Built This Model</div>', unsafe_allow_html=True)
    steps = [
        ("Load & Clean Data",
         "Loaded 8,950 customer records with 18 columns. Dropped <b>CUST_ID</b> (non-numeric identifier). Handled 314 missing values using <b>median imputation</b> — more robust than mean for skewed financial data.",
         "Shape: (8950, 17) numeric features · No data leakage"),
        ("Feature Scaling (StandardScaler)",
         "BALANCE ranges $0–$19K, TENURE ranges 6–12 months — vastly different scales. Without scaling, BALANCE would dominate distance calculations unfairly. <b>StandardScaler</b> transforms each feature to mean=0, std=1.",
         "Formula: z = (x − μ) / σ · Applied to all 17 features equally"),
        ("Finding Optimal K — Elbow Method",
         "We tested K=2 through K=10. For each K, computed <b>inertia</b> (sum of squared distances from points to their cluster centre). Plot the inertia curve and find the 'elbow' — where adding more clusters gives diminishing returns.",
         f"Inertia at K=2: {arts['inertias'][0]:,.0f} → K=3: {arts['inertias'][1]:,.0f} → K=10: {arts['inertias'][-1]:,.0f}"),
        ("Silhouette Score Validation",
         "Silhouette score measures how well each point fits its cluster vs. neighbouring clusters. Score ranges -1 to +1. Higher = better separated clusters. We picked <b>K=3</b> as it gave the best silhouette score across all tested values.",
         f"Best: K=3 → Silhouette={arts['sil_scores'][1]:.4f} · K chosen: {arts['best_k']}"),
        ("Running K-Means (K=3)",
         "K-Means algorithm: (1) Randomly place 3 centroids. (2) Assign each customer to nearest centroid. (3) Recalculate centroid positions as cluster means. (4) Repeat steps 2-3 until centroids stop moving. We ran <b>10 random initialisations</b> and kept the best.",
         "n_init=10 · random_state=42 · Converges in ~50 iterations"),
        ("PCA — 2D Visualisation",
         "With 17 features, we can't plot the clusters directly. <b>Principal Component Analysis (PCA)</b> compresses 17 dimensions into 2 components that capture the most variance. This lets us see cluster separation visually.",
         f"PC1 explains {arts['pca_var'][0]*100:.1f}% variance · PC2 explains {arts['pca_var'][1]*100:.1f}% · Total: {sum(arts['pca_var'])*100:.1f}%"),
        ("Interpret & Name Clusters",
         "After clustering, we computed the mean of every feature per cluster and compared profiles. Each cluster received a business-meaningful name based on its dominant financial behaviour pattern.",
         "Cluster 0 → Transactors · Cluster 1 → Moderate Users · Cluster 2 → Cash Advancers"),
    ]
    for i, (title, body, note) in enumerate(steps, 1):
        st.markdown(f"""
        <div class="step">
          <div class="step-n">{i}</div>
          <div style="flex:1;">
            <div style="font-weight:600;color:#a5b4fc;margin-bottom:7px;">{title}</div>
            <div style="font-size:0.88rem;line-height:1.7;color:#94a3b8;">{body}</div>
            <div class="step-note">→ {note}</div>
          </div>
        </div>
        """, unsafe_allow_html=True)

    # Elbow chart (text-based)
    st.markdown('<div class="sh">📉 Elbow Method — Inertia vs K</div>', unsafe_allow_html=True)
    c1c, c2c = st.columns(2)
    with c1c:
        st.markdown("""
        <div class="card">
        <b>Reading the Elbow Chart:</b><br><br>
        As K increases, inertia always drops — more clusters = smaller groups = points closer to centres.
        But we look for the <b>"elbow"</b> — the point where the rate of decrease sharply slows.<br><br>
        Past the elbow, we're just splitting already-good clusters into tiny, meaningless sub-groups.
        The elbow at <b>K=3</b> means 3 clusters gives the best balance of compactness vs. simplicity.
        </div>
        """, unsafe_allow_html=True)
    with c2c:
        max_inertia = arts['inertias'][0]
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<b>Inertia by K value</b><br><br>', unsafe_allow_html=True)
        for k, inertia, sil in zip(arts['k_range'], arts['inertias'], arts['sil_scores']):
            pct = inertia / max_inertia * 100
            highlight = "border:1px solid #6366f1;border-radius:6px;padding:1px 4px;" if k == arts['best_k'] else ""
            star = " ⭐ CHOSEN" if k == arts['best_k'] else ""
            st.markdown(f"""
            <div style="display:flex;align-items:center;gap:10px;margin-bottom:8px;">
              <span style="font-family:'IBM Plex Mono',monospace;font-size:0.78rem;color:#94a3b8;min-width:40px;{highlight}">K={k}</span>
              <div class="bar-bg" style="flex:1;height:14px;">
                <div style="height:14px;border-radius:8px;width:{pct:.0f}%;background:{'#6366f1' if k==arts['best_k'] else '#1e3a5f'};"></div>
              </div>
              <span style="font-family:'IBM Plex Mono',monospace;font-size:0.72rem;color:#475569;min-width:80px;">{inertia:,.0f}{star}</span>
            </div>""", unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    # Silhouette chart
    st.markdown('<div class="sh">📐 Silhouette Score — Quality of Clustering</div>', unsafe_allow_html=True)
    c1c, c2c = st.columns(2)
    with c1c:
        max_sil = max(arts['sil_scores'])
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<b>Silhouette Score by K (higher = better)</b><br><br>', unsafe_allow_html=True)
        for k, sil in zip(arts['k_range'], arts['sil_scores']):
            pct = sil / max_sil * 100
            color = "#6366f1" if k==arts['best_k'] else "#06b6d4"
            st.markdown(f"""
            <div style="display:flex;align-items:center;gap:10px;margin-bottom:8px;">
              <span style="font-family:'IBM Plex Mono',monospace;font-size:0.78rem;color:#94a3b8;min-width:40px;">K={k}</span>
              <div class="bar-bg" style="flex:1;height:14px;">
                <div style="height:14px;border-radius:8px;width:{pct:.0f}%;background:{color};"></div>
              </div>
              <span style="font-family:'IBM Plex Mono',monospace;font-size:0.72rem;color:{color};min-width:50px;">{sil:.4f}{'⭐' if k==arts['best_k'] else ''}</span>
            </div>""", unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)
    with c2c:
        st.markdown("""
        <div class="card card-c">
        <b>Silhouette Score Scale:</b><br><br>
        • <b>0.71–1.0</b> → Strong structure (excellent clustering)<br>
        • <b>0.51–0.70</b> → Reasonable structure (good)<br>
        • <b>0.26–0.50</b> → Weak structure (some overlap) ← <i>Our result: 0.251</i><br>
        • <b>&lt; 0.25</b>   → No structure found<br><br>
        Our score of <b>0.251</b> reflects that financial customer behaviours naturally 
        overlap — there's no sharp boundary between a moderate user and a transactor.
        This is normal for real-world customer data.
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<div class="sh">⚙️ Key Algorithm Concepts</div>', unsafe_allow_html=True)
    concepts = [
        ("📍 Centroid", "The mathematical centre of a cluster — the mean position of all points in that cluster. K-Means iteratively moves centroids until they stabilise."),
        ("📏 Euclidean Distance", "How K-Means measures 'closeness'. Each customer is assigned to the centroid with the smallest Euclidean distance in 17-dimensional feature space."),
        ("🔄 EM Algorithm", "K-Means alternates: E-step (assign points to nearest centroid) and M-step (move centroids to cluster means). Repeats until no points change clusters."),
        ("📉 Inertia (WCSS)", "Within-Cluster Sum of Squares — sum of squared distances from each point to its centroid. Lower inertia = tighter, more compact clusters."),
        ("🎲 k-means++ Init", "Smart centroid initialisation — instead of random placement, spread initial centroids far apart. Reduces chance of bad local minima. Used via n_init=10."),
        ("🗜️ PCA Compression", "Reduces 17 features to 2 principal components (directions of maximum variance) purely for visualisation — the actual clustering uses all 17 features."),
    ]
    rows = [concepts[:3], concepts[3:]]
    for row in rows:
        cols = st.columns(3)
        for col, (title, desc) in zip(cols, row):
            with col:
                st.markdown(f"""
                <div class="card" style="min-height:130px;">
                  <b>{title}</b>
                  <p style="font-size:0.83rem;color:#64748b;line-height:1.6;margin-top:8px;">{desc}</p>
                </div>
                """, unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# TAB 4 — SEGMENT PROFILES
# ─────────────────────────────────────────────────────────────────────────────
with tabs[3]:
    st.markdown('<div class="sh">🗂️ Customer Segment Deep-Dive</div>', unsafe_allow_html=True)

    segments = [
        (0, "#8b5cf6", "rgba(139,92,246,0.15)", "💳 Active Transactors",
         "High-frequency, high-value purchasers who use their credit card as a primary payment tool. They pay regularly and rarely rely on cash advances.",
         ["High purchase volume ($4,187 avg)", "Very high purchase frequency (0.95/1.0)", "Low cash advance usage", "High credit limits ($7,643 avg)", "Excellent payment behaviour"],
         "Premium Rewards & Loyalty",
         "Target with premium cashback cards, travel miles programmes, exclusive merchant partnerships, and higher credit limit offers. These are your most profitable customers — invest in retention.",
         ["Offer platinum/black tier upgrades", "Personalised travel rewards", "Exclusive airport lounge access", "Priority customer service line", "Referral bonus programmes"]),
        (1, "#06b6d4", "rgba(6,182,212,0.15)", "😐 Moderate Users",
         "The core customer base — average activity across all metrics. These customers are neither high-risk nor highly engaged. Significant growth potential with the right nudges.",
         ["Average purchases ($496)", "Moderate purchase frequency (0.46)", "Low cash advance dependency", "Lower credit limits ($3,267)", "Moderate payment patterns"],
         "Engagement & Growth",
         "Focus on increasing engagement through targeted offers, instalment payment campaigns, and credit limit increases to reward good behaviour. This is the largest segment — small improvements have massive impact.",
         ["Personalised purchase category discounts", "0% instalment offers on big-ticket items", "Credit limit increase after 6 months good standing", "Gamified rewards (spend milestones)", "Financial literacy content to build trust"]),
        (2, "#f59e0b", "rgba(245,158,11,0.15)", "💵 Cash Advancers",
         "Heavy cash advance users with high outstanding balances. These customers rely on credit for liquidity rather than purchases. Highest financial risk — potential delinquency concern.",
         ["Very high cash advances ($3,917 avg)", "High balance ($4,024 avg)", "Low purchase activity", "High cash advance frequency (0.45)", "Lowest full payment rate (3%)"],
         "Risk Management & Recovery",
         "Implement proactive risk monitoring. Offer balance transfer products, financial counselling, and debt consolidation. Limit cash advance ceiling increases. Early intervention prevents default.",
         ["Balance transfer to lower-rate product", "Debt consolidation loan offer", "Financial wellness programme", "Reduced cash advance limits", "Automated payment reminders & alerts"]),
    ]

    for cid, color, bg, name, desc, traits, strategy_name, strategy, actions in segments:
        cluster_df = df[df['CLUSTER']==cid]
        pct = len(cluster_df) / len(df) * 100
        st.markdown(f"""
        <div class="ccard" style="background:linear-gradient(135deg,{bg},{bg.replace('0.15','0.05')});
             border:1px solid {color}40;">
          <div style="display:flex;justify-content:space-between;align-items:flex-start;flex-wrap:wrap;gap:12px;">
            <div>
              <div style="font-family:'IBM Plex Mono',monospace;font-size:0.7rem;letter-spacing:0.2em;
                   color:{color};text-transform:uppercase;margin-bottom:8px;">Segment {cid}</div>
              <div style="font-family:'Syne',sans-serif;font-size:1.6rem;font-weight:800;
                   margin-bottom:8px;">{name}</div>
              <div style="font-size:0.9rem;color:rgba(255,255,255,0.75);max-width:550px;line-height:1.6;">{desc}</div>
            </div>
            <div style="text-align:center;">
              <div style="font-family:'Syne',sans-serif;font-size:2.8rem;font-weight:800;color:{color};">{len(cluster_df):,}</div>
              <div style="font-size:0.8rem;color:rgba(255,255,255,0.6);">customers ({pct:.1f}%)</div>
            </div>
          </div>
        </div>
        """, unsafe_allow_html=True)

        c1c, c2c, c3c = st.columns(3)
        with c1c:
            st.markdown(f'<div class="card"><b>📊 Key Characteristics</b><br><br>', unsafe_allow_html=True)
            for t in traits:
                st.markdown(f'<div style="padding:5px 0;border-bottom:1px solid #1c2235;font-size:0.83rem;">✦ {t}</div>', unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)
        with c2c:
            st.markdown(f'<div class="card"><b>💡 Financial Profile</b><br><br>', unsafe_allow_html=True)
            profile_feats = ['BALANCE','PURCHASES','CASH_ADVANCE','CREDIT_LIMIT','PAYMENTS','PRC_FULL_PAYMENT']
            max_vals = {f: df[f].max() for f in profile_feats}
            for feat in profile_feats:
                val = cluster_df[feat].mean()
                max_v = max_vals[feat]
                pct_f = (val / max_v * 100) if max_v > 0 else 0
                fmt = f"{val:.2f}" if feat == 'PRC_FULL_PAYMENT' else f"${val:,.0f}"
                st.markdown(f"""
                <div style="margin-bottom:10px;">
                  <div style="display:flex;justify-content:space-between;font-size:0.78rem;color:#94a3b8;margin-bottom:3px;">
                    <span>{feat.replace('_',' ')}</span><span style="color:{color};">{fmt}</span>
                  </div>
                  <div class="bar-bg" style="height:12px;">
                    <div style="height:12px;border-radius:8px;width:{pct_f:.1f}%;background:{color};opacity:0.8;"></div>
                  </div>
                </div>""", unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)
        with c3c:
            st.markdown(f"""
            <div class="card">
            <b>🎯 Marketing Strategy: {strategy_name}</b><br><br>
            <div style="font-size:0.83rem;color:#94a3b8;line-height:1.7;margin-bottom:14px;">{strategy}</div>
            <b>Action Items:</b><br>
            """, unsafe_allow_html=True)
            for action in actions:
                st.markdown(f'<div style="padding:4px 0;font-size:0.8rem;color:#94a3b8;">→ {action}</div>', unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# TAB 5 — ANALYTICS & CHARTS
# ─────────────────────────────────────────────────────────────────────────────
with tabs[4]:
    st.markdown('<div class="sh">📈 Segment Comparison — Key Metrics</div>', unsafe_allow_html=True)
    st.markdown('<div class="ss">Average value per segment across financial indicators</div>', unsafe_allow_html=True)

    compare_feats = ['BALANCE','PURCHASES','CASH_ADVANCE','CREDIT_LIMIT',
                     'PAYMENTS','MINIMUM_PAYMENTS','PURCHASES_TRX','CASH_ADVANCE_TRX']

    for feat in compare_feats:
        max_val = df.groupby('CLUSTER')[feat].mean().max()
        st.markdown(f"<div style='font-weight:600;color:#a5b4fc;font-size:0.88rem;margin-bottom:4px;margin-top:12px;'>{feat.replace('_',' ')}</div>", unsafe_allow_html=True)
        for cid, color, name in [(0,"#8b5cf6","💳 Transactors"),(1,"#06b6d4","😐 Moderate"),(2,"#f59e0b","💵 Cash Advancers")]:
            val = df[df['CLUSTER']==cid][feat].mean()
            pct = (val / max_val * 100) if max_val > 0 else 0
            fmt = f"${val:,.0f}" if 'TRX' not in feat else f"{val:.1f} txns"
            st.markdown(f"""
            <div style="display:flex;align-items:center;gap:10px;margin-bottom:4px;">
              <span style="min-width:130px;font-size:0.78rem;color:#64748b;">{name}</span>
              <div class="bar-bg" style="flex:1;height:16px;">
                <div class="bar-fill" style="width:{pct:.1f}%;background:{color};font-size:10px;">{fmt}</div>
              </div>
            </div>""", unsafe_allow_html=True)

    st.markdown('<div class="sh">🌐 PCA 2D Cluster Scatter — Explained</div>', unsafe_allow_html=True)
    c1c, c2c = st.columns([2,3])
    with c1c:
        st.markdown(f"""
        <div class="card card-v">
        <b>What is PCA Projection?</b><br><br>
        Our data lives in 17-dimensional space — impossible to visualise directly.
        PCA finds the 2 directions that capture the most variance:<br><br>
        • <b>PC1</b> ({arts['pca_var'][0]*100:.1f}% variance) — primarily reflects purchase
          volume and credit limit differences<br>
        • <b>PC2</b> ({arts['pca_var'][1]*100:.1f}% variance) — primarily reflects cash 
          advance vs purchase behaviour<br><br>
        <b>Total captured: {sum(arts['pca_var'])*100:.1f}%</b> of original data variance.<br><br>
        In the scatter, well-separated clouds = well-separated clusters in the original 17D space.
        </div>
        """, unsafe_allow_html=True)
    with c2c:
        # Sample up to 500 points per cluster for display.
        # NOTE: pandas 3.x drops the grouping column in groupby().apply(),
        # so we sample each cluster separately and concat instead.
        scatter_df = pd.concat([
            df[df['CLUSTER'] == cid].sample(
                min(500, int((df['CLUSTER'] == cid).sum())), random_state=42
            )
            for cid in sorted(df['CLUSTER'].unique())
        ])
        st.markdown('<div class="card"><b>PCA Cluster Distribution (sampled)</b><br><br>', unsafe_allow_html=True)

        pca1_range = scatter_df['PCA1'].max() - scatter_df['PCA1'].min()
        pca2_range = scatter_df['PCA2'].max() - scatter_df['PCA2'].min()

        for cid, color, name in [(0,"#8b5cf6","💳 Transactors"),(1,"#06b6d4","😐 Moderate"),(2,"#f59e0b","💵 Cash Advancers")]:
            sub = scatter_df[scatter_df['CLUSTER']==cid]
            pca1_c = sub['PCA1'].mean(); pca2_c = sub['PCA2'].mean()
            std1 = sub['PCA1'].std(); std2 = sub['PCA2'].std()
            st.markdown(f"""
            <div style="display:flex;justify-content:space-between;padding:8px 0;border-bottom:1px solid #1c2235;">
              <span style="color:{color};font-weight:600;font-size:0.85rem;">{name}</span>
              <span style="font-family:'IBM Plex Mono',monospace;font-size:0.75rem;color:#475569;">
                PC1 centre={pca1_c:.2f}±{std1:.2f} · PC2 centre={pca2_c:.2f}±{std2:.2f}
              </span>
            </div>""", unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="sh">📊 Frequency Feature Analysis</div>', unsafe_allow_html=True)
    st.markdown('<div class="ss">0-to-1 behavioural frequency scores per segment (1 = always, 0 = never)</div>', unsafe_allow_html=True)

    freq_feats = ['PURCHASES_FREQUENCY','ONEOFF_PURCHASES_FREQUENCY',
                  'PURCHASES_INSTALLMENTS_FREQUENCY','CASH_ADVANCE_FREQUENCY',
                  'BALANCE_FREQUENCY','PRC_FULL_PAYMENT']

    for feat in freq_feats:
        label = feat.replace('_FREQUENCY','').replace('_',' ').title() + " Freq"
        st.markdown(f"<div style='font-weight:600;color:#a5b4fc;font-size:0.83rem;margin:10px 0 2px;'>{label}</div>", unsafe_allow_html=True)
        for cid, color, name in [(0,"#8b5cf6","💳 Transactors"),(1,"#06b6d4","😐 Moderate"),(2,"#f59e0b","💵 Cash Advancers")]:
            val = df[df['CLUSTER']==cid][feat].mean()
            st.markdown(f"""
            <div style="display:flex;align-items:center;gap:10px;margin-bottom:3px;">
              <span style="min-width:120px;font-size:0.75rem;color:#64748b;">{name}</span>
              <div class="bar-bg" style="flex:1;height:14px;">
                <div style="height:14px;border-radius:8px;width:{val*100:.1f}%;background:{color};opacity:0.85;"></div>
              </div>
              <span style="font-family:'IBM Plex Mono',monospace;font-size:0.75rem;color:{color};min-width:38px;">{val:.2f}</span>
            </div>""", unsafe_allow_html=True)

    st.markdown('<div class="sh">📋 Full Cluster Statistics Table</div>', unsafe_allow_html=True)
    stat_cols = ['BALANCE','PURCHASES','CASH_ADVANCE','CREDIT_LIMIT','PAYMENTS',
                 'MINIMUM_PAYMENTS','PRC_FULL_PAYMENT','PURCHASES_FREQUENCY',
                 'CASH_ADVANCE_FREQUENCY','PURCHASES_TRX','CASH_ADVANCE_TRX','TENURE']
    rows = []
    for cid in range(3):
        sub = df[df['CLUSTER']==cid][stat_cols]
        row = {'Segment': CLUSTER_NAMES[cid], 'Count': len(sub)}
        for col in stat_cols:
            row[col] = round(sub[col].mean(), 2)
        rows.append(row)
    st.dataframe(pd.DataFrame(rows), width='stretch', hide_index=True)

# ─────────────────────────────────────────────────────────────────────────────
# TAB 6 — CLASSIFY CUSTOMER
# ─────────────────────────────────────────────────────────────────────────────
with tabs[5]:
    st.markdown('<div class="sh">🔍 Real-Time Customer Segmentation</div>', unsafe_allow_html=True)
    st.markdown('<div class="ss">Enter a customer\'s financial profile to instantly classify which segment they belong to.</div>', unsafe_allow_html=True)

    # Default to a sample customer
    sample = df[show_cols].drop(columns=['CUST_ID']).sample(1, random_state=99).iloc[0]

    st.markdown("#### 💰 Financial Behaviour Inputs")
    c1c, c2c, c3c = st.columns(3)

    with c1c:
        st.markdown("**Account Balances & Advances**")
        in_balance   = st.number_input("Balance ($)", 0.0, 20000.0, float(round(sample['BALANCE'],2)), 100.0)
        in_cash_adv  = st.number_input("Cash Advance ($)", 0.0, 50000.0, float(round(sample['CASH_ADVANCE'],2)), 100.0)
        in_credit    = st.number_input("Credit Limit ($)", 50.0, 30001.0, float(round(sample['CREDIT_LIMIT'],2)), 500.0)
        in_payments  = st.number_input("Payments ($)", 0.0, 55000.0, float(round(sample['PAYMENTS'],2)), 100.0)
        in_min_pay   = st.number_input("Minimum Payments ($)", 0.0, 80000.0, float(round(sample['MINIMUM_PAYMENTS'],2)), 50.0)

    with c2c:
        st.markdown("**Purchase Activity**")
        in_purch     = st.number_input("Total Purchases ($)", 0.0, 50000.0, float(round(sample['PURCHASES'],2)), 100.0)
        in_oneoff    = st.number_input("One-off Purchases ($)", 0.0, 42000.0, float(round(sample['ONEOFF_PURCHASES'],2)), 100.0)
        in_install   = st.number_input("Instalment Purchases ($)", 0.0, 23000.0, float(round(sample['INSTALLMENTS_PURCHASES'],2)), 100.0)
        in_purch_trx = st.number_input("Purchase Transactions (#)", 0, 360, int(sample['PURCHASES_TRX']))
        in_adv_trx   = st.number_input("Cash Advance Transactions (#)", 0, 125, int(sample['CASH_ADVANCE_TRX']))

    with c3c:
        st.markdown("**Frequency Scores (0 to 1)**")
        in_bal_freq  = st.slider("Balance Frequency",  0.0, 1.0, float(round(sample['BALANCE_FREQUENCY'],2)), 0.08)
        in_pur_freq  = st.slider("Purchase Frequency", 0.0, 1.0, float(round(sample['PURCHASES_FREQUENCY'],2)), 0.08)
        in_oo_freq   = st.slider("One-off Purch. Freq",0.0, 1.0, float(round(sample['ONEOFF_PURCHASES_FREQUENCY'],2)), 0.08)
        in_ins_freq  = st.slider("Instalment Purch. Freq", 0.0, 1.0, float(round(sample['PURCHASES_INSTALLMENTS_FREQUENCY'],2)), 0.08)
        in_adv_freq  = st.slider("Cash Advance Freq", 0.0, 1.0, float(round(sample['CASH_ADVANCE_FREQUENCY'],2)), 0.08)
        in_full_pay  = st.slider("Full Payment %",    0.0, 1.0, float(round(sample['PRC_FULL_PAYMENT'],2)), 0.08)
        in_tenure    = st.selectbox("Tenure (months)", [6,7,8,9,10,11,12], index=6)

    st.markdown("<br>", unsafe_allow_html=True)
    classify_btn = st.button("💳 Classify This Customer", width='stretch')

    if classify_btn:
        input_vals = [[
            in_balance, in_bal_freq, in_purch, in_oneoff, in_install,
            in_cash_adv, in_pur_freq, in_oo_freq, in_ins_freq, in_adv_freq,
            in_adv_trx, in_purch_trx, in_credit, in_payments, in_min_pay,
            in_full_pay, in_tenure
        ]]
        input_arr = np.array(input_vals)
        imp_arr   = imp.transform(input_arr)
        sc_arr    = sc.transform(imp_arr)
        cluster   = int(km.predict(sc_arr)[0])
        distances = km.transform(sc_arr)[0]
        confidence = (1 - distances[cluster] / distances.sum()) * 100

        cname  = CLUSTER_NAMES[cluster]
        ccolor = CLUSTER_HEX[cluster]
        crisk  = CLUSTER_RISK[cluster]

        st.markdown("---")
        st.markdown("### 🏷️ Classification Result")

        c_res, c_why = st.columns([1,1])
        with c_res:
            st.markdown(f"""
            <div class="res-card" style="background:linear-gradient(135deg,{ccolor}33,{ccolor}11);border:2px solid {ccolor};">
              <div style="font-family:'IBM Plex Mono',monospace;font-size:0.7rem;letter-spacing:0.2em;color:{ccolor};margin-bottom:8px;">SEGMENT ASSIGNED</div>
              <div class="res-title">{cname}</div>
              <div class="res-sub">Confidence: {confidence:.1f}% · Risk: {crisk}</div>
              <div style="margin-top:20px;font-size:0.85rem;opacity:0.8;">{CLUSTER_STRATEGY[cluster]}</div>
            </div>
            """, unsafe_allow_html=True)

        with c_why:
            st.markdown(f"""
            <div class="card">
            <b>📊 Distance to Each Cluster Centre</b><br><br>
            <div style="font-size:0.8rem;color:#64748b;margin-bottom:14px;">
            Smaller distance = better match. Your customer was assigned to the nearest centroid.
            </div>
            """, unsafe_allow_html=True)
            max_dist = max(distances)
            for cid in range(3):
                pct_d = (1 - distances[cid] / max_dist) * 100
                c_name = CLUSTER_NAMES[cid]
                c_col  = CLUSTER_HEX[cid]
                chosen = " ← ASSIGNED" if cid == cluster else ""
                st.markdown(f"""
                <div style="margin-bottom:10px;">
                  <div style="display:flex;justify-content:space-between;font-size:0.8rem;margin-bottom:3px;">
                    <span style="color:{c_col};">{c_name}</span>
                    <span style="font-family:'IBM Plex Mono',monospace;color:#475569;">{distances[cid]:.2f}{chosen}</span>
                  </div>
                  <div class="bar-bg" style="height:12px;">
                    <div style="height:12px;border-radius:8px;width:{pct_d:.1f}%;background:{c_col};opacity:0.7;"></div>
                  </div>
                </div>""", unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)

        # Input summary
        st.markdown("### 📋 Input Summary vs. Segment Averages")
        key_feats = ['BALANCE','PURCHASES','CASH_ADVANCE','CREDIT_LIMIT','PAYMENTS','PRC_FULL_PAYMENT']
        key_vals  = [in_balance, in_purch, in_cash_adv, in_credit, in_payments, in_full_pay]
        rows_cmp = []
        for feat, user_val in zip(key_feats, key_vals):
            seg_avg = df[df['CLUSTER']==cluster][feat].mean()
            overall = df[feat].mean()
            vs_seg  = ((user_val - seg_avg) / seg_avg * 100) if seg_avg else 0
            rows_cmp.append({
                "Feature": feat, "Your Value": round(user_val,2),
                f"{cname} Avg": round(seg_avg,2), "Overall Avg": round(overall,2),
                "vs Segment": f"{'▲' if vs_seg>0 else '▼'} {abs(vs_seg):.1f}%"
            })
        st.dataframe(pd.DataFrame(rows_cmp), width='stretch', hide_index=True)

        st.markdown(f"""
        <div class="disc">
        ⚠️ <b>Note:</b> This segmentation is based on K-Means clustering of behavioural patterns.
        A silhouette score of {arts['silhouette_final']:.3f} indicates some natural overlap between segments —
        use this as a directional signal, not a definitive hard classification. Always combine with 
        human judgement for critical financial decisions.
        </div>
        """, unsafe_allow_html=True)

# ── FOOTER ───────────────────────────────────────────────────────────────────
st.markdown("""
<div style="text-align:center;padding:28px 0 12px;color:#1e2535;font-size:0.75rem;
font-family:'IBM Plex Mono',monospace;border-top:1px solid #1c2235;margin-top:40px;">
  💳 CREDIT CARD CUSTOMER SEGMENTATION · K-Means (K=3) · Silhouette: 0.251 · 8,950 Customers · 17 Features
  <br>Built with Streamlit & Scikit-learn · Dataset: Credit Card Dataset for Clustering (Kaggle)
</div>
""", unsafe_allow_html=True)
