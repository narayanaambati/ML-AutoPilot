"""
ML AutoPilot  -  Automate • Explore • Predict
Run with:  streamlit run app.py
"""

import io
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

st.set_page_config(page_title="ML AutoPilot", page_icon="🤖", layout="wide")

# works on old and new Streamlit versions (use_container_width was deprecated)
try:
    _v = tuple(int(x) for x in st.__version__.split(".")[:2])
except Exception:
    _v = (0, 0)
STRETCH = {"width": "stretch"} if _v >= (1, 52) else {"use_container_width": True}

# ----------------------------------------------------------------------------
# Session state
# ----------------------------------------------------------------------------
DEFAULTS = dict(
    df=None, file_name=None, sig=None, pipe=None, pipe_error=None,
    model=None, model_name=None, base_metrics=None,
    best_model=None, best_params=None, best_metrics=None, best_technique=None,
    theme="☀️ Light Mode",
)
for _k, _v in DEFAULTS.items():
    st.session_state.setdefault(_k, _v)
S = st.session_state

# ----------------------------------------------------------------------------
# Theme / CSS
# ----------------------------------------------------------------------------
dark = S.theme.startswith("🌙")
if dark:
    BG, CARD, TEXT, MUTED, BORDER, INPUT = "#0b1020", "#151b2e", "#e5e7eb", "#94a3b8", "#27304a", "#1e2640"
    HERO = "linear-gradient(90deg,#1e1b4b,#312e81)"
    HERO_T = "#c7d2fe"
    OK_BG, OK_T, INFO_BG, INFO_T = "#14532d", "#bbf7d0", "#1e3a8a", "#bfdbfe"
else:
    BG, CARD, TEXT, MUTED, BORDER, INPUT = "#f4f6ff", "#ffffff", "#0f172a", "#64748b", "#e5e7ef", "#ffffff"
    HERO = "linear-gradient(90deg,#e0e7ff,#c7d2fe)"
    HERO_T = "#3730a3"
    OK_BG, OK_T, INFO_BG, INFO_T = "#dcfce7", "#14532d", "#dbeafe", "#1e3a8a"

st.markdown(
    f"""
<style>
.stApp {{background:{BG}; color:{TEXT};}}
.stApp h1,.stApp h2,.stApp h3,.stApp h4,.stApp p,.stApp label,.stApp span,
.stApp li,.stApp div[data-testid="stMarkdownContainer"] {{color:{TEXT};}}
[data-testid="stHeader"] {{background:transparent;}}
.block-container {{padding-top:1.5rem; max-width:1400px;}}
div[data-testid="stVerticalBlockBorderWrapper"] {{
    background:{CARD}; border:1px solid {BORDER}; border-radius:14px;}}
[data-baseweb="select"] > div, [data-testid="stFileUploaderDropzone"] {{
    background:{INPUT}; border-color:{BORDER};}}
[data-testid="stFileUploaderDropzone"] * {{color:{TEXT};}}
.stButton > button, .stDownloadButton > button {{
    border-radius:8px; font-weight:600;}}
.stButton > button[kind="primary"] {{background:#2563eb; border:none; color:#fff;}}
.stButton > button[kind="primary"] * {{color:#fff;}}

/* sidebar */
[data-testid="stSidebar"] {{background:#0f172a;}}
[data-testid="stSidebar"] *:not(input):not(textarea) {{color:#e2e8f0;}}
.step {{display:flex; align-items:center; gap:12px; margin:0 0 20px 0; position:relative;}}
.dot {{width:30px; height:30px; border-radius:50%; display:flex; flex-shrink:0;
      align-items:center; justify-content:center; font-weight:700; font-size:13px;
      border:2px solid #475569; color:#94a3b8 !important;}}
.dot.done {{background:#22c55e; border-color:#22c55e; color:#fff !important;}}
.dot.active {{background:#2563eb; border-color:#93c5fd; color:#fff !important;}}
.step-title {{font-weight:600; font-size:15px; line-height:1.2;}}
.step-sub {{font-size:12px; color:#94a3b8 !important;}}
.tip {{background:linear-gradient(135deg,#4338ca,#6d28d9); padding:14px;
      border-radius:12px; margin-top:18px; font-size:14px;}}
.logo {{text-align:center; margin-bottom:18px;}}
.logo .emoji {{font-size:54px;}}
.logo .name {{font-size:28px; font-weight:800; color:#fff !important;}}
.logo .sub {{font-size:13px; color:#cbd5e1 !important;}}

/* main */
.title {{font-size:38px; font-weight:800; line-height:1.1; margin:0;}}
.title span {{color:#6366f1;}}
.subtitle {{color:{MUTED} !important; font-size:17px; margin-top:4px;}}
.hero {{background:{HERO}; padding:22px 28px; border-radius:14px; margin:14px 0 18px 0;
       display:flex; align-items:center; gap:30px;}}
.hero .art {{font-size:56px;}}
.hero h2 {{color:{HERO_T} !important; margin:0; font-size:28px;}}
.hero p {{margin:4px 0 0 0; font-size:17px;}}
.ok-box {{background:{OK_BG}; border-radius:10px; padding:14px 16px; color:{OK_T} !important;}}
.ok-box * {{color:{OK_T} !important;}}
.info-box {{background:{INFO_BG}; border-radius:10px; padding:14px 16px;}}
.info-box * {{color:{INFO_T} !important;}}
.card-title {{font-size:20px; font-weight:700; margin-bottom:4px;}}
</style>
""",
    unsafe_allow_html=True,
)

PLOT_TEMPLATE = "plotly_dark" if dark else "plotly_white"


def style_fig(fig, h=250):
    fig.update_layout(
        template=PLOT_TEMPLATE, height=h, margin=dict(t=30, b=10, l=10, r=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


# ----------------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------------
MODELS = {
    "Random Forest Classifier": lambda: RandomForestClassifier(random_state=42),
    "Logistic Regression": lambda: LogisticRegression(max_iter=2000),
    "Decision Tree Classifier": lambda: DecisionTreeClassifier(random_state=42),
    "K-Nearest Neighbors": lambda: KNeighborsClassifier(),
    "Gradient Boosting Classifier": lambda: GradientBoostingClassifier(random_state=42),
    "Gaussian Naive Bayes": lambda: GaussianNB(),
}
PARAM_GRIDS = {
    "Random Forest Classifier": {
        "n_estimators": [50, 100, 200], "max_depth": [5, 10, None],
        "min_samples_split": [2, 5],
    },
    "Logistic Regression": {"C": [0.01, 0.1, 1, 10, 100]},
    "Decision Tree Classifier": {
        "max_depth": [3, 5, 10, None], "min_samples_split": [2, 5, 10],
    },
    "K-Nearest Neighbors": {
        "n_neighbors": [3, 5, 7, 11, 15], "weights": ["uniform", "distance"],
    },
    "Gradient Boosting Classifier": {
        "n_estimators": [50, 100, 200], "learning_rate": [0.05, 0.1, 0.2],
        "max_depth": [2, 3, 5],
    },
    "Gaussian Naive Bayes": {"var_smoothing": [1e-9, 1e-8, 1e-7, 1e-6, 1e-5]},
}


def evaluate(model, X_test, y_test):
    p = model.predict(X_test)
    return {
        "Accuracy": accuracy_score(y_test, p),
        "Precision": precision_score(y_test, p, average="weighted", zero_division=0),
        "Recall": recall_score(y_test, p, average="weighted", zero_division=0),
        "F1 Score": f1_score(y_test, p, average="weighted", zero_division=0),
    }


# ----------------------------------------------------------------------------
# Sample data (so the app can be tried without any file)
# ----------------------------------------------------------------------------
def make_sample(n=1000, seed=42):
    rng = np.random.default_rng(seed)
    age = rng.integers(21, 66, n)
    gender = rng.choice(["Male", "Female"], n)
    income = rng.normal(70000, 28000, n).clip(15000, 150000).round(-3)
    loan = (income * rng.uniform(0.04, 0.16, n)).clip(1000, 15000).round(-2)
    credit = rng.normal(650, 70, n).clip(300, 850).round()
    emp_years = np.clip(age - 21 - rng.integers(0, 10, n), 0, 40)
    deps = rng.integers(0, 5, n)
    marital = rng.choice(["Single", "Married", "Divorced"], n, p=[0.4, 0.5, 0.1])
    edu = rng.choice(["High School", "Bachelors", "Masters", "PhD"], n, p=[0.35, 0.4, 0.2, 0.05])
    home = rng.choice(["Rent", "Own", "Mortgage"], n, p=[0.4, 0.25, 0.35])
    exist = rng.integers(0, 4, n)
    z = (-4.3 + 2.0 * exist - 0.05 * (credit - 650) - 0.00005 * (income - 70000)
         + 0.0005 * (loan - 8000) + 0.6 * (deps - 2) + rng.normal(0, 0.3, n))
    default = np.where(z > np.quantile(z, 0.725), "Yes", "No")  # ~27.5% default rate
    df = pd.DataFrame({
        "age": age, "gender": gender, "income": income, "loan_amount": loan,
        "credit_score": credit, "employment_years": emp_years, "dependents": deps,
        "marital_status": marital, "education": edu, "home_ownership": home,
        "existing_loans": exist, "default": default,
    })
    for col, frac in (("income", 0.02), ("education", 0.015)):  # a few missing values
        df.loc[rng.random(n) < frac, col] = np.nan
    return df


# ----------------------------------------------------------------------------
# Automatic pipeline: cleaning -> preprocessing -> split -> scaling
# ----------------------------------------------------------------------------
def run_pipeline(df, target, test_size, scale):
    info = {"rows_raw": len(df), "missing_raw": int(df.isna().sum().sum()),
            "dups": int(df.duplicated().sum())}
    d = df.drop_duplicates().dropna(subset=[target]).reset_index(drop=True)
    X = d.drop(columns=[target])

    for c in X.columns:  # cleaning
        if pd.api.types.is_numeric_dtype(X[c]):
            X[c] = X[c].fillna(X[c].median() if X[c].notna().any() else 0)
        else:
            m = X[c].mode()
            X[c] = X[c].fillna(m.iloc[0] if not m.empty else "Unknown")
    info["rows_clean"] = len(d)

    dropped = [c for c in X.select_dtypes(exclude=np.number).columns if X[c].nunique() > 50]
    X = X.drop(columns=dropped)
    info["dropped_cols"] = dropped

    X = pd.get_dummies(X, drop_first=True).astype(float)  # encoding
    le = LabelEncoder()
    y = le.fit_transform(d[target].astype(str))
    classes = list(le.classes_)
    if len(classes) < 2:
        raise ValueError("Target column has only one class.")
    if len(classes) > 20:
        raise ValueError(
            f"Target '{target}' has {len(classes)} unique values - this app does "
            "classification. Pick a categorical target (e.g. Yes/No)."
        )
    if X.shape[1] == 0:
        raise ValueError("No usable feature columns after preprocessing.")

    stratify = y if np.bincount(y).min() >= 2 else None
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=stratify)
    scaler = None
    if scale:
        scaler = StandardScaler().fit(X_tr)
        X_tr = pd.DataFrame(scaler.transform(X_tr), columns=X.columns)
        X_te = pd.DataFrame(scaler.transform(X_te), columns=X.columns)
    return dict(clean=d, X_train=X_tr, X_test=X_te, y_train=y_tr, y_test=y_te,
                scaler=scaler, features=X.columns.tolist(), classes=classes, info=info)


def reset_models():
    for k in ("model", "model_name", "base_metrics", "best_model", "best_params",
              "best_metrics", "best_technique"):
        S[k] = DEFAULTS[k]


# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
loaded = S.df is not None
pipe_ok = S.pipe is not None
done = [loaded, loaded, pipe_ok, pipe_ok, pipe_ok, S.model is not None,
        S.best_model is not None, S.best_model is not None]
steps = [
    ("Upload Dataset", S.file_name or "Upload a CSV file"),
    ("EDA", "View insights"),
    ("Data Cleaning", "Handle missing values"),
    ("Preprocessing", "Encode & Scale"),
    ("Train-Test Split", "80% Train / 20% Test"),
    ("Model Selection", "Choose Algorithm"),
    ("Model Optimization", "Tune Hyperparameters"),
    ("Results & Download", "Get Insights"),
]
first_pending = next((i for i, d_ in enumerate(done) if not d_), 99)

with st.sidebar:
    st.markdown(
        '<div class="logo"><div class="emoji">🤖</div><div class="name">ML AutoPilot</div>'
        '<div class="sub">Automate • Explore • Predict</div></div>',
        unsafe_allow_html=True,
    )
    html = ""
    for i, (t, sub) in enumerate(steps):
        cls = "done" if done[i] else ("active" if i == first_pending else "")
        mark = "✓" if done[i] else str(i + 1)
        html += (f'<div class="step"><div class="dot {cls}">{mark}</div><div>'
                 f'<div class="step-title">{i + 1}. {t}</div>'
                 f'<div class="step-sub">{sub}</div></div></div>')
    st.markdown(html, unsafe_allow_html=True)
    st.markdown('<div class="tip">💡 <b>Smart Tip</b><br>Use cross-validation '
                "for more reliable results!</div>", unsafe_allow_html=True)

    st.markdown("---")
    with st.expander("⚙️ Pipeline settings", expanded=False):
        test_pct = st.slider("Test size (%)", 10, 40, 20, 5)
        scale = st.checkbox("Scale features (StandardScaler)", value=True)
        cv_folds = st.slider("CV folds (optimization)", 2, 10, 3)
    if st.button("🔄 Reset project", **STRETCH):
        for k, v in DEFAULTS.items():
            if k != "theme":
                S[k] = v
        st.rerun()

# ----------------------------------------------------------------------------
# Header
# ----------------------------------------------------------------------------
h1, h2 = st.columns([5, 1])
with h1:
    st.markdown(
        '<div class="title">📈 Machine Learning <span>Automation</span></div>'
        '<div class="subtitle">Build, Train and Optimize your ML Model with Ease!</div>',
        unsafe_allow_html=True,
    )
with h2:
    st.selectbox("Theme", ["☀️ Light Mode", "🌙 Dark Mode"], key="theme",
                 label_visibility="collapsed")

st.markdown(
    '<div class="hero"><div class="art">💻🚀</div><div>'
    "<h2>From Data to Prediction in Just a Few Clicks!</h2>"
    "<p>Upload your dataset and let's build the best model together.</p></div></div>",
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------------------
# 1. Upload
# ----------------------------------------------------------------------------
with st.container(border=True):
    st.markdown('<div class="card-title">🗄️ Upload Your Dataset</div>', unsafe_allow_html=True)
    st.caption("Choose a CSV file to get started")
    u1, u2 = st.columns([1.4, 1])
    with u1:
        up = st.file_uploader("CSV", type=["csv"], label_visibility="collapsed")
        if up is not None and up.name != S.file_name:
            try:
                data = pd.read_csv(up)
                if data.shape[0] < 20 or data.shape[1] < 2:
                    st.error("Dataset too small - need at least 20 rows and 2 columns.")
                else:
                    S.df, S.file_name, S.sig = data, up.name, None
                    reset_models()
                    st.rerun()
            except Exception as e:
                st.error(f"Could not read the CSV: {e}")
        if st.button("✨ Or use sample dataset (credit_sample.csv)", key="sample_btn"):
            S.df, S.file_name, S.sig = make_sample(), "credit_sample.csv", None
            reset_models()
            st.rerun()
    with u2:
        if loaded:
            st.markdown(
                f'<div class="ok-box"><b style="font-size:18px">✅ Dataset Loaded Successfully!</b>'
                f"<br><br><b>File:</b> {S.file_name}<br>"
                f"<b>Rows:</b> {S.df.shape[0]:,} | <b>Columns:</b> {S.df.shape[1]}</div>",
                unsafe_allow_html=True,
            )
        else:
            st.info("Waiting for a dataset...")

if not loaded:
    st.stop()

df = S.df
cols = df.columns.tolist()
guess = next((c for c in cols if c.lower() in ("default", "target", "label", "class", "y")), cols[-1])

with st.sidebar.expander("🎯 Target column", expanded=True):
    target = st.selectbox("Predict this column", cols,
                          index=cols.index(guess), key=f"target_{S.file_name}")

# run pipeline automatically whenever dataset / target / settings change
sig = (S.file_name, target, test_pct, scale)
if S.sig != sig:
    try:
        S.pipe = run_pipeline(df, target, test_pct / 100, scale)
        S.pipe_error = None
    except Exception as e:
        S.pipe, S.pipe_error = None, str(e)
    S.sig = sig
    reset_models()
    st.rerun()

if S.pipe_error:
    st.error(f"⚠️ {S.pipe_error}")
    st.stop()

P = S.pipe
info = P["info"]
num_cols = df.select_dtypes(include=np.number).columns.drop(target, errors="ignore").tolist()

# ----------------------------------------------------------------------------
# 2. Data overview + EDA
# ----------------------------------------------------------------------------
left, right = st.columns([1, 1.45])
with left:
    with st.container(border=True):
        st.markdown('<div class="card-title">📊 Data Overview</div>', unsafe_allow_html=True)
        t1, t2, t3 = st.tabs(["Preview", "Statistics", "Missing Values"])
        with t1:
            st.dataframe(df.head(10), **STRETCH, height=250)
        with t2:
            st.dataframe(df.describe(include="all").T, **STRETCH, height=250)
        with t3:
            miss = df.isna().sum().rename("Missing").to_frame()
            miss["%"] = (miss["Missing"] / len(df) * 100).round(2)
            st.dataframe(miss, **STRETCH, height=250)
        st.caption(
            f"🧹 Cleaned: {info['dups']} duplicate rows removed, {info['missing_raw']} missing "
            f"values filled (median / mode). Encoded & scaled automatically."
        )

with right:
    with st.container(border=True):
        st.markdown('<div class="card-title">📈 Exploratory Data Analysis</div>',
                    unsafe_allow_html=True)
        g1, g2, g3 = st.columns(3)

        with g1:  # target donut
            vc = df[target].astype(str).value_counts().reset_index()
            vc.columns = [target, "count"]
            pos = P["classes"][-1]
            rate = (df[target].astype(str) == pos).mean() * 100
            fig = go.Figure(go.Pie(labels=vc[target], values=vc["count"], hole=0.62,
                                   marker=dict(colors=["#3b82f6", "#f59e0b", "#10b981", "#ef4444",
                                                       "#8b5cf6", "#14b8a6"])))
            fig.update_layout(title=f"{target.replace('_', ' ').title()} Rate",
                              showlegend=True, legend=dict(orientation="h", y=-0.1),
                              annotations=[dict(text=f"<b>{rate:.1f}%</b>", showarrow=False,
                                                font=dict(size=22))])
            st.plotly_chart(style_fig(fig, 290), **STRETCH)

        with g2:  # histogram + KDE
            if num_cols:
                hcol = st.session_state.get("hist_col", num_cols[0])
                hcol = hcol if hcol in num_cols else num_cols[0]
                s = df[hcol].dropna()
                fig = px.histogram(s, nbins=20, color_discrete_sequence=["#3b82f6"])
                try:
                    from scipy.stats import gaussian_kde
                    xs = np.linspace(s.min(), s.max(), 200)
                    width = (s.max() - s.min()) / 20
                    fig.add_trace(go.Scatter(x=xs, y=gaussian_kde(s)(xs) * len(s) * width,
                                             mode="lines", line=dict(color="#1d4ed8", width=2),
                                             showlegend=False))
                except Exception:
                    pass
                fig.update_layout(title=f"{hcol.replace('_', ' ').title()} Distribution",
                                  showlegend=False, xaxis_title=None, yaxis_title=None)
                st.plotly_chart(style_fig(fig, 290), **STRETCH)
            else:
                st.caption("No numeric columns for a histogram.")

        with g3:  # scatter
            if len(num_cols) >= 2:
                sx = st.session_state.get("sx", num_cols[0])
                sy = st.session_state.get("sy", num_cols[1] if num_cols[1] != sx else num_cols[0])
                sx = sx if sx in num_cols else num_cols[0]
                sy = sy if sy in num_cols else num_cols[1]
                fig = px.scatter(df, x=sx, y=sy, opacity=0.6,
                                 color_discrete_sequence=["#2563eb"])
                fig.update_layout(title=f"{sx.replace('_', ' ').title()} vs "
                                        f"{sy.replace('_', ' ').title()}")
                st.plotly_chart(style_fig(fig, 290), **STRETCH)
            else:
                st.caption("Need at least 2 numeric columns for a scatter plot.")

        with st.expander("Chart options"):
            if num_cols:
                o1, o2, o3 = st.columns(3)
                o1.selectbox("Histogram column", num_cols, key="hist_col")
                if len(num_cols) >= 2:
                    o2.selectbox("Scatter X", num_cols, key="sx", index=0)
                    o3.selectbox("Scatter Y", num_cols, key="sy", index=1)

# ----------------------------------------------------------------------------
# 6-8. Model selection / optimization / results
# ----------------------------------------------------------------------------
c_model, c_opt, c_res = st.columns(3)

with c_model:
    with st.container(border=True):
        st.markdown('<div class="card-title">⚙️ Model Selection</div>', unsafe_allow_html=True)
        algo = st.selectbox("Choose Algorithm:", list(MODELS.keys()), key="algo")
        if st.button("▶ Train Model", type="primary", key="train_btn"):
            with st.spinner("Training..."):
                m = MODELS[algo]()
                m.fit(P["X_train"], P["y_train"])
                reset_models()
                S.model, S.model_name = m, algo
                S.base_metrics = evaluate(m, P["X_test"], P["y_test"])
        if S.model is not None:
            b = S.base_metrics
            st.markdown(
                f'<div class="info-box"><b>✔ Training completed!</b><br>'
                f"<b>Algorithm:</b> {S.model_name}<br>"
                f"<b>Accuracy:</b> {b['Accuracy']*100:.2f}%<br>"
                f"<b>F1 Score:</b> {b['F1 Score']*100:.2f}%</div>",
                unsafe_allow_html=True,
            )

with c_opt:
    with st.container(border=True):
        st.markdown('<div class="card-title">🚀 Model Optimization</div>', unsafe_allow_html=True)
        tech = st.selectbox("Select Optimization Technique:",
                            ["Grid Search CV", "Randomized Search CV"], key="tech")
        if st.button("✨ Run Optimization", type="primary", key="opt_btn",
                     disabled=S.model is None):
            min_class = int(np.bincount(P["y_train"]).min())
            folds = max(2, min(cv_folds, min_class))
            with st.spinner(f"Running {tech} ({folds}-fold CV)..."):
                try:
                    base = MODELS[S.model_name]()
                    grid = PARAM_GRIDS[S.model_name]
                    if tech == "Grid Search CV":
                        search = GridSearchCV(base, grid, cv=folds, scoring="accuracy", n_jobs=-1)
                    else:
                        n_comb = int(np.prod([len(v) for v in grid.values()]))
                        search = RandomizedSearchCV(base, grid, n_iter=min(10, n_comb), cv=folds,
                                                    scoring="accuracy", n_jobs=-1, random_state=42)
                    search.fit(P["X_train"], P["y_train"])
                    S.best_model = search.best_estimator_
                    S.best_params = search.best_params_
                    S.best_technique = tech
                    S.best_metrics = evaluate(S.best_model, P["X_test"], P["y_test"])
                except Exception as e:
                    st.error(f"Optimization failed: {e}")
        if S.model is None:
            st.caption("👆 Train a model first (step 6).")
        if S.best_model is not None:
            params = {k: (v if not isinstance(v, np.generic) else v.item())
                      for k, v in S.best_params.items()}
            st.markdown(
                f'<div class="ok-box"><b>✔ Best Parameters:</b><br>{params}<br>'
                f"<b>Best Accuracy:</b> {S.best_metrics['Accuracy']*100:.2f}%</div>",
                unsafe_allow_html=True,
            )

with c_res:
    with st.container(border=True):
        st.markdown('<div class="card-title">🏆 Results Summary</div>', unsafe_allow_html=True)
        final_model = S.best_model if S.best_model is not None else S.model
        fm = S.best_metrics if S.best_model is not None else S.base_metrics
        if final_model is None:
            st.caption("Train a model to see the results here.")
        else:
            acc = fm["Accuracy"] * 100
            label = ("Excellent Performance!" if acc >= 90 else
                     "Good Performance!" if acc >= 75 else "Fair - try tuning or another model")
            when = "after optimization" if S.best_model is not None else "(base model)"
            st.markdown(
                f'<div class="ok-box"><b style="font-size:17px">✅ {label}</b><br>'
                f"Your model achieved <b>{acc:.2f}%</b> accuracy {when}.</div>",
                unsafe_allow_html=True,
            )
            res = pd.DataFrame({"Metric": list(fm), "Score": [f"{v*100:.2f}%" for v in fm.values()]})
            r1, r2 = st.columns([1.3, 1])
            with r1:
                st.dataframe(res, hide_index=True, **STRETCH)
            with r2:
                html_report = f"""<html><body style="font-family:Arial;max-width:700px;margin:30px auto">
<h1>ML AutoPilot Report</h1><p>Generated: {datetime.now():%Y-%m-%d %H:%M}</p>
<h3>Dataset</h3><p>File: {S.file_name}<br>Rows: {df.shape[0]} | Columns: {df.shape[1]}<br>Target: {target}</p>
<h3>Model</h3><p>Algorithm: {S.model_name}<br>Optimization: {S.best_technique or 'None'}<br>Best params: {S.best_params or 'N/A'}</p>
<h3>Metrics</h3><table border="1" cellpadding="8" style="border-collapse:collapse">
{''.join(f'<tr><td>{k}</td><td>{v*100:.2f}%</td></tr>' for k, v in fm.items())}</table></body></html>"""
                st.download_button("⬇ Download Report", html_report, "ml_autopilot_report.html",
                                   "text/html", **STRETCH, key="dl_report")
                buf = io.BytesIO()
                joblib.dump({"model": final_model, "scaler": P["scaler"],
                             "features": P["features"], "classes": P["classes"]}, buf)
                st.download_button("⬇ Model (.pkl)", buf.getvalue(), "model.pkl",
                                   **STRETCH, key="dl_model")
            cm = confusion_matrix(P["y_test"], final_model.predict(P["X_test"]))
            fig = px.imshow(cm, text_auto=True, x=P["classes"], y=P["classes"],
                            labels=dict(x="Predicted", y="Actual"),
                            color_continuous_scale="Blues")
            fig.update_layout(title="Confusion Matrix", coloraxis_showscale=False)
            st.plotly_chart(style_fig(fig, 230), **STRETCH)