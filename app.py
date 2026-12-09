import io
import json

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report,
    mean_absolute_error, mean_squared_error, r2_score
)
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, MinMaxScaler
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.svm import SVC, SVR

# ============================================================
# PAGE CONFIG + STYLE
# ============================================================
st.set_page_config(
    page_title="ML AutoPilot",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
.stApp { background: #f4f6fc; }
[data-testid="stSidebar"] { background: #10172b; }
[data-testid="stSidebar"] * { color: #ffffff !important; }
.block-container { padding-top: 1.8rem; }
.hero {
  padding: 22px 24px; border-radius: 14px;
  background: linear-gradient(110deg,#dce8ff,#eef0ff);
  color: #20366f; margin: 12px 0 22px 0;
}
.hero h2 { margin: 0 0 7px 0; }
.small-muted { color: #64748b; }
div[data-testid="stMetric"] {
  background: white; padding: 14px; border-radius: 11px;
  border: 1px solid #e4e8f0;
}
</style>
""", unsafe_allow_html=True)

# ============================================================
# SESSION STATE
# ============================================================
defaults = {
    "df": None,
    "cleaned_df": None,
    "processed_df": None,
    "model_pipeline": None,
    "model_name": None,
    "task": None,
    "target": None,
    "metrics": None,
    "y_test": None,
    "predictions": None,
    "X_test_transformed": None,
    "feature_names": None,
    "filename": None,
    "train_test": None,
    "grid_search": None,
    "completed_steps": [],
}
for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value

# ============================================================
# HELPERS
# ============================================================
def reset_model_state():
    """Clear all artifacts that depend on the selected target or dataset."""
    st.session_state.processed_df = None
    st.session_state.model_pipeline = None
    st.session_state.model_name = None
    st.session_state.task = None
    st.session_state.target = None
    st.session_state.metrics = None
    st.session_state.y_test = None
    st.session_state.predictions = None
    st.session_state.X_test_transformed = None
    st.session_state.feature_names = None
    st.session_state.train_test = None
    st.session_state.grid_search = None
    for step in ["5. Preprocessing", "6. Train-Test Split", "7. Model Selection",
                 "8. Model Optimization", "9. Results & Download"]:
        if step in st.session_state.completed_steps:
            st.session_state.completed_steps.remove(step)


def mark_complete(step):
    if step not in st.session_state.completed_steps:
        st.session_state.completed_steps.append(step)


def split_dataset(X, y, test_size, random_state, task):
    """Create a safe split; stratify only when every class can fit both sets."""
    if len(X) < 2:
        raise ValueError("At least 2 rows are required for train/test splitting.")
    n_test = int(np.ceil(len(X) * test_size)) if isinstance(test_size, float) else int(test_size)
    n_test = max(1, n_test)
    n_train = len(X) - n_test
    if n_train < 1:
        raise ValueError("Not enough rows for the training set. Reduce the test percentage.")

    stratify = None
    if task == "Classification":
        counts = pd.Series(y).value_counts(dropna=False)
        if (len(counts) > 1 and counts.min() >= 2
                and n_test >= len(counts) and n_train >= len(counts)):
            stratify = y

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=stratify
    )
    if task == "Classification" and pd.Series(y_train).nunique() < 2:
        raise ValueError(
            "The training split contains only one class. Add more rows or adjust the test percentage."
        )
    return X_train, X_test, y_train, y_test


def reset_after_new_upload(dataframe, filename):
    st.session_state.df = dataframe.copy()
    st.session_state.cleaned_df = dataframe.copy()
    st.session_state.filename = filename
    st.session_state.completed_steps = []
    reset_model_state()
    mark_complete("1. Upload Dataset")

def current_data():
    return st.session_state.cleaned_df if st.session_state.cleaned_df is not None else st.session_state.df

def make_preprocessor(data, scaling):
    numeric_features = data.select_dtypes(include=np.number).columns.tolist()
    categorical_features = data.select_dtypes(exclude=np.number).columns.tolist()

    scaler = StandardScaler() if scaling == "StandardScaler" else MinMaxScaler()
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", scaler)
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    transformers = []
    if not numeric_features and not categorical_features:
        raise ValueError("No feature columns are available for preprocessing.")
    if numeric_features:
        transformers.append(("numeric", numeric_pipeline, numeric_features))
    if categorical_features:
        transformers.append(("categorical", categorical_pipeline, categorical_features))

    return ColumnTransformer(transformers=transformers), numeric_features, categorical_features

def get_model(task, name):
    if task == "Classification":
        models = {
            "Random Forest": RandomForestClassifier(random_state=42),
            "Decision Tree": DecisionTreeClassifier(random_state=42),
            "Logistic Regression": LogisticRegression(max_iter=2000),
            "K-Nearest Neighbors": KNeighborsClassifier(),
            "Support Vector Machine": SVC()
        }
    else:
        models = {
            "Random Forest": RandomForestRegressor(random_state=42),
            "Decision Tree": DecisionTreeRegressor(random_state=42),
            "Linear Regression": LinearRegression(),
            "K-Nearest Neighbors": KNeighborsRegressor(),
            "Support Vector Machine": SVR()
        }
    return models[name]

def safe_download_csv(data):
    return data.to_csv(index=False).encode("utf-8")

def show_no_data():
    st.info("Upload a CSV dataset in **1. Upload Dataset** to use this section.")

# ============================================================
# SIDEBAR NAVIGATION
# ============================================================
st.sidebar.markdown("# 🤖 ML AutoPilot")
st.sidebar.caption("Automate • Explore • Predict")
st.sidebar.markdown("---")
pages = [
    "1. Upload Dataset",
    "2. Data Overview",
    "3. EDA",
    "4. Data Cleaning",
    "5. Preprocessing",
    "6. Train-Test Split",
    "7. Model Selection",
    "8. Model Optimization",
    "9. Results & Download"
]
page_labels = {
    item: (f"✅ {item}" if item in st.session_state.completed_steps else item)
    for item in pages
}
selected_label = st.sidebar.radio(
    "PROJECT WORKFLOW", [page_labels[item] for item in pages]
)
page = next(item for item in pages if page_labels[item] == selected_label)
st.sidebar.markdown("---")
st.sidebar.caption("Tip: Start by uploading a CSV file.")

# ============================================================
# HEADER
# ============================================================
st.markdown("# 📊 Machine Learning Automation")
st.markdown('<div class="small-muted">Build, train and optimize machine learning models with ease.</div>', unsafe_allow_html=True)
st.markdown("""
<div class="hero">
  <h2>🚀 From Data to Prediction in a Few Clicks!</h2>
  Upload your dataset, explore it, prepare features and train a machine learning model.
</div>
""", unsafe_allow_html=True)

# ============================================================
# 1. UPLOAD DATASET
# ============================================================
if page == "1. Upload Dataset":
    st.subheader("📂 Upload Your Dataset")
    uploaded = st.file_uploader("Choose a CSV file", type=["csv"])
    if uploaded is not None:
        try:
            raw = pd.read_csv(io.BytesIO(uploaded.getvalue()))
            if raw.empty:
                st.error("The uploaded CSV has no rows.")
            else:
                reset_after_new_upload(raw, uploaded.name)
                st.success(f"Dataset '{uploaded.name}' uploaded successfully!")
        except Exception as exc:
            st.error(f"Could not read this CSV: {exc}")

    if st.session_state.df is not None:
        data = current_data()
        a, b, c, d = st.columns(4)
        a.metric("Rows", f"{data.shape[0]:,}")
        b.metric("Columns", f"{data.shape[1]:,}")
        c.metric("Missing cells", f"{int(data.isna().sum().sum()):,}")
        d.metric("Duplicate rows", f"{int(data.duplicated().sum()):,}")
        st.markdown("#### Dataset preview")
        st.dataframe(data.head(10), use_container_width=True)
        st.caption(f"Current file: {st.session_state.filename}")
    else:
        st.info("Upload a CSV dataset to begin the workflow.")

# ============================================================
# 2. DATA OVERVIEW
# ============================================================
elif page == "2. Data Overview":
    st.subheader("📋 Data Overview")
    data = current_data()
    if data is None:
        show_no_data()
    else:
        mark_complete("2. Data Overview")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Rows", f"{data.shape[0]:,}")
        c2.metric("Columns", f"{data.shape[1]:,}")
        c3.metric("Missing values", f"{int(data.isna().sum().sum()):,}")
        c4.metric("Duplicate rows", f"{int(data.duplicated().sum()):,}")
        t1, t2, t3, t4 = st.tabs(["Preview", "Statistics", "Missing Values", "Data Types"])
        with t1:
            st.dataframe(data.head(20), use_container_width=True)
        with t2:
            st.dataframe(data.describe(include="all").T, use_container_width=True)
        with t3:
            missing = pd.DataFrame({
                "Column": data.columns,
                "Missing Values": data.isna().sum().values,
                "Missing Percentage": (data.isna().mean().values * 100).round(2)
            })
            st.dataframe(missing, use_container_width=True)
        with t4:
            types = pd.DataFrame({
                "Column": data.columns,
                "Data Type": data.dtypes.astype(str).values,
                "Unique Values": [data[col].nunique(dropna=True) for col in data.columns]
            })
            st.dataframe(types, use_container_width=True)

# ============================================================
# 3. EDA
# ============================================================
elif page == "3. EDA":
    st.subheader("📈 Exploratory Data Analysis")
    data = current_data()
    if data is None:
        show_no_data()
    else:
        mark_complete("3. EDA")
        numeric = data.select_dtypes(include=np.number).columns.tolist()
        categorical = data.select_dtypes(exclude=np.number).columns.tolist()

        st.markdown("#### Categorical distribution – Pie chart")
        if categorical:
            cat_col = st.selectbox("Choose a categorical column", categorical)
            pie_data = data[cat_col].fillna("Missing").astype(str).value_counts().reset_index()
            pie_data.columns = ["Category", "Count"]
            fig = px.pie(pie_data, names="Category", values="Count", hole=0.35,
                         title=f"{cat_col} distribution")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No categorical columns available.")

        st.divider()
        st.markdown("#### Numerical distribution – Histogram")
        if numeric:
            hist_col = st.selectbox("Choose a numerical column", numeric)
            fig = px.histogram(data, x=hist_col, nbins=25, title=f"{hist_col} distribution")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No numerical columns available.")

        st.divider()
        st.markdown("#### Relationship – Scatter plot")
        if len(numeric) >= 2:
            xcol, ycol = st.columns(2)
            x = xcol.selectbox("X-axis", numeric, index=0)
            y = ycol.selectbox("Y-axis", numeric, index=1)
            color = st.selectbox("Color by (optional)", ["None"] + categorical)
            fig = px.scatter(data, x=x, y=y, color=None if color == "None" else color,
                             title=f"{x} vs {y}")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("At least two numerical columns are needed for a scatter plot.")

        st.divider()
        if len(numeric) >= 2:
            st.markdown("#### Correlation heatmap")
            corr = data[numeric].corr(numeric_only=True)
            fig = px.imshow(corr, text_auto=True, aspect="auto", title="Feature correlation")
            st.plotly_chart(fig, use_container_width=True)

# ============================================================
# 4. DATA CLEANING
# ============================================================
elif page == "4. Data Cleaning":
    st.subheader("🧹 Data Cleaning")
    data = current_data()
    if data is None:
        show_no_data()
    else:
        st.write("Choose cleaning operations and apply them to the working dataset.")
        st.caption("The original uploaded dataset is kept separately.")
        missing_cols = data.columns[data.isna().any()].tolist()

        with st.form("cleaning_form"):
            st.markdown("#### 1. Handle missing values")
            chosen_missing = st.multiselect("Columns to fill", missing_cols)
            method = st.selectbox("Imputation method", ["Mean", "Median", "Mode", "Drop rows"])
            st.markdown("#### 2. Remove duplicates")
            remove_duplicates = st.checkbox("Remove duplicate rows")
            st.markdown("#### 3. Remove unwanted columns")
            remove_cols = st.multiselect("Columns to remove", data.columns.tolist())
            apply_cleaning = st.form_submit_button("Apply Cleaning")

        if apply_cleaning:
            cleaned = data.copy()
            for col in chosen_missing:
                if method == "Drop rows":
                    cleaned = cleaned.dropna(subset=[col])
                elif method == "Mean":
                    if pd.api.types.is_numeric_dtype(cleaned[col]):
                        cleaned[col] = cleaned[col].fillna(cleaned[col].mean())
                    else:
                        st.warning(f"{col} is not numeric; Mean was skipped.")
                elif method == "Median":
                    if pd.api.types.is_numeric_dtype(cleaned[col]):
                        cleaned[col] = cleaned[col].fillna(cleaned[col].median())
                    else:
                        st.warning(f"{col} is not numeric; Median was skipped.")
                elif method == "Mode":
                    modes = cleaned[col].mode(dropna=True)
                    if not modes.empty:
                        cleaned[col] = cleaned[col].fillna(modes.iloc[0])
            if remove_duplicates:
                cleaned = cleaned.drop_duplicates()
            if remove_cols:
                cleaned = cleaned.drop(columns=remove_cols)
            if cleaned.empty:
                st.error("Cleaning would result in an empty dataset. Choose different options.")
            else:
                st.session_state.cleaned_df = cleaned
                reset_model_state()
                mark_complete("4. Data Cleaning")
                st.success("Cleaning applied successfully.")
                st.rerun()

        data = current_data()
        m1, m2, m3 = st.columns(3)
        m1.metric("Rows after cleaning", data.shape[0])
        m2.metric("Columns after cleaning", data.shape[1])
        m3.metric("Remaining missing cells", int(data.isna().sum().sum()))
        st.dataframe(data.head(20), use_container_width=True)
        st.download_button("⬇️ Download cleaned CSV", safe_download_csv(data),
                           "cleaned_dataset.csv", "text/csv")

# ============================================================
# 5. PREPROCESSING
# ============================================================
elif page == "5. Preprocessing":
    st.subheader("⚙️ Data Preprocessing")
    data = current_data()
    if data is None:
        show_no_data()
    else:
        st.write("Choose the target column first. It will not be scaled or encoded as an input feature.")
        target = st.selectbox("Target column (label)", ["Select later"] + data.columns.tolist())
        scaling = st.selectbox("Numerical scaling method", ["StandardScaler", "MinMaxScaler"])
        if st.button("Prepare preprocessing preview"):
            if target == "Select later":
                st.warning("Select a target column to continue.")
            else:
                X = data.drop(columns=[target]).copy()
                if X.shape[1] == 0:
                    st.error("No feature columns remain after selecting the target.")
                else:
                    preprocessor, nums, cats = make_preprocessor(X, scaling)
                    try:
                        transformed = preprocessor.fit_transform(X)
                        try:
                            names = preprocessor.get_feature_names_out()
                        except Exception:
                            names = [f"feature_{i}" for i in range(transformed.shape[1])]
                        preview = pd.DataFrame(
                            transformed.toarray() if hasattr(transformed, "toarray") else transformed,
                            columns=names
                        )
                        st.session_state.processed_df = preview
                        st.session_state.target = target
                        mark_complete("5. Preprocessing")
                        st.success("Preprocessing preview generated.")
                        st.write(f"Numeric features: {len(nums)} | Categorical features: {len(cats)}")
                        st.dataframe(preview.head(10), use_container_width=True)
                    except Exception as exc:
                        st.error(f"Preprocessing failed: {exc}")
        if st.session_state.processed_df is not None:
            st.download_button("⬇️ Download processed features",
                               safe_download_csv(st.session_state.processed_df),
                               "processed_features.csv", "text/csv")

# ============================================================
# 6. TRAIN TEST SPLIT
# ============================================================
elif page == "6. Train-Test Split":
    st.subheader("✂️ Train-Test Split")
    data = current_data()
    if data is None:
        show_no_data()
    else:
        target = st.selectbox("Select target column", data.columns.tolist())
        test_size = st.slider("Test data percentage", 10, 40, 20, 5)
        random_state = st.number_input("Random state", min_value=0, max_value=9999, value=42)
        task = st.selectbox("Problem type", ["Classification", "Regression"])
        if st.button("Save split settings"):
            if data[target].isna().any():
                st.warning("Target column contains missing values. Clean these rows before training.")
            elif task == "Regression" and not pd.api.types.is_numeric_dtype(data[target]):
                st.error("For Regression, the target column must contain numeric values.")
            elif data.drop(columns=[target]).shape[1] == 0:
                st.error("Dataset needs at least one feature column besides the target.")
            else:
                changed_settings = (
                    st.session_state.target != target
                    or st.session_state.task != task
                )
                if changed_settings:
                    reset_model_state()
                st.session_state.target = target
                st.session_state.task = task
                st.session_state.train_test = {
                    "test_size": test_size / 100,
                    "random_state": int(random_state)
                }
                mark_complete("6. Train-Test Split")
                st.success(f"Settings saved: {100-test_size}% training / {test_size}% testing.")
        if st.session_state.train_test:
            st.info(f"Current target: {st.session_state.target} | Task: {st.session_state.task}")

# ============================================================
# 7. MODEL SELECTION + TRAINING
# ============================================================
elif page == "7. Model Selection":
    st.subheader("🤖 Model Selection & Training")
    data = current_data()
    if data is None:
        show_no_data()
    elif st.session_state.target is None or st.session_state.train_test is None:
        st.warning("Complete Train-Test Split settings first.")
    else:
        target = st.session_state.target
        task = st.session_state.task
        model_options = (
            ["Random Forest", "Decision Tree", "Logistic Regression",
             "K-Nearest Neighbors", "Support Vector Machine"]
            if task == "Classification"
            else ["Random Forest", "Decision Tree", "Linear Regression",
                  "K-Nearest Neighbors", "Support Vector Machine"]
        )
        model_name = st.selectbox("Choose algorithm", model_options)
        scaling = st.selectbox("Feature scaling", ["StandardScaler", "MinMaxScaler"])
        test_size = st.session_state.train_test["test_size"]
        random_state = st.session_state.train_test["random_state"]

        if st.button("🚀 Train Model", type="primary"):
            try:
                X = data.drop(columns=[target])
                y = data[target]
                if y.isna().any():
                    st.error("Target has missing values. Clean them before training.")
                    st.stop()
                X_train, X_test, y_train, y_test = split_dataset(
                    X, y, test_size, random_state, task
                )
                preprocessor, _, _ = make_preprocessor(X_train, scaling)
                estimator = get_model(task, model_name)
                if model_name == "K-Nearest Neighbors":
                    estimator.set_params(n_neighbors=min(5, len(X_train)))
                pipeline = Pipeline([
                    ("preprocessor", preprocessor),
                    ("model", estimator)
                ])
                pipeline.fit(X_train, y_train)
                predictions = pipeline.predict(X_test)

                if task == "Classification":
                    metrics = {
                        "Accuracy": accuracy_score(y_test, predictions),
                        "Precision (weighted)": precision_score(y_test, predictions, average="weighted", zero_division=0),
                        "Recall (weighted)": recall_score(y_test, predictions, average="weighted", zero_division=0),
                        "F1 Score (weighted)": f1_score(y_test, predictions, average="weighted", zero_division=0)
                    }
                else:
                    metrics = {
                        "MAE": mean_absolute_error(y_test, predictions),
                        "RMSE": float(np.sqrt(mean_squared_error(y_test, predictions))),
                        "R2 Score": r2_score(y_test, predictions)
                    }

                st.session_state.model_pipeline = pipeline
                st.session_state.model_name = model_name
                st.session_state.metrics = metrics
                st.session_state.y_test = y_test
                st.session_state.predictions = predictions
                st.session_state.task = task
                st.session_state.grid_search = None
                mark_complete("7. Model Selection")
                st.success("Model trained successfully!")
            except Exception as exc:
                st.error(f"Training failed: {exc}")

        if st.session_state.metrics is not None:
            st.markdown("#### Baseline model performance")
            metric_cols = st.columns(len(st.session_state.metrics))
            for col, (name, value) in zip(metric_cols, st.session_state.metrics.items()):
                col.metric(name, f"{value:.4f}")

# ============================================================
# 8. MODEL OPTIMIZATION
# ============================================================
elif page == "8. Model Optimization":
    st.subheader("🎯 Model Optimization – GridSearchCV")
    data = current_data()
    if data is None:
        show_no_data()
    elif st.session_state.target is None or st.session_state.train_test is None:
        st.warning("Complete Train-Test Split settings first.")
    else:
        target = st.session_state.target
        task = st.session_state.task
        model_options = (
            ["Random Forest", "Decision Tree", "Logistic Regression", "K-Nearest Neighbors"]
            if task == "Classification"
            else ["Random Forest", "Decision Tree", "Linear Regression", "K-Nearest Neighbors"]
        )
        model_name = st.selectbox("Model to optimize", model_options)
        scaling = st.selectbox("Scaling method", ["StandardScaler", "MinMaxScaler"])
        st.caption("GridSearchCV tries the parameter combinations below. This can take time on large datasets.")
        if st.button("Run GridSearchCV", type="primary"):
            try:
                X = data.drop(columns=[target])
                y = data[target]
                X_train, X_test, y_train, y_test = split_dataset(
                    X, y,
                    st.session_state.train_test["test_size"],
                    st.session_state.train_test["random_state"],
                    task
                )
                preprocessor, _, _ = make_preprocessor(X_train, scaling)
                estimator = get_model(task, model_name)
                pipeline = Pipeline([("preprocessor", preprocessor), ("model", estimator)])

                if model_name == "Random Forest":
                    grid = {"model__n_estimators": [100, 200], "model__max_depth": [None, 10]}
                elif model_name == "Decision Tree":
                    grid = {"model__max_depth": [None, 5, 10], "model__min_samples_split": [2, 5]}
                elif model_name == "Logistic Regression":
                    grid = {"model__C": [0.1, 1.0, 10.0]}
                elif model_name == "K-Nearest Neighbors":
                    valid_neighbors = [k for k in [3, 5, 7] if k <= len(X_train)]
                    if not valid_neighbors:
                        raise ValueError("Not enough training rows to optimize K-Nearest Neighbors.")
                    grid = {"model__n_neighbors": valid_neighbors}
                else:
                    grid = {}

                scoring = "f1_weighted" if task == "Classification" else "r2"
                cv = (
                    min(5, int(pd.Series(y_train).value_counts().min()))
                    if task == "Classification"
                    else min(5, len(y_train))
                )
                if cv < 2:
                    st.error("Not enough examples per class for cross-validation. Add more data or use baseline training.")
                    st.stop()
                search = GridSearchCV(pipeline, grid, cv=cv, scoring=scoring, n_jobs=-1)
                search.fit(X_train, y_train)
                predictions = search.best_estimator_.predict(X_test)
                if task == "Classification":
                    metrics = {
                        "Accuracy": accuracy_score(y_test, predictions),
                        "Precision (weighted)": precision_score(y_test, predictions, average="weighted", zero_division=0),
                        "Recall (weighted)": recall_score(y_test, predictions, average="weighted", zero_division=0),
                        "F1 Score (weighted)": f1_score(y_test, predictions, average="weighted", zero_division=0)
                    }
                else:
                    metrics = {
                        "MAE": mean_absolute_error(y_test, predictions),
                        "RMSE": float(np.sqrt(mean_squared_error(y_test, predictions))),
                        "R2 Score": r2_score(y_test, predictions)
                    }
                st.session_state.model_pipeline = search.best_estimator_
                st.session_state.model_name = model_name + " (Optimized)"
                st.session_state.metrics = metrics
                st.session_state.y_test = y_test
                st.session_state.predictions = predictions
                st.session_state.grid_search = {
                    "best_params": search.best_params_,
                    "best_cv_score": float(search.best_score_)
                }
                mark_complete("8. Model Optimization")
                st.success("GridSearchCV completed successfully!")
            except Exception as exc:
                st.error(f"Optimization failed: {exc}")

        if st.session_state.grid_search:
            st.markdown("#### Best parameters")
            st.json(st.session_state.grid_search["best_params"])
            st.metric("Best cross-validation score", f"{st.session_state.grid_search['best_cv_score']:.4f}")

# ============================================================
# 9. RESULTS + DOWNLOAD
# ============================================================
elif page == "9. Results & Download":
    st.subheader("🏆 Model Results & Export")
    if st.session_state.model_pipeline is None or st.session_state.metrics is None:
        st.info("Train a model first in **7. Model Selection** or run **8. Model Optimization**.")
    else:
        mark_complete("9. Results & Download")
        st.write(f"**Model:** {st.session_state.model_name}")
        st.write(f"**Problem type:** {st.session_state.task}")
        cols = st.columns(len(st.session_state.metrics))
        for col, (name, value) in zip(cols, st.session_state.metrics.items()):
            col.metric(name, f"{value:.4f}")

        y_test = st.session_state.y_test
        predictions = st.session_state.predictions

        if st.session_state.task == "Classification":
            labels = sorted(pd.Series(y_test).astype(str).unique().tolist())
            cm = confusion_matrix(y_test.astype(str), pd.Series(predictions).astype(str), labels=labels)
            fig = px.imshow(cm, text_auto=True, x=labels, y=labels,
                            labels={"x": "Predicted", "y": "Actual", "color": "Count"},
                            title="Confusion Matrix", color_continuous_scale="Blues")
            st.plotly_chart(fig, use_container_width=True)
            report = classification_report(y_test, predictions, output_dict=True, zero_division=0)
            st.markdown("#### Classification report")
            st.dataframe(pd.DataFrame(report).T, use_container_width=True)
        else:
            result_df = pd.DataFrame({"Actual": y_test, "Predicted": predictions})
            fig = px.scatter(result_df, x="Actual", y="Predicted", title="Actual vs Predicted")
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(result_df.head(20), use_container_width=True)

        results_df = pd.DataFrame({
            "Actual": pd.Series(y_test).reset_index(drop=True),
            "Predicted": pd.Series(predictions).reset_index(drop=True)
        })
        st.download_button("⬇️ Download predictions CSV", safe_download_csv(results_df),
                           "model_predictions.csv", "text/csv")

        metrics_json = json.dumps({
            "model": st.session_state.model_name,
            "task": st.session_state.task,
            "metrics": st.session_state.metrics,
            "optimization": st.session_state.grid_search
        }, indent=2)
        st.download_button("⬇️ Download metrics report (JSON)", metrics_json,
                           "model_report.json", "application/json")

        model_bytes = io.BytesIO()
        joblib.dump(st.session_state.model_pipeline, model_bytes)
        st.download_button("⬇️ Download trained model", model_bytes.getvalue(),
                           "trained_model.joblib", "application/octet-stream")

st.markdown("---")
st.caption("ML AutoPilot | Machine Learning Automation Platform")
