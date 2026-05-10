import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go

from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Amazon Data Analysis Dashboard",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────
# THEME / CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
    :root {
        --bg-dark: #0f1117;
        --card-bg: rgba(255,255,255,0.04);
        --accent: #7c5cbf;
        --accent-light: #b39ddb;
        --text: #e8e0f0;
    }
    .stApp { background-color: #0f1117; color: var(--text); }
    h1, h2, h3 { color: #b39ddb !important; font-family: 'Georgia', serif; }
    .metric-card {
        background: rgba(124, 92, 191, 0.15);
        border: 1px solid #7c5cbf;
        border-radius: 12px;
        padding: 1.2rem 1rem;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    .metric-card .value { font-size: 2rem; font-weight: bold; color: #b39ddb; }
    .metric-card .label { font-size: 0.85rem; color: #9e9e9e; margin-top: 4px; }
    .section-divider { border-top: 1px solid #7c5cbf33; margin: 2rem 0; }
    .stTabs [data-baseweb="tab"] { color: #b39ddb !important; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# DATA LOADING & PREPROCESSING
# ─────────────────────────────────────────────
@st.cache_data
def load_and_clean():
    df = pd.read_csv("amazon.csv")

    df['discounted_price_num'] = pd.to_numeric(
        df['discounted_price'].astype(str).str.replace('₹','').str.replace(',',''), errors='coerce')
    df['actual_price_num'] = pd.to_numeric(
        df['actual_price'].astype(str).str.replace('₹','').str.replace(',',''), errors='coerce')
    df['discount_percentage_num'] = pd.to_numeric(
        df['discount_percentage'].astype(str).str.replace('%',''), errors='coerce')
    df['rating_count_num'] = pd.to_numeric(
        df['rating_count'].astype(str).str.replace(',',''), errors='coerce')
    df['rating'] = pd.to_numeric(df['rating'], errors='coerce')
    df['main_category'] = df['category'].str.split('|').str[0]

    return df

@st.cache_data
def build_model(df):
    FEATURES = ['actual_price_num', 'discount_percentage_num', 'rating', 'rating_count_num']
    TARGET   = 'discounted_price_num'

    df_model = df[FEATURES + [TARGET]].dropna()
    X = df_model[FEATURES]
    y = df_model[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    models = {
        'OLS':          LinearRegression(),
        'Ridge (α=1)':  Ridge(alpha=1.0),
        'Lasso (α=1)':  Lasso(alpha=1.0, max_iter=5000),
    }

    results = {}
    for name, m in models.items():
        m.fit(X_train_sc, y_train)
        pred = m.predict(X_test_sc)
        results[name] = {
            'model':   m,
            'pred':    pred,
            'MAE':     round(mean_absolute_error(y_test, pred), 2),
            'RMSE':    round(np.sqrt(mean_squared_error(y_test, pred)), 2),
            'R2':      round(r2_score(y_test, pred), 4),
            'R2_train':round(r2_score(y_train, m.predict(X_train_sc)), 4),
        }

    ols      = models['OLS']
    y_pred   = results['OLS']['pred']
    residuals = y_test.values - y_pred

    cv_scores = cross_val_score(LinearRegression(), X_train_sc, y_train, cv=5, scoring='r2')

    return {
        'FEATURES': FEATURES,
        'TARGET':   TARGET,
        'df_model': df_model,
        'X_train_sc': X_train_sc,
        'X_test_sc':  X_test_sc,
        'y_train':  y_train,
        'y_test':   y_test,
        'scaler':   scaler,
        'ols':      ols,
        'y_pred':   y_pred,
        'residuals':residuals,
        'results':  results,
        'cv_scores':cv_scores,
    }


# ─────────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────────
try:
    df = load_and_clean()
    md = build_model(df)
except FileNotFoundError:
    st.error("❌ `amazon.csv` not found. Place it in the same folder as `app.py`.")
    st.stop()

# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.title("🛒 Amazon Analysis")
    st.markdown("---")
    section = st.radio("Navigate to:", [
        "📋 Overview",
        "🔧 Preprocessing",
        "📊 EDA",
        "🤖 Modeling",
        "🔮 Predict",
    ])
    st.markdown("---")
    st.markdown("**Dataset:** Amazon Electronics")
    st.markdown(f"**Rows:** {len(df):,}")
    st.markdown(f"**Features used:** 4")
    st.markdown(f"**Model R²:** `{md['results']['OLS']['R2']}`")


# ═══════════════════════════════════════════════
# SECTION: OVERVIEW
# ═══════════════════════════════════════════════
if section == "📋 Overview":
    st.title("🛒 Amazon Product Data — Full Analysis Dashboard")
    st.markdown("This dashboard walks through the complete data analysis pipeline: **Collection → Preprocessing → EDA → Modeling**.")

    st.markdown("### 📌 Pipeline Summary")
    cols = st.columns(4)
    steps = [
        ("📥", "1. Collection", "Loaded amazon.csv with 1,465 product records"),
        ("🧹", "2. Preprocessing", "Cleaned ₹/% symbols, handled nulls, extracted categories"),
        ("📊", "3. EDA", "Distributions, correlations, scatter plots, category analysis"),
        ("🤖", "4. Modeling", "OLS, Ridge, Lasso regression — R² = 0.95"),
    ]
    for col, (icon, title, desc) in zip(cols, steps):
        with col:
            st.markdown(f"""
            <div class="metric-card">
                <div class="value">{icon}</div>
                <div style="font-weight:bold;color:#b39ddb;margin:8px 0 4px">{title}</div>
                <div class="label">{desc}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### 📈 Key Metrics")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Total Products", f"{len(df):,}")
    m2.metric("Avg. Rating", f"{df['rating'].mean():.2f} ⭐")
    m3.metric("Avg. Actual Price", f"₹{df['actual_price_num'].mean():,.0f}")
    m4.metric("Avg. Discounted Price", f"₹{df['discounted_price_num'].mean():,.0f}")
    m5.metric("Model R²", f"{md['results']['OLS']['R2']}")

    st.markdown("---")
    st.markdown("### 🔍 Raw Data Preview")
    st.dataframe(df[['product_name','main_category','actual_price_num','discounted_price_num',
                      'discount_percentage_num','rating','rating_count_num']].head(10),
                 use_container_width=True)


# ═══════════════════════════════════════════════
# SECTION: PREPROCESSING
# ═══════════════════════════════════════════════
elif section == "🔧 Preprocessing":
    st.title("🔧 Data Preprocessing")
    st.markdown("Raw Amazon data contains prices as strings like `₹1,499` and discounts like `53%`. We cleaned these into numeric values.")

    st.markdown("### Before vs. After Cleaning")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Raw (before)**")
        raw_sample = df[['discounted_price','actual_price','discount_percentage','rating','rating_count']].head(5)
        st.dataframe(raw_sample, use_container_width=True)
    with col2:
        st.markdown("**Cleaned (after)**")
        clean_sample = df[['discounted_price_num','actual_price_num','discount_percentage_num','rating','rating_count_num']].head(5)
        st.dataframe(clean_sample, use_container_width=True)

    st.markdown("---")
    st.markdown("### Missing Values After Cleaning")
    FEATURES = ['actual_price_num','discount_percentage_num','rating','rating_count_num','discounted_price_num']
    null_counts = df[FEATURES].isnull().sum().reset_index()
    null_counts.columns = ['Feature', 'Missing Values']
    null_counts['% Missing'] = (null_counts['Missing Values'] / len(df) * 100).round(2)
    st.dataframe(null_counts, use_container_width=True)

    st.markdown("---")
    st.markdown("### 📊 Descriptive Statistics (Cleaned Data)")
    st.dataframe(df[FEATURES].describe().round(2), use_container_width=True)

    st.markdown("---")
    st.markdown("### 🏷️ Category Extraction")
    st.markdown("The raw `category` column contains nested paths like `Electronics|Headphones|...`. We extracted the **top-level category**.")
    cat_sample = df[['category','main_category']].head(6)
    st.dataframe(cat_sample, use_container_width=True)


# ═══════════════════════════════════════════════
# SECTION: EDA
# ═══════════════════════════════════════════════
elif section == "📊 EDA":
    st.title("📊 Exploratory Data Analysis")

    tab1, tab2, tab3, tab4 = st.tabs(["Distributions", "Correlation", "Scatter Plots", "Categories"])

    # ── TAB 1: Distributions ──
    with tab1:
        st.subheader("Price & Rating Distributions")
        col1, col2 = st.columns(2)

        with col1:
            fig, ax = plt.subplots(figsize=(7, 4), facecolor='#0f1117')
            ax.set_facecolor('#1a1a2e')
            data = df[df['discounted_price_num'] < 20000]['discounted_price_num'].dropna()
            ax.hist(data, bins=40, color='#7c5cbf', edgecolor='white', linewidth=0.3)
            ax.set_title('Discounted Price Distribution (< ₹20k)', color='#b39ddb', fontweight='bold')
            ax.set_xlabel('Price (₹)', color='#e8e0f0')
            ax.set_ylabel('Count', color='#e8e0f0')
            ax.tick_params(colors='#e8e0f0')
            for spine in ax.spines.values(): spine.set_color('#333')
            plt.tight_layout()
            st.pyplot(fig)

        with col2:
            fig, ax = plt.subplots(figsize=(7, 4), facecolor='#0f1117')
            ax.set_facecolor('#1a1a2e')
            ax.hist(df['rating'].dropna(), bins=20, color='#5c9cbf', edgecolor='white', linewidth=0.3)
            ax.set_title('Rating Distribution', color='#b39ddb', fontweight='bold')
            ax.set_xlabel('Rating (0–5)', color='#e8e0f0')
            ax.set_ylabel('Count', color='#e8e0f0')
            ax.tick_params(colors='#e8e0f0')
            for spine in ax.spines.values(): spine.set_color('#333')
            plt.tight_layout()
            st.pyplot(fig)

        col3, col4 = st.columns(2)
        with col3:
            fig, ax = plt.subplots(figsize=(7, 4), facecolor='#0f1117')
            ax.set_facecolor('#1a1a2e')
            ax.hist(df['discount_percentage_num'].dropna(), bins=30, color='#bf7c5c', edgecolor='white', linewidth=0.3)
            ax.set_title('Discount % Distribution', color='#b39ddb', fontweight='bold')
            ax.set_xlabel('Discount (%)', color='#e8e0f0')
            ax.tick_params(colors='#e8e0f0')
            for spine in ax.spines.values(): spine.set_color('#333')
            plt.tight_layout()
            st.pyplot(fig)

        with col4:
            fig, ax = plt.subplots(figsize=(7, 4), facecolor='#0f1117')
            ax.set_facecolor('#1a1a2e')
            data_rc = df[df['rating_count_num'] < 50000]['rating_count_num'].dropna()
            ax.hist(data_rc, bins=40, color='#5cbf7c', edgecolor='white', linewidth=0.3)
            ax.set_title('Rating Count Distribution (< 50k)', color='#b39ddb', fontweight='bold')
            ax.set_xlabel('Number of Ratings', color='#e8e0f0')
            ax.tick_params(colors='#e8e0f0')
            for spine in ax.spines.values(): spine.set_color('#333')
            plt.tight_layout()
            st.pyplot(fig)

    # ── TAB 2: Correlation ──
    with tab2:
        st.subheader("Correlation Matrix")
        FEATURES = ['actual_price_num','discount_percentage_num','rating','rating_count_num','discounted_price_num']
        corr = df[FEATURES].dropna().corr()

        fig, ax = plt.subplots(figsize=(8, 6), facecolor='#0f1117')
        ax.set_facecolor('#0f1117')
        sns.heatmap(corr, annot=True, cmap='coolwarm', fmt='.2f',
                    linewidths=0.5, ax=ax, annot_kws={'color':'white'})
        ax.set_title('Pearson Correlation Matrix', color='#b39ddb', fontweight='bold')
        plt.xticks(color='#e8e0f0', rotation=30, ha='right')
        plt.yticks(color='#e8e0f0', rotation=0)
        plt.tight_layout()
        st.pyplot(fig)

        st.markdown("**Correlation with target (`discounted_price_num`):**")
        corr_target = corr['discounted_price_num'].drop('discounted_price_num').sort_values(ascending=False)
        st.dataframe(corr_target.rename("Pearson r").to_frame(), use_container_width=False)

    # ── TAB 3: Scatter Plots ──
    with tab3:
        st.subheader("Feature vs. Target Scatter Plots")
        FEATURES_DISPLAY = {
            'actual_price_num':        'Actual Price (₹)',
            'discount_percentage_num': 'Discount (%)',
            'rating':                  'Rating (0–5)',
            'rating_count_num':        'Rating Count',
        }
        selected_feat = st.selectbox("Select feature:", list(FEATURES_DISPLAY.keys()),
                                     format_func=lambda x: FEATURES_DISPLAY[x])
        plot_df = df[['discounted_price_num', selected_feat, 'main_category']].dropna()
        plot_df = plot_df[plot_df['discounted_price_num'] < 50000]

        fig = px.scatter(plot_df, x=selected_feat, y='discounted_price_num',
                         color='main_category', opacity=0.5,
                         labels={selected_feat: FEATURES_DISPLAY[selected_feat],
                                 'discounted_price_num': 'Discounted Price (₹)'},
                         title=f"{FEATURES_DISPLAY[selected_feat]} vs. Discounted Price",
                         template='plotly_dark')
        fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(20,10,40,0.8)')
        st.plotly_chart(fig, use_container_width=True)

    # ── TAB 4: Categories ──
    with tab4:
        st.subheader("Top Categories & Pricing")
        cat_counts = df['main_category'].value_counts().head(10)

        fig = px.bar(cat_counts, orientation='h', title='Top 10 Categories by Product Count',
                     labels={'value':'Count','index':'Category'}, template='plotly_dark',
                     color=cat_counts.values, color_continuous_scale='Purples')
        fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', showlegend=False, yaxis={'autorange':'reversed'})
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("---")
        st.subheader("Average Price by Category")
        cat_price = df.groupby('main_category')[['actual_price_num','discounted_price_num']].mean().round(0)
        cat_price = cat_price.sort_values('discounted_price_num', ascending=False).head(10)

        fig2 = px.bar(cat_price, barmode='group', title='Avg Price vs Avg Discounted Price by Category',
                      template='plotly_dark', labels={'value':'Price (₹)','main_category':'Category'})
        fig2.update_layout(paper_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig2, use_container_width=True)


# ═══════════════════════════════════════════════
# SECTION: MODELING
# ═══════════════════════════════════════════════
elif section == "🤖 Modeling":
    st.title("🤖 Linear Regression Modeling")

    tab1, tab2, tab3, tab4 = st.tabs(["Coefficients", "Evaluation", "Residuals", "Model Comparison"])

    # ── TAB 1: Coefficients ──
    with tab1:
        st.subheader("OLS Linear Regression — Learned Coefficients")
        st.markdown("""
        Ordinary Least Squares minimizes the **Sum of Squared Residuals**:
        
        `ŷ = β₀ + β₁·actual_price + β₂·discount% + β₃·rating + β₄·rating_count`
        """)

        ols = md['ols']
        FEATURES = md['FEATURES']
        coefs = pd.Series(ols.coef_, index=FEATURES)
        colors = ['tomato' if c < 0 else '#7c5cbf' for c in coefs.sort_values().values]

        fig, ax = plt.subplots(figsize=(9, 4), facecolor='#0f1117')
        ax.set_facecolor('#1a1a2e')
        bars = ax.barh(coefs.sort_values().index, coefs.sort_values().values, color=colors, edgecolor='white')
        ax.axvline(0, color='white', linewidth=0.8, linestyle='--')
        ax.set_xlabel('Coefficient Value (₹ per std deviation)', color='#e8e0f0')
        ax.set_title('OLS Feature Coefficients (standardized)', color='#b39ddb', fontweight='bold')
        ax.tick_params(colors='#e8e0f0')
        for spine in ax.spines.values(): spine.set_color('#333')
        for bar, val in zip(bars, coefs.sort_values().values):
            ax.text(val + (80 if val >= 0 else -80), bar.get_y() + bar.get_height()/2,
                    f'{val:,.0f}', va='center', ha='left' if val >= 0 else 'right',
                    fontsize=10, color='white')
        plt.tight_layout()
        st.pyplot(fig)

        st.markdown("### Interpretation")
        st.markdown(f"""
        | Feature | Coefficient (₹) | Meaning |
        |---------|-----------------|---------|
        | `actual_price_num` | **+{ols.coef_[0]:,.0f}** | Most important — 1 std (~₹10,884) increase adds ₹{ols.coef_[0]:,.0f} to final price |
        | `discount_percentage_num` | **{ols.coef_[1]:,.0f}** | Higher discount → lower final price ✅ |
        | `rating` | **{ols.coef_[2]:,.0f}** | Weak effect — better-rated items slightly cheaper |
        | `rating_count_num` | **+{ols.coef_[3]:,.0f}** | Very weak positive effect |
        | Intercept | **₹{ols.intercept_:,.0f}** | Baseline price when all features = 0 |
        """)

    # ── TAB 2: Evaluation ──
    with tab2:
        st.subheader("Model Evaluation Metrics")
        r = md['results']['OLS']

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("MAE", f"₹{r['MAE']:,.0f}", help="Mean Absolute Error")
        col2.metric("RMSE", f"₹{r['RMSE']:,.0f}", help="Root Mean Squared Error")
        col3.metric("Test R²", f"{r['R2']}", help="% variance explained on test set")
        col4.metric("Train R²", f"{r['R2_train']}", help="% variance explained on training set")

        st.markdown("---")
        st.subheader("Cross-Validation (5-Fold)")
        cv = md['cv_scores']
        cv_df = pd.DataFrame({'Fold': range(1, 6), 'R²': cv.round(4)})

        fig = px.bar(cv_df, x='Fold', y='R²', title='5-Fold Cross-Validation R² Scores',
                     template='plotly_dark', color='R²', color_continuous_scale='Purples',
                     range_y=[0.85, 1.0])
        fig.add_hline(y=cv.mean(), line_dash='dash', line_color='orange',
                      annotation_text=f'Mean={cv.mean():.4f}')
        fig.update_layout(paper_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig, use_container_width=True)

        train_r2 = md['results']['OLS']['R2_train']
        test_r2  = md['results']['OLS']['R2']
        gap = train_r2 - test_r2
        st.info(f"**Overfitting check:** Train R² = {train_r2} | Test R² = {test_r2} | Gap = {gap:.4f} → {'✅ No overfitting (gap < 0.05)' if gap < 0.05 else '⚠️ Possible overfitting'}")

    # ── TAB 3: Residuals ──
    with tab3:
        st.subheader("Residual Analysis")
        residuals = md['residuals']
        y_pred    = md['y_pred']

        col1, col2 = st.columns(2)
        with col1:
            fig, ax = plt.subplots(figsize=(7, 5), facecolor='#0f1117')
            ax.set_facecolor('#1a1a2e')
            ax.scatter(y_pred, residuals, alpha=0.3, s=8, color='#7c5cbf')
            ax.axhline(0, color='red', linestyle='--', linewidth=1.2)
            ax.set_xlabel('Predicted Price (₹)', color='#e8e0f0')
            ax.set_ylabel('Residuals (₹)', color='#e8e0f0')
            ax.set_title('Residuals vs. Predicted', color='#b39ddb', fontweight='bold')
            ax.tick_params(colors='#e8e0f0')
            for spine in ax.spines.values(): spine.set_color('#333')
            plt.tight_layout()
            st.pyplot(fig)

        with col2:
            fig, ax = plt.subplots(figsize=(7, 5), facecolor='#0f1117')
            ax.set_facecolor('#1a1a2e')
            ax.hist(residuals, bins=50, color='#7c5cbf', edgecolor='white', linewidth=0.3)
            ax.set_xlabel('Residual (₹)', color='#e8e0f0')
            ax.set_ylabel('Count', color='#e8e0f0')
            ax.set_title('Distribution of Residuals', color='#b39ddb', fontweight='bold')
            ax.tick_params(colors='#e8e0f0')
            for spine in ax.spines.values(): spine.set_color('#333')
            plt.tight_layout()
            st.pyplot(fig)

        st.markdown(f"""
        **Residual stats:**
        - Mean: `{residuals.mean():.2f}` (should be ≈ 0 ✅)
        - Std:  `{residuals.std():,.2f} ₹`
        - The slight right skew in residuals is caused by expensive outlier products — a log-transform on the target could reduce this.
        """)

    # ── TAB 4: Model Comparison ──
    with tab4:
        st.subheader("OLS vs. Ridge vs. Lasso")

        results_df = pd.DataFrame([
            {'Model': name, 'MAE': v['MAE'], 'RMSE': v['RMSE'], 'R²': v['R2']}
            for name, v in md['results'].items()
        ])
        st.dataframe(results_df, use_container_width=True)

        fig = go.Figure()
        colors_bar = ['#7c5cbf', '#5cbf7c', '#bf5c5c']
        for metric, col_name in [('MAE','MAE (₹)'), ('RMSE','RMSE (₹)'), ('R²','R²')]:
            fig.add_trace(go.Bar(name=metric,
                                 x=results_df['Model'],
                                 y=results_df[metric],
                                 text=results_df[metric].astype(str),
                                 textposition='outside'))

        fig.update_layout(barmode='group', title='Model Comparison: MAE / RMSE / R²',
                          template='plotly_dark', paper_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig, use_container_width=True)

        st.info("""
        **Finding:** All three models perform identically (R² ≈ 0.9507).
        This is because `actual_price_num` is highly linear and dominant — 
        regularization adds no benefit when a single strong predictor exists.
        """)

        st.markdown("### Lasso Regularization Path")
        alphas = np.logspace(-1, 4, 60)
        coef_paths = []
        for a in alphas:
            m = Lasso(alpha=a, max_iter=5000)
            m.fit(md['X_train_sc'], md['y_train'])
            coef_paths.append(m.coef_.copy())
        coef_paths = np.array(coef_paths)

        fig2, ax = plt.subplots(figsize=(10, 5), facecolor='#0f1117')
        ax.set_facecolor('#1a1a2e')
        pal = ['#7c5cbf','#5cbf7c','#bf5c5c','#5c9cbf']
        for i, feat in enumerate(md['FEATURES']):
            ax.plot(alphas, coef_paths[:, i], linewidth=2, label=feat, color=pal[i])
        ax.set_xscale('log')
        ax.axhline(0, color='white', linewidth=0.7, linestyle='--')
        ax.set_xlabel('Lambda (log scale)', color='#e8e0f0')
        ax.set_ylabel('Coefficient (₹)', color='#e8e0f0')
        ax.set_title('Lasso Regularization Path\n(actual_price persists longest — weakest features zeroed first)',
                     color='#b39ddb', fontweight='bold')
        ax.legend(facecolor='#1a1a2e', labelcolor='white')
        ax.tick_params(colors='#e8e0f0')
        for spine in ax.spines.values(): spine.set_color('#333')
        plt.tight_layout()
        st.pyplot(fig2)


# ═══════════════════════════════════════════════
# SECTION: PREDICT
# ═══════════════════════════════════════════════
elif section == "🔮 Predict":
    st.title("🔮 Predict Discounted Price")
    st.markdown("Use the trained OLS model to predict the discounted price of a hypothetical Amazon product.")

    st.markdown("---")
    col1, col2 = st.columns(2)
    with col1:
        actual_price = st.slider("Actual Price (₹)", min_value=100, max_value=100000,
                                 value=5000, step=100)
        discount_pct = st.slider("Discount Percentage (%)", min_value=0, max_value=90,
                                 value=30, step=1)
    with col2:
        rating = st.slider("Customer Rating", min_value=1.0, max_value=5.0,
                           value=4.0, step=0.1)
        rating_count = st.slider("Number of Ratings", min_value=0, max_value=50000,
                                 value=500, step=100)

    if st.button("🔮 Predict", type="primary"):
        new_product = pd.DataFrame([{
            'actual_price_num':        float(actual_price),
            'discount_percentage_num': float(discount_pct),
            'rating':                  float(rating),
            'rating_count_num':        float(rating_count),
        }])
        new_scaled = md['scaler'].transform(new_product)
        predicted  = md['ols'].predict(new_scaled)[0]
        expected   = actual_price * (1 - discount_pct / 100)

        c1, c2, c3 = st.columns(3)
        c1.metric("🤖 Model Prediction", f"₹{predicted:,.0f}")
        c2.metric("📐 Formula Estimate", f"₹{expected:,.0f}",
                  help="actual_price × (1 - discount/100)")
        c3.metric("Δ Difference", f"₹{abs(predicted - expected):,.0f}")

        st.markdown("---")
        st.markdown(f"""
        **Interpretation:**
        - Model predicts this product would sell for **₹{predicted:,.0f}**
        - The simple formula gives **₹{expected:,.0f}**
        - The ₹{abs(predicted - expected):,.0f} gap comes from the influence of rating and rating count features
        """)

    st.markdown("---")
    st.markdown("### 📊 How does your input compare to the dataset?")
    fig, ax = plt.subplots(figsize=(10, 3), facecolor='#0f1117')
    ax.set_facecolor('#1a1a2e')
    data = df[df['discounted_price_num'] < 30000]['discounted_price_num'].dropna()
    ax.hist(data, bins=60, color='#7c5cbf', alpha=0.7, edgecolor='white', linewidth=0.2)
    expected_here = actual_price * (1 - discount_pct / 100)
    ax.axvline(expected_here, color='orange', linewidth=2, linestyle='--',
               label=f'Your product ≈ ₹{expected_here:,.0f}')
    ax.set_xlabel('Discounted Price (₹)', color='#e8e0f0')
    ax.set_ylabel('Count', color='#e8e0f0')
    ax.set_title('Your product vs. price distribution', color='#b39ddb', fontweight='bold')
    ax.legend(facecolor='#1a1a2e', labelcolor='white')
    ax.tick_params(colors='#e8e0f0')
    for spine in ax.spines.values(): spine.set_color('#333')
    plt.tight_layout()
    st.pyplot(fig)

st.markdown("---")
st.caption("Dashboard — Amazon Product Data Analysis | Labs 3 → 7")
