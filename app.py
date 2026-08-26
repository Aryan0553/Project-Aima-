import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
import shap


# =====================================================
# PAGE CONFIG
# =====================================================

st.set_page_config(
    page_title="SalesAI",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =====================================================
# CUSTOM CSS
# =====================================================

st.markdown("""
<style>

#MainMenu {
    visibility: hidden;
}

footer {
    visibility: hidden;
}

header {
    visibility: hidden;
}

.block-container {
    max-width: 1450px;
    padding-top: 2rem;
}

.login-box {
    max-width: 450px;
    margin: 100px auto;
    padding: 40px;
    border-radius: 20px;
    background: #161b22;
    border: 1px solid #30363d;
}

.title {
    font-size: 38px;
    font-weight: 800;
}

.subtitle {
    color: #8b949e;
    font-size: 16px;
}

.kpi {
    padding: 22px;
    border-radius: 16px;
    background: #161b22;
    border: 1px solid #30363d;
}

.kpi-title {
    color: #8b949e;
    font-size: 13px;
}

.kpi-value {
    font-size: 28px;
    font-weight: 800;
}

.insight {
    padding: 18px;
    border-radius: 15px;
    background: #161b22;
    border: 1px solid #30363d;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# LOGIN SYSTEM
# =====================================================

if "logged_in" not in st.session_state:
    st.session_state.logged_in = False


if not st.session_state.logged_in:

    st.markdown(
        '<div class="login-box">',
        unsafe_allow_html=True
    )

    st.markdown(
        "## 📊 SalesAI"
    )

    st.caption(
        "Revenue Intelligence Platform"
    )

    st.divider()

    username = st.text_input(
        "Username"
    )

    password = st.text_input(
        "Password",
        type="password"
    )

    login = st.button(
        "🔐 Login",
        use_container_width=True
    )

    if login:

        # DEMO LOGIN
        if (
            username == "admin"
            and password == "admin123"
        ):

            st.session_state.logged_in = True

            st.rerun()

        else:

            st.error(
                "Invalid username or password"
            )

    st.info(
        "Demo login: admin / admin123"
    )

    st.markdown(
        "</div>",
        unsafe_allow_html=True
    )

    st.stop()


# =====================================================
# LOAD DATA
# =====================================================

@st.cache_data
def load_data():

    data = pd.read_csv(
        "data/sales.csv"
    )

    data["Date"] = pd.to_datetime(
        data["Date"]
    )

    return data


@st.cache_resource
def load_models():

    rf = joblib.load(
        "models/random_forest.pkl"
    )

    xgb = joblib.load(
        "models/xgboost.pkl"
    )

    features = joblib.load(
        "models/features.pkl"
    )

    return rf, xgb, features


df = load_data()

rf_model, xgb_model, features = load_models()


# =====================================================
# SIDEBAR
# =====================================================

st.sidebar.markdown(
    "# 📊 SalesAI"
)

st.sidebar.caption(
    "Revenue Intelligence Platform"
)

st.sidebar.divider()


if "page" not in st.session_state:
    st.session_state.page = "Dashboard"


pages = {
    "🏠 Dashboard": "Dashboard",
    "📈 Sales Analytics": "Sales Analytics",
    "🔮 AI Forecast": "AI Forecast",
    "🤖 AI Lab": "AI Lab",
    "🧠 Explainable AI": "Explainable AI",
    "🏆 Product Intelligence": "Product Intelligence",
    "💰 Revenue Optimizer": "Revenue Optimizer",
    "📦 Inventory Advisor": "Inventory Advisor",
    "📁 Data Explorer": "Data Explorer"
}


for label, value in pages.items():

    if st.sidebar.button(
        label,
        use_container_width=True
    ):

        st.session_state.page = value


st.sidebar.divider()

st.sidebar.success(
    "● ML System Online"
)

st.sidebar.info(
    f"Dataset: {len(df):,} records"
)

st.sidebar.info(
    f"Products: {df['Product'].nunique()}"
)


if st.sidebar.button(
    "🚪 Logout",
    use_container_width=True
):

    st.session_state.logged_in = False

    st.rerun()


# =====================================================
# COMMON DATA
# =====================================================

daily_sales = (
    df.groupby("Date")["Revenue"]
    .sum()
    .reset_index()
)


product_sales = (
    df.groupby("Product")
    .agg(
        Revenue=("Revenue", "sum"),
        Quantity=("Quantity", "sum"),
        Price=("Price", "mean")
    )
    .reset_index()
    .sort_values(
        "Revenue",
        ascending=False
    )
)


total_revenue = df["Revenue"].sum()

total_quantity = df["Quantity"].sum()

best_product = (
    product_sales.iloc[0]["Product"]
)

average_daily = (
    daily_sales["Revenue"].mean()
)


# =====================================================
# HEADER
# =====================================================

st.markdown(
    '<div class="title">📊 SalesAI Revenue Intelligence</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">AI-powered sales forecasting and revenue optimization</div>',
    unsafe_allow_html=True
)


# =====================================================
# DASHBOARD
# =====================================================

if st.session_state.page == "Dashboard":

    st.header(
        "Executive Dashboard"
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "💰 Revenue",
        f"₹{total_revenue:,.0f}"
    )

    c2.metric(
        "📦 Units Sold",
        f"{total_quantity:,}"
    )

    c3.metric(
        "🏆 Best Product",
        best_product
    )

    c4.metric(
        "📊 Avg Daily Revenue",
        f"₹{average_daily:,.0f}"
    )


    st.divider()


    fig = px.area(
        daily_sales,
        x="Date",
        y="Revenue",
        title="📈 Revenue Trend"
    )

    fig.update_layout(
        template="plotly_dark",
        height=450
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


    c1, c2 = st.columns(2)


    with c1:

        fig = px.bar(
            product_sales,
            x="Product",
            y="Revenue",
            title="🏆 Revenue by Product"
        )

        fig.update_layout(
            template="plotly_dark"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )


    with c2:

        fig = px.pie(
            product_sales,
            names="Product",
            values="Quantity",
            title="📦 Sales Distribution"
        )

        fig.update_layout(
            template="plotly_dark"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )


# =====================================================
# SALES ANALYTICS
# =====================================================

elif st.session_state.page == "Sales Analytics":

    st.header(
        "📈 Sales Analytics"
    )

    period = st.selectbox(
        "Analysis Period",
        [
            "All Time",
            "Last 90 Days",
            "Last 30 Days"
        ]
    )


    if period == "Last 30 Days":

        filtered = df[
            df["Date"] >=
            df["Date"].max()
            - pd.Timedelta(days=30)
        ]

    elif period == "Last 90 Days":

        filtered = df[
            df["Date"] >=
            df["Date"].max()
            - pd.Timedelta(days=90)
        ]

    else:

        filtered = df.copy()


    sales = (
        filtered.groupby("Date")
        ["Revenue"]
        .sum()
        .reset_index()
    )


    fig = px.line(
        sales,
        x="Date",
        y="Revenue",
        markers=True,
        title=f"Revenue — {period}"
    )

    fig.update_layout(
        template="plotly_dark",
        height=500
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


# =====================================================
# AI LAB
# =====================================================

elif st.session_state.page == "AI Lab":

    st.header(
        "🤖 AI Model Laboratory"
    )

    st.write(
        "Compare machine learning models used for revenue forecasting."
    )


    comparison = pd.read_csv(
        "models/model_comparison.csv"
    )


    st.subheader(
        "Model Performance"
    )

    st.dataframe(
        comparison,
        use_container_width=True
    )


    fig = px.bar(
        comparison,
        x="Model",
        y="RMSE",
        title="RMSE Comparison",
        text_auto=".2s"
    )

    fig.update_layout(
        template="plotly_dark"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


    best_model = comparison.loc[
        comparison["RMSE"].idxmin(),
        "Model"
    ]


    st.success(
        f"🏆 Best Model based on RMSE: {best_model}"
    )


# =====================================================
# EXPLAINABLE AI
# =====================================================

elif st.session_state.page == "Explainable AI":

    st.header(
        "🧠 Explainable AI"
    )

    st.write(
        "Understand which features influence the XGBoost revenue prediction."
    )


    X = daily_sales.copy()


    X["day"] = X["Date"].dt.day

    X["month"] = X["Date"].dt.month

    X["dayofweek"] = (
        X["Date"].dt.dayofweek
    )

    X["dayofyear"] = (
        X["Date"].dt.dayofyear
    )

    X["lag_1"] = (
        X["Revenue"].shift(1)
    )

    X["lag_7"] = (
        X["Revenue"].shift(7)
    )

    X["lag_14"] = (
        X["Revenue"].shift(14)
    )

    X["lag_30"] = (
        X["Revenue"].shift(30)
    )

    X["rolling_7"] = (
        X["Revenue"]
        .shift(1)
        .rolling(7)
        .mean()
    )

    X["rolling_30"] = (
        X["Revenue"]
        .shift(1)
        .rolling(30)
        .mean()
    )


    X = X.dropna()

    X_features = X[features]


    explainer = shap.TreeExplainer(
        xgb_model
    )

    shap_values = explainer(
        X_features
    )


    st.subheader(
        "Feature Importance"
    )


    importance = pd.DataFrame({
        "Feature": features,
        "Importance": np.abs(
            shap_values.values
        ).mean(axis=0)
    })


    importance = importance.sort_values(
        "Importance",
        ascending=True
    )


    fig = px.bar(
        importance,
        x="Importance",
        y="Feature",
        orientation="h",
        title="SHAP Feature Importance"
    )

    fig.update_layout(
        template="plotly_dark",
        height=500
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


    st.info(
        "SHAP shows how each feature contributes to the model's predictions."
    )


# =====================================================
# PRODUCT INTELLIGENCE
# =====================================================

elif st.session_state.page == "Product Intelligence":

    st.header(
        "🏆 Product Intelligence"
    )


    selected = st.selectbox(
        "Select Product",
        product_sales["Product"]
    )


    product_data = df[
        df["Product"] == selected
    ]


    c1, c2, c3 = st.columns(3)


    c1.metric(
        "Revenue",
        f"₹{product_data['Revenue'].sum():,.0f}"
    )

    c2.metric(
        "Units",
        f"{product_data['Quantity'].sum():,}"
    )

    c3.metric(
        "Average Price",
        f"₹{product_data['Price'].mean():,.0f}"
    )


    trend = (
        product_data.groupby("Date")
        ["Revenue"]
        .sum()
        .reset_index()
    )


    fig = px.line(
        trend,
        x="Date",
        y="Revenue",
        title=f"{selected} Revenue Trend"
    )

    fig.update_layout(
        template="plotly_dark"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


# =====================================================
# REVENUE OPTIMIZER
# =====================================================

elif st.session_state.page == "Revenue Optimizer":

    st.header(
        "💰 Revenue Optimizer"
    )


    product = st.selectbox(
        "Choose Product",
        product_sales["Product"]
    )


    product_data = df[
        df["Product"] == product
    ]


    current_price = float(
        product_data["Price"].mean()
    )


    current_quantity = float(
        product_data["Quantity"].mean()
    )


    price_change = st.slider(
        "Simulated Price Change (%)",
        -30,
        30,
        0
    )


    new_price = (
        current_price
        * (1 + price_change / 100)
    )


    elasticity = -0.8


    quantity_change = (
        elasticity * price_change
    )


    estimated_quantity = (
        current_quantity
        * (1 + quantity_change / 100)
    )


    estimated_revenue = (
        new_price
        * estimated_quantity
    )


    c1, c2, c3 = st.columns(3)


    c1.metric(
        "Current Price",
        f"₹{current_price:,.0f}"
    )

    c2.metric(
        "Simulated Price",
        f"₹{new_price:,.0f}"
    )

    c3.metric(
        "Estimated Revenue",
        f"₹{estimated_revenue:,.0f}"
    )


    st.info(
        "Use the slider to simulate pricing scenarios."
    )


# =====================================================
# INVENTORY
# =====================================================

elif st.session_state.page == "Inventory Advisor":

    st.header(
        "📦 Inventory Advisor"
    )


    product = st.selectbox(
        "Select Product",
        product_sales["Product"]
    )


    data = df[
        df["Product"] == product
    ]


    demand = (
        data.tail(30)["Quantity"]
        .mean()
    )


    safety_stock = demand * 0.20

    recommended = (
        demand + safety_stock
    )


    c1, c2, c3 = st.columns(3)


    c1.metric(
        "Daily Demand",
        f"{demand:.0f}"
    )

    c2.metric(
        "Safety Stock",
        f"{safety_stock:.0f}"
    )

    c3.metric(
        "Recommended",
        f"{recommended:.0f}"
    )


    st.success(
        f"Recommended inventory: {recommended:.0f} units"
    )


# =====================================================
# DATA EXPLORER
# =====================================================

elif st.session_state.page == "Data Explorer":

    st.header(
        "📁 Data Explorer"
    )


    uploaded = st.file_uploader(
        "Upload Sales CSV",
        type=["csv"]
    )


    if uploaded:

        uploaded_data = pd.read_csv(
            uploaded
        )

        st.success(
            "File uploaded successfully!"
        )

        st.dataframe(
            uploaded_data,
            use_container_width=True
        )

    else:

        st.dataframe(
            df,
            use_container_width=True
        )


# =====================================================
# AI FORECAST
# =====================================================

elif st.session_state.page == "AI Forecast":

    st.header(
        "🔮 AI Revenue Forecast"
    )

    forecast_days = st.select_slider(
        "Forecast Period",
        options=[
            7,
            14,
            30,
            60,
            90
        ],
        value=30
    )


    st.info(
        f"Selected forecast horizon: {forecast_days} days"
    )


    st.warning(
        "Forecast generation module is ready. "
        "We can connect the selected best model here next."
    )