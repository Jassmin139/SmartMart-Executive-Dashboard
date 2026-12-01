from pathlib import Path
from datetime import timedelta
from html import escape

import streamlit as st
import pandas as pd
import plotly.express as px


# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="SmartMart Executive Dashboard",
    page_icon="📊",
    layout="wide"
)


# =========================================================
# 2. CUSTOM CSS
# =========================================================

st.markdown("""
<style>

.stApp {
    background-color: #0B1120;
}

.main .block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 100%;
}

[data-testid="stMetric"] {
    background: linear-gradient(135deg, #17243A, #111827);
    border: 1px solid #263750;
    padding: 20px;
    border-radius: 15px;
}

[data-testid="stMetricLabel"] {
    color: #D1DCEB !important;
}

[data-testid="stMetricValue"] {
    color: #00C9A7 !important;
}

[data-testid="stMetricDelta"] {
    font-size: 14px;
}

h1, h2, h3, h4 {
    color: #F8FAFC !important;
}

p, label {
    color: #E2E8F0;
}

div[data-testid="stSidebar"] {
    background-color: #111827;
}

div[data-testid="stSidebar"] label,
div[data-testid="stSidebar"] p,
div[data-testid="stSidebar"] h1,
div[data-testid="stSidebar"] h2,
div[data-testid="stSidebar"] h3 {
    color: #E2E8F0 !important;
}

.stButton button,
.stDownloadButton button {
    background-color: #00C9A7;
    color: #07111F;
    border-radius: 10px;
    border: none;
    font-weight: bold;
}

.stButton button:hover,
.stDownloadButton button:hover {
    background-color: #00A98C;
    color: white;
}

hr {
    border-color: #263750;
}

[data-testid="stPlotlyChart"] {
    background-color: #111827;
    border-radius: 12px;
    padding: 8px;
}

.insight-card {
    background: linear-gradient(135deg, #E8FFF8, #F0FDF4);
    color: #064E3B;
    padding: 22px;
    border-radius: 14px;
    line-height: 2;
    border-left: 5px solid #00C9A7;
    margin-top: 10px;
}

.insight-card p {
    color: #065F46 !important;
    font-size: 16px;
    margin-bottom: 10px;
}

.recommendation-card {
    background-color: #17243A;
    border: 1px solid #263750;
    border-left: 4px solid #00C9A7;
    padding: 12px 18px;
    border-radius: 10px;
    margin-bottom: 12px;
}

.recommendation-card p {
    color: #E2E8F0 !important;
    margin: 0;
    line-height: 1.7;
}

.dashboard-footer {
    text-align: center;
    padding: 25px 10px;
    background-color: #111827;
    border: 1px solid #263750;
    border-radius: 12px;
    margin-top: 20px;
}

.dashboard-footer h3 {
    color: #00C9A7 !important;
}

.dashboard-footer p {
    color: #CBD5E1 !important;
}

[data-testid="stExpander"] {
    border: 1px solid #263750;
    border-radius: 10px;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# 3. LOAD AND CLEAN DATA
# =========================================================

@st.cache_data
def load_data():

    file_path = Path(__file__).parent / "data" / "train.csv"

    if not file_path.exists():
        raise FileNotFoundError(
            "Please place train.csv inside the data folder."
        )

    data = pd.read_csv(file_path)

    data.columns = data.columns.str.strip()

    data = data.drop_duplicates().copy()

    # Convert date columns
    for col in ["Order Date", "Ship Date"]:

        if col in data.columns:

            data[col] = pd.to_datetime(
                data[col],
                dayfirst=True,
                errors="coerce"
            )

    # Convert numeric columns
    numeric_columns = [
        "Sales",
        "Profit",
        "Quantity",
        "Discount",
        "Shipping Duration"
    ]

    for col in numeric_columns:

        if col in data.columns:

            data[col] = pd.to_numeric(
                data[col],
                errors="coerce"
            )

    # =====================================================
    # FIX SHIPPING DURATION
    # =====================================================

    # Always calculate shipping duration from the actual
    # Order Date and Ship Date columns when available.
    # Do not trust an existing Shipping Duration column.

    if (
        "Order Date" in data.columns
        and "Ship Date" in data.columns
    ):

        data["Shipping Duration"] = (
            data["Ship Date"] - data["Order Date"]
        ).dt.days

        # Remove invalid negative shipping durations
        data.loc[
            data["Shipping Duration"] < 0,
            "Shipping Duration"
        ] = pd.NA

    elif "Shipping Duration" in data.columns:

        # Use the existing column only when actual dates
        # are not available.

        data["Shipping Duration"] = pd.to_numeric(
            data["Shipping Duration"],
            errors="coerce"
        )

        data.loc[
            data["Shipping Duration"] < 0,
            "Shipping Duration"
        ] = pd.NA

    # Remove records without sales
    data = data.dropna(
        subset=["Sales"]
    )

    return data


try:

    df = load_data()

except FileNotFoundError as e:

    st.error(f"Dataset Error: {e}")
    st.stop()

except Exception as e:

    st.error(f"Error loading dataset: {e}")
    st.stop()


# =========================================================
# 4. CHECK REQUIRED COLUMNS
# =========================================================

required_columns = [
    "Sales",
    "Region",
    "Category",
    "Segment",
    "Order ID",
    "Customer ID"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:

    st.error(
        f"Missing required columns: {missing_columns}"
    )

    st.stop()


# =========================================================
# 5. SHIPPING DATA HELPER
# =========================================================

def prepare_shipping_data(data):

    """
    Prepare one record per order to avoid counting
    the same order multiple times when calculating
    average shipping duration.
    """

    if "Shipping Duration" not in data.columns:
        return pd.DataFrame()

    shipping_columns = [
        "Shipping Duration"
    ]

    if "Order ID" in data.columns:
        shipping_columns.append("Order ID")

    if "Sales" in data.columns:
        shipping_columns.append("Sales")

    if "Segment" in data.columns:
        shipping_columns.append("Segment")

    shipping_data = data[
        shipping_columns
    ].copy()

    shipping_data["Shipping Duration"] = pd.to_numeric(
        shipping_data["Shipping Duration"],
        errors="coerce"
    )

    shipping_data = shipping_data.dropna(
        subset=["Shipping Duration"]
    )

    shipping_data = shipping_data[
        shipping_data["Shipping Duration"] >= 0
    ]

    if "Order ID" in shipping_data.columns:

        aggregation = {
            "Shipping Duration": "first"
        }

        if "Sales" in shipping_data.columns:
            aggregation["Sales"] = "sum"

        if "Segment" in shipping_data.columns:
            aggregation["Segment"] = "first"

        shipping_data = (
            shipping_data.groupby(
                "Order ID",
                as_index=False
            )
            .agg(aggregation)
        )

    return shipping_data


# =========================================================
# 6. COMMON CHART STYLE
# =========================================================

def style_chart(fig, height=450):

    fig.update_layout(
        template="plotly_dark",
        height=height,
        paper_bgcolor="#111827",
        plot_bgcolor="#111827",
        font=dict(
            color="#E2E8F0",
            size=12
        ),
        title_font=dict(
            color="#FFFFFF",
            size=19
        ),
        margin=dict(
            l=40,
            r=30,
            t=70,
            b=40
        ),
        legend=dict(
            font=dict(color="#E2E8F0")
        )
    )

    return fig


# =========================================================
# 7. HEADER
# =========================================================

header_html = """
<div style="
    text-align:center;
    padding:20px 10px;
">

    <h1 style="
        color:#00C9A7;
        font-size:38px;
        margin-bottom:10px;
    ">
        📊 SmartMart Executive Dashboard
    </h1>

    <h3 style="
        color:#D1DCEB;
        font-size:21px;
    ">
        Business Intelligence &amp; Sales Analytics
    </h3>

    <p style="
        color:#94A3B8;
        font-size:15px;
    ">
        Turning Data Into Business Decisions
    </p>

</div>
"""

st.html(header_html)

st.markdown("---")


# =========================================================
# 8. SIDEBAR FILTERS
# =========================================================

st.sidebar.title("🎯 Dashboard Filters")

region_options = sorted(
    df["Region"].dropna().unique().tolist()
)

category_options = sorted(
    df["Category"].dropna().unique().tolist()
)

segment_options = sorted(
    df["Segment"].dropna().unique().tolist()
)

region = st.sidebar.multiselect(
    "🌍 Region",
    region_options,
    default=region_options
)

category = st.sidebar.multiselect(
    "🛍 Category",
    category_options,
    default=category_options
)

segment = st.sidebar.multiselect(
    "👥 Segment",
    segment_options,
    default=segment_options
)


# Date Filter

date_available = (
    "Order Date" in df.columns
    and df["Order Date"].notna().any()
)

date_range = None

if date_available:

    min_date = df["Order Date"].min().date()
    max_date = df["Order Date"].max().date()

    date_range = st.sidebar.date_input(
        "📅 Select Date Range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date
    )


st.sidebar.markdown("---")

st.sidebar.caption(
    "SmartMart | Analytics Platform"
)


# =========================================================
# 9. FILTER DATA
# =========================================================

base_df = df[
    df["Region"].isin(region)
    & df["Category"].isin(category)
    & df["Segment"].isin(segment)
].copy()


if (
    date_available
    and isinstance(date_range, (tuple, list))
    and len(date_range) == 2
):

    start_date, end_date = date_range

    if start_date > end_date:

        st.error(
            "Start date must be before end date."
        )

        st.stop()

    filtered_df = base_df[
        (
            base_df["Order Date"].dt.date >= start_date
        )
        &
        (
            base_df["Order Date"].dt.date <= end_date
        )
    ].copy()

else:

    filtered_df = base_df.copy()


# =========================================================
# 10. KPI CALCULATIONS
# =========================================================

def calculate_kpis(data):

    total_sales = data["Sales"].sum()

    total_orders = data["Order ID"].nunique()

    total_customers = data["Customer ID"].nunique()

    avg_order_value = (
        total_sales / total_orders
        if total_orders > 0
        else 0
    )

    return {
        "sales": total_sales,
        "orders": total_orders,
        "customers": total_customers,
        "average": avg_order_value
    }


def calculate_delta(current, previous):

    if previous == 0:
        return None

    return (
        (current - previous)
        / abs(previous)
        * 100
    )


current_kpis = calculate_kpis(filtered_df)


# =========================================================
# 11. PREVIOUS PERIOD COMPARISON
# =========================================================

previous_kpis = None

if (
    date_available
    and isinstance(date_range, (tuple, list))
    and len(date_range) == 2
):

    start_date, end_date = date_range

    period_days = (
        end_date - start_date
    ).days + 1

    previous_start = (
        start_date - timedelta(days=period_days)
    )

    previous_end = (
        start_date - timedelta(days=1)
    )

    previous_df = base_df[
        (
            base_df["Order Date"].dt.date >= previous_start
        )
        &
        (
            base_df["Order Date"].dt.date <= previous_end
        )
    ].copy()

    previous_kpis = calculate_kpis(previous_df)


# =========================================================
# 12. KPI DASHBOARD
# =========================================================

st.subheader("📈 Key Performance Indicators")

col1, col2, col3, col4 = st.columns(4)

kpi_items = [
    ("💰 Total Sales", "sales", "${:,.0f}"),
    ("📦 Total Orders", "orders", "{:,.0f}"),
    ("👥 Total Customers", "customers", "{:,.0f}"),
    ("📊 Avg Order Value", "average", "${:,.2f}")
]

columns = [col1, col2, col3, col4]

for col, (label, key, fmt) in zip(columns, kpi_items):

    value = current_kpis[key]

    delta = None

    if previous_kpis is not None:

        delta = calculate_delta(
            value,
            previous_kpis[key]
        )

    with col:

        st.metric(
            label,
            fmt.format(value),
            delta=(
                f"{delta:+.1f}%"
                if delta is not None
                else None
            )
        )


if previous_kpis is not None:

    st.caption(
        "KPI percentage changes compare the selected period "
        "with the immediately preceding period of equal duration."
    )


st.markdown("---")


# =========================================================
# 13. CHECK FILTERED DATA
# =========================================================

if filtered_df.empty:

    st.warning(
        "No data available for the selected filters. "
        "Please select different filters."
    )

else:

    # =====================================================
    # 14. SALES BY REGION
    # =====================================================

    sales_region = (
        filtered_df.groupby(
            "Region",
            dropna=False
        )["Sales"]
        .sum()
        .reset_index()
        .sort_values(
            "Sales",
            ascending=False
        )
    )


    # =====================================================
    # 15. SALES BY CATEGORY
    # =====================================================

    sales_category = (
        filtered_df.groupby(
            "Category",
            dropna=False
        )["Sales"]
        .sum()
        .reset_index()
        .sort_values(
            "Sales",
            ascending=False
        )
    )


    # =====================================================
    # 16. SALES BY SEGMENT
    # =====================================================

    sales_segment = (
        filtered_df.groupby(
            "Segment",
            dropna=False
        )["Sales"]
        .sum()
        .reset_index()
        .sort_values(
            "Sales",
            ascending=False
        )
    )


    # =====================================================
    # 17. SALES COMPARISON CHARTS
    # =====================================================

    left_col, right_col = st.columns(2)

    with left_col:

        fig1 = px.bar(
            sales_region,
            x="Region",
            y="Sales",
            color="Region",
            title="📍 Sales by Region",
            text_auto=".2s",
            color_discrete_sequence=px.colors.qualitative.Set2
        )

        fig1 = style_chart(fig1)

        st.plotly_chart(
            fig1,
            use_container_width=True
        )


    with right_col:

        fig2 = px.pie(
            sales_category,
            names="Category",
            values="Sales",
            hole=0.55,
            title="🛍 Sales by Category",
            color_discrete_sequence=px.colors.qualitative.Pastel
        )

        fig2 = style_chart(fig2)

        st.plotly_chart(
            fig2,
            use_container_width=True
        )


    # =====================================================
    # 18. SALES BY SEGMENT
    # =====================================================

    fig3 = px.bar(
        sales_segment,
        x="Segment",
        y="Sales",
        color="Segment",
        title="👥 Sales by Segment",
        text_auto=".2s",
        color_discrete_sequence=px.colors.qualitative.Set2
    )

    fig3 = style_chart(fig3)

    st.plotly_chart(
        fig3,
        use_container_width=True
    )


    # =====================================================
    # 19. MONTHLY SALES TREND
    # =====================================================

    st.markdown("---")

    st.subheader("📅 Sales Trend Analysis")

    if date_available:

        trend_data = filtered_df.dropna(
            subset=["Order Date"]
        ).copy()

        if not trend_data.empty:

            trend_data["Month"] = (
                trend_data["Order Date"]
                .dt.to_period("M")
                .astype(str)
            )

            monthly_sales = (
                trend_data.groupby("Month")["Sales"]
                .sum()
                .reset_index()
                .sort_values("Month")
            )

            fig4 = px.line(
                monthly_sales,
                x="Month",
                y="Sales",
                markers=True,
                title="Monthly Sales Trend"
            )

            fig4.update_traces(
                line=dict(
                    color="#00C9A7",
                    width=3
                ),
                marker=dict(size=9),
                hovertemplate=(
                    "Month: %{x}<br>"
                    "Sales: $%{y:,.2f}"
                    "<extra></extra>"
                )
            )

            fig4.update_xaxes(
                title="Month"
            )

            fig4.update_yaxes(
                title="Sales ($)"
            )

            fig4 = style_chart(fig4, 420)

            st.plotly_chart(
                fig4,
                use_container_width=True
            )

        else:

            st.info(
                "No valid dates available for trend analysis."
            )

    else:

        st.warning(
            "Order Date column is required for Monthly Sales Trend."
        )


    # =====================================================
    # 20. RELATIONSHIP ANALYSIS
    # =====================================================

    st.markdown("---")

    st.subheader("🔍 Relationship Analysis")

    fig_relation = None

    # Use corrected order-level shipping data

    shipping_data = prepare_shipping_data(filtered_df)

    # Option 1: Shipping Duration vs Order Sales

    if (
        not shipping_data.empty
        and "Sales" in shipping_data.columns
        and shipping_data["Sales"].notna().any()
    ):

        shipping_plot_data = shipping_data.dropna(
            subset=["Shipping Duration", "Sales"]
        ).copy()

        if not shipping_plot_data.empty:

            fig_relation = px.scatter(
                shipping_plot_data,
                x="Shipping Duration",
                y="Sales",
                color=(
                    "Segment"
                    if "Segment" in shipping_plot_data.columns
                    else None
                ),
                title="Order Sales vs Shipping Duration",
                opacity=0.7
            )

            fig_relation.update_xaxes(
                title="Shipping Duration (Days)"
            )

            fig_relation.update_yaxes(
                title="Order Sales ($)"
            )


    # Option 2: Sales vs Profit

    if (
        fig_relation is None
        and "Profit" in filtered_df.columns
    ):

        relation_df = filtered_df.dropna(
            subset=["Sales", "Profit"]
        ).copy()

        if not relation_df.empty:

            fig_relation = px.scatter(
                relation_df,
                x="Sales",
                y="Profit",
                color="Category",
                title="Sales vs Profit Relationship",
                opacity=0.7
            )

            fig_relation.add_hline(
                y=0,
                line_dash="dash",
                line_color="#F87171"
            )


    # Option 3: Discount vs Sales

    if (
        fig_relation is None
        and "Discount" in filtered_df.columns
    ):

        relation_df = filtered_df.dropna(
            subset=["Discount", "Sales"]
        ).copy()

        if not relation_df.empty:

            fig_relation = px.scatter(
                relation_df,
                x="Discount",
                y="Sales",
                color="Category",
                title="Discount vs Sales Relationship",
                opacity=0.7
            )


    if fig_relation is not None:

        fig_relation = style_chart(
            fig_relation,
            450
        )

        st.plotly_chart(
            fig_relation,
            use_container_width=True
        )

        st.caption(
            "Each point represents an order or sales record. "
            "Shipping analysis uses one record per order."
        )

    else:

        st.warning(
            "The dataset needs valid Shipping Duration, "
            "Profit, or Discount data for relationship analysis."
        )


    # =====================================================
    # 21. EXECUTIVE INSIGHTS
    # =====================================================

    st.markdown("---")

    st.subheader("📌 Executive Insights")

    top_region = escape(str(sales_region.iloc[0]["Region"]))

    top_category = escape(str(sales_category.iloc[0]["Category"]))

    top_segment = escape(str(sales_segment.iloc[0]["Segment"]))

    profit_html = ""

    if "Profit" in filtered_df.columns:

        total_profit = filtered_df["Profit"].sum()

        profit_html = f"""
        <p>
            💵 <b>Total Profit:</b>
            ${total_profit:,.2f}
        </p>
        """

    shipping_insight_html = ""

    if not shipping_data.empty:

        avg_shipping = shipping_data[
            "Shipping Duration"
        ].mean()

        shipping_insight_html = f"""
        <p>
            📦 <b>Average Shipping Duration:</b>
            {avg_shipping:.1f} days
        </p>
        """

    insight_html = f"""
    <div class="insight-card">

        <p>
            🏆 <b>Highest Revenue Region:</b>
            {top_region}
        </p>

        <p>
            🛍 <b>Best Performing Category:</b>
            {top_category}
        </p>

        <p>
            👥 <b>Best Performing Segment:</b>
            {top_segment}
        </p>

        <p>
            💰 <b>Total Sales Generated:</b>
            ${current_kpis["sales"]:,.2f}
        </p>

        <p>
            👥 <b>Total Customers:</b>
            {current_kpis["customers"]:,}
        </p>

        <p>
            📦 <b>Total Orders:</b>
            {current_kpis["orders"]:,}
        </p>

        <p>
            📊 <b>Average Order Value:</b>
            ${current_kpis["average"]:,.2f}
        </p>

        {profit_html}

        {shipping_insight_html}

    </div>
    """

    st.html(insight_html)


    # =====================================================
    # 22. ACTIONABLE BUSINESS RECOMMENDATIONS
    # =====================================================

    st.markdown("---")

    st.subheader("💡 Actionable Business Recommendations")

    recommendations = [

        (
            f"🌍 Focus marketing campaigns on {top_region}, "
            "the highest-revenue region. Investigate growth "
            "opportunities in other regions."
        ),

        (
            f"🛍 Prioritize inventory availability and targeted "
            f"promotions for {top_category}, "
            "the best-performing category."
        ),

        (
            f"👥 Develop retention and loyalty campaigns for the "
            f"{top_segment} segment to maintain strong sales performance."
        )

    ]


    # Profit recommendation

    if "Profit" in filtered_df.columns:

        category_profit = (
            filtered_df.groupby("Category")["Profit"]
            .sum()
            .sort_values(ascending=False)
        )

        if not category_profit.empty:

            best_profit_category = escape(
                str(category_profit.index[0])
            )

            recommendations.append(
                f"💵 Review costs and profit margins in "
                f"{best_profit_category}, the highest-profit category."
            )


    # =====================================================
    # CORRECTED SHIPPING RECOMMENDATION
    # =====================================================

    if not shipping_data.empty:

        avg_shipping = shipping_data[
            "Shipping Duration"
        ].mean()

        median_shipping = shipping_data[
            "Shipping Duration"
        ].median()

        recommendations.append(
            f"📦 Average shipping duration is "
            f"{avg_shipping:.1f} days, with a median of "
            f"{median_shipping:.1f} days. "
            "Monitor delivery performance and investigate "
            "orders with unusually long shipping durations."
        )

    else:

        recommendations.append(
            "📦 Shipping duration analysis is unavailable "
            "because valid shipping dates are missing."
        )


    # Display recommendations

    for recommendation in recommendations:

        recommendation_html = f"""
        <div class="recommendation-card">
            <p>{recommendation}</p>
        </div>
        """

        st.html(recommendation_html)


# =========================================================
# 23. EXPORT FILTERED DATA
# =========================================================

st.markdown("---")

st.subheader("📥 Export Data")

csv_data = filtered_df.to_csv(
    index=False
).encode("utf-8-sig")

st.download_button(
    label="⬇ Download Filtered Data",
    data=csv_data,
    file_name="SmartMart_filtered_data.csv",
    mime="text/csv",
    disabled=filtered_df.empty
)


# =========================================================
# 24. DATASET DETAILS
# =========================================================

st.markdown("---")

with st.expander("📄 View Dataset Details"):

    st.write(
        f"**Total Records:** {len(filtered_df):,}"
    )

    st.write(
        f"**Total Columns:** {len(filtered_df.columns):,}"
    )

    st.write(
        f"**Missing Values:** {filtered_df.isna().sum().sum():,}"
    )

    st.dataframe(
        filtered_df,
        use_container_width=True
    )


# =========================================================
# 25. FOOTER
# =========================================================

st.markdown("---")

footer_html = """
<div class="dashboard-footer">

    <h3>
        SmartMart Executive Dashboard
    </h3>

    <p>
        Developed using Python, Streamlit, Pandas &amp; Plotly
    </p>

    <p style="
        color:#94A3B8;
        font-size:12px;
    ">
        Turning Data Into Business Decisions | 2026
    </p>

</div>
"""

st.html(footer_html)



