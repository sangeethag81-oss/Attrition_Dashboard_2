import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder

# ==================================================
# PAGE CONFIG
# ==================================================
st.set_page_config(
    page_title="Enterprise HR Analytics",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==================================================
# LOAD DATA
# ==================================================
@st.cache_data
def load_data(file):
    df = pd.read_csv(file)
    for col in ["Hire_Date", "Exit_Date"]:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")
    return df

file = st.sidebar.file_uploader("Upload HR CSV", type="csv")
df = load_data(file) if file else load_data("IT_Employee_Product_Services_Dataset.csv")

# ==================================================
# BASIC CLEANING
# ==================================================
df = df.dropna(subset=["Location", "Division"])
df["Attrition"] = df["Attrition"].fillna("No")
df["Promoted"] = df["Promoted"].fillna("No")

# ==================================================
# GLOBAL FILTERS
# ==================================================
st.sidebar.title("Global Filters")

location = st.sidebar.multiselect(
    "Location", sorted(df.Location.unique()), sorted(df.Location.unique())
)

division = st.sidebar.multiselect(
    "Division", sorted(df.Division.unique()), sorted(df.Division.unique())
)

tenure_range = st.sidebar.slider(
    "Tenure (Years)",
    0.0,
    float(df.Tenure_Years.max()),
    (0.0, float(df.Tenure_Years.max()))
)

filtered = df[
    (df.Location.isin(location)) &
    (df.Division.isin(division)) &
    (df.Tenure_Years.between(tenure_range[0], tenure_range[1]))
].copy()

# ==================================================
# ML ATTRITION MODEL (RUN ONCE – GLOBAL)
# ==================================================
data = filtered.copy()
data["Attrition_Flag"] = data["Attrition"].map({"Yes": 1, "No": 0})

for col in ["Division", "Location", "Performance_Rating", "Promoted"]:
    le = LabelEncoder()
    data[col] = le.fit_transform(data[col])

features = [
    "Tenure_Years",
    "CTC_LPA",
    "Job_Satisfaction_Score",
    "Work_Hours_per_Week",
    "Performance_Rating",
    "Promoted"
]

if len(data) >= 10:
    model = LogisticRegression(max_iter=1000)
    model.fit(data[features], data["Attrition_Flag"])
    filtered["Attrition_Risk"] = model.predict_proba(data[features])[:, 1]
else:
    filtered["Attrition_Risk"] = 0.0

# ==================================================
# NAVIGATION
# ==================================================
page = st.sidebar.radio(
    "Navigate",
    [
        "Workforce Overview",
        "Attrition & Retention",
        "Performance & Potential",
        "Compensation",
        "Trends & Time Series",
        "Employee Explorer"
    ]
)

# ==================================================
# 1️⃣ WORKFORCE OVERVIEW
# ==================================================
if page == "Workforce Overview":
    st.title("Workforce Overview")

    active = filtered[filtered.Employment_Status == "Active"]
    exited = filtered[filtered.Employment_Status == "Exited"]

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Active Headcount", len(active))
    c2.metric("New Hires (<1 yr)", len(filtered[filtered.Tenure_Years < 1]))
    c3.metric("Exits", len(exited))
    c4.metric("Attrition Rate (%)", round(len(exited)/max(len(filtered),1)*100,2))
    c5.metric("Avg Tenure", round(filtered.Tenure_Years.mean(),2))

    hires = filtered.groupby(filtered.Hire_Date.dt.year).size().reset_index(name="Hires")
    fig = px.line(hires, x="Hire_Date", y="Hires", markers=True)
    st.plotly_chart(fig, use_container_width=True)

    if not hires.empty:
        peak = hires.loc[hires.Hires.idxmax(),"Hire_Date"]
        st.info(f"Interpretation: Hiring peaked in **{int(peak)}**.")

# ==================================================
# 2️⃣ ATTRITION & RETENTION
# ==================================================
elif page == "Attrition & Retention":
    st.title("Attrition & Retention")

    attr = (
        filtered.groupby(["Division","Attrition"])
        .size()
        .reset_index(name="Employee_Count")
    )

    fig = px.bar(attr, x="Division", y="Employee_Count",
                 color="Attrition", barmode="group")
    st.plotly_chart(fig, use_container_width=True)

    worst = attr[attr.Attrition=="Yes"]
    if not worst.empty:
        top_div = worst.sort_values("Employee_Count",ascending=False).iloc[0]["Division"]
        st.info(f"Interpretation: **{top_div}** has the highest attrition.")

    st.subheader("Employees Likely to Leave")
    high_risk = filtered[filtered.Attrition_Risk > 0.65]
    st.dataframe(
        high_risk[
            ["Employee_Name","Division","Location",
             "Tenure_Years","Job_Satisfaction_Score","Attrition_Risk"]
        ],
        use_container_width=True
    )

# ==================================================
# 3️⃣ PERFORMANCE & POTENTIAL
# ==================================================
elif page == "Performance & Potential":
    st.title("Performance & Potential")

    perf_dist = (
        filtered["Performance_Rating"]
        .value_counts()
        .reset_index()
        .rename(columns={
            "index":"Performance",
            "Performance_Rating":"Employee_Count"
        })
    )

    fig = px.bar(perf_dist, x="Performance", y="Employee_Count",
                 color="Performance", text="Employee_Count")
    st.plotly_chart(fig, use_container_width=True)

    top = perf_dist.loc[perf_dist.Employee_Count.idxmax(),"Performance"]
    st.info(f"Interpretation: Most employees are rated **{top}**.")

    fig2 = px.scatter(
        filtered,
        x="Tenure_Years",
        y="CTC_LPA",
        color="Performance_Rating",
        size="Job_Satisfaction_Score",
        hover_name="Employee_Name"
    )
    st.plotly_chart(fig2, use_container_width=True)

# ==================================================
# 4️⃣ COMPENSATION
# ==================================================
elif page == "Compensation":
    st.title("Compensation & Promotion")

    fig = px.box(filtered, x="Division", y="CTC_LPA")
    st.plotly_chart(fig, use_container_width=True)

    inc = filtered["Annual_Increment_%"].dropna()
    fig2 = px.histogram(inc, nbins=20)
    st.plotly_chart(fig2, use_container_width=True)

    promo = (
        filtered["Promoted"]
        .value_counts()
        .reset_index()
        .rename(columns={"index":"Promotion_Status","Promoted":"Employee_Count"})
    )

    fig3 = px.pie(promo, names="Promotion_Status", values="Employee_Count")
    st.plotly_chart(fig3, use_container_width=True)

# ==================================================
# 5️⃣ TRENDS & TIME SERIES
# ==================================================
elif page == "Trends & Time Series":
    st.title("Trends & Time Series")

    yearly = (
        filtered[filtered.Attrition=="Yes"]
        .groupby(filtered.Hire_Date.dt.year)
        .size()
        .reset_index(name="Attrition_Count")
    )

    fig = px.line(yearly, x="Hire_Date", y="Attrition_Count", markers=True)
    st.plotly_chart(fig, use_container_width=True)

    if not yearly.empty:
        worst_year = yearly.loc[yearly.Attrition_Count.idxmax(),"Hire_Date"]
        st.info(f"Interpretation: Highest attrition occurred in **{int(worst_year)}**.")

# ==================================================
# 6️⃣ EMPLOYEE EXPLORER
# ==================================================
elif page == "Employee Explorer":
    st.title("Employee 360° Profile")

    emp = st.selectbox("Select Employee", filtered.Employee_Name.unique())
    row = filtered[filtered.Employee_Name==emp].iloc[0]

    st.json({
        "Name": row.Employee_Name,
        "Division": row.Division,
        "Location": row.Location,
        "Tenure": row.Tenure_Years,
        "CTC (LPA)": row.CTC_LPA,
        "Performance": row.Performance_Rating,
        "Promotion": row.Promoted,
        "Job Satisfaction": row.Job_Satisfaction_Score,
        "Attrition Risk": round(row.Attrition_Risk,2)
    })



