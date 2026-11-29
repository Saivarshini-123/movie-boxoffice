
import streamlit as st
import pandas as pd
import plotly.express as px
import os
import joblib
# ---------------- PAGE CONFIGURATION ----------------
st.set_page_config(
    page_title="Data Analysis Dashboard",
    page_icon="📊",
    layout="wide"
)

# ---------------- TITLE ----------------
st.title("📊 Interactive Data Analysis Dashboard")
st.markdown("### Analyze and visualize your datasets using Streamlit")

# ---------------- LOAD DATASETS ----------------
@st.cache_data
def load_dataset(file_path):
    return -(file_path)

dataset_folder = "datasets"

if not os.path.exists(dataset_folder):
    os.makedirs(dataset_folder)

files = [
    f for f in os.listdir(dataset_folder)
    if f.lower().endswith(".csv")
]

if not files:
    st.warning("Please place your CSV datasets inside the datasets folder.")
    st.stop()

# ---------------- SIDEBAR ----------------
st.sidebar.title("Dashboard Menu")

selected_file = st.sidebar.selectbox(
    "Select Dataset",
    files
)

movies = pd.read_csv(
    os.path.join(dataset_folder,"tmdb_5000_movies.csv")
)
credits = pd.read_csv(
    os.path.join(dataset_folder,"tmdb_5000_credits.csv")
)
df=movies.merge(
    credits,left_on ="id",right_on ="movie_id",how="inner"
)
st.sidebar.success("movies and credit merged successfully")
st.write("Missing Values Before Cleaning")
st.write(df.isnull().sum())

# Fill missing values
for col in df.select_dtypes(include="number").columns:
    df[col] = df[col].fillna(df[col].median())

for col in df.select_dtypes(include="object").columns:
    df[col] = df[col].fillna("")

# Check after cleaning
st.write("Missing Values After Cleaning")
st.write(df.isnull().sum())
# Missing Values Before Cleaning
st.subheader("Missing Values Before Cleaning")
st.write(df.isnull().sum())

# Fill missing numerical values with Median
numeric_columns = df.select_dtypes(include="number").columns

for col in numeric_columns:
    df[col] = df[col].fillna(df[col].median())

# Missing Values After Cleaning
st.subheader("Missing Values After Cleaning")
st.write(df.isnull().sum())

st.success("Missing numerical values filled using Median!")
st.sidebar.success(f"Loaded: {selected_file}")

# ---------------- OVERVIEW ----------------
st.header("Dataset Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Rows", df.shape[0])
col2.metric("Total Columns", df.shape[1])
col3.metric("Missing Values", int(df.isnull().sum().sum()))
col4.metric("Duplicate Rows", int(df.duplicated().sum()))

# ---------------- DATA PREVIEW ----------------
st.divider()
st.subheader("📋 Dataset Preview")

st.dataframe(df, use_container_width=True)

# ---------------- DATA INFORMATION ----------------
st.divider()
st.subheader("📌 Dataset Information")

tab1, tab2, tab3 = st.tabs([
    "Column Information",
    "Statistical Summary",
    "Missing Values"
])

with tab1:
    info_df = pd.DataFrame({
        "Column": df.columns,
        "Data Type": df.dtypes.astype(str).values,
        "Non-Null Count": df.notnull().sum().values,
        "Unique Values": df.nunique().values
    })
    st.dataframe(info_df, use_container_width=True)

with tab2:
    st.dataframe(df.describe(include="all").T, use_container_width=True)

with tab3:
    missing_df = pd.DataFrame({
        "Column": df.columns,
        "Missing Values": df.isnull().sum().values,
        "Missing Percentage": (
            df.isnull().mean().values * 100
        ).round(2)
    })

    st.dataframe(missing_df, use_container_width=True)

    fig = px.bar(
        missing_df,
        x="Column",
        y="Missing Values",
        title="Missing Values by Column"
    )
    st.plotly_chart(fig, use_container_width=True)

# ---------------- DATA VISUALIZATION ----------------
st.divider()
st.header("📈 Data Visualization")

numeric_columns = df.select_dtypes(include="number").columns.tolist()
categorical_columns = df.select_dtypes(
    include=["object", "category", "bool"]
).columns.tolist()

if numeric_columns:
    st.subheader("Numerical Analysis")

    selected_num = st.selectbox(
        "Select Numerical Column",
        numeric_columns
    )

    fig = px.histogram(
        df,
        x=selected_num,
        title=f"Distribution of {selected_num}",
        marginal="box"
    )

    st.plotly_chart(fig, use_container_width=True)

    fig2 = px.box(
        df,
        y=selected_num,
        title=f"Box Plot of {selected_num}"
    )

    st.plotly_chart(fig2, use_container_width=True)

if categorical_columns:
    st.subheader("Categorical Analysis")

    selected_cat = st.selectbox(
        "Select Categorical Column",
        categorical_columns
    )

    category_counts = (
        df[selected_cat]
        .fillna("Missing")
        .astype(str)
        .value_counts()
        .head(20)
        .reset_index()
    )

    category_counts.columns = [selected_cat, "Count"]

    fig3 = px.bar(
        category_counts,
        x=selected_cat,
        y="Count",
        title=f"Count of {selected_cat}"
    )

    st.plotly_chart(fig3, use_container_width=True)

# ---------------- CORRELATION ----------------
st.divider()
st.header("🔗 Correlation Analysis")

if len(numeric_columns) >= 2:
    correlation = df[numeric_columns].corr()

    fig4 = px.imshow(
        correlation,
        text_auto=True,
        color_continuous_scale="RdBu_r",
        title="Correlation Heatmap"
    )

    st.plotly_chart(fig4, use_container_width=True)
else:
    st.info("At least two numerical columns are required for correlation analysis.")

# ---------------- DATASET DOWNLOAD ----------------
st.divider()
st.header("⬇️ Download Dataset")

csv = df.to_csv(index=False).encode("utf-8")

st.download_button(
    label="Download Dataset as CSV",
    data=csv,
    file_name="analyzed_dataset.csv",
    mime="text/csv"
)

# ---------------- FOOTER ----------------
st.divider()
st.markdown(
    "Developed using Python, Pandas, Plotly and Streamlit"
)
# MOVIE BOX OFFICE PREDICTION

st.divider()
st.header("🎬 Movie Box Office Prediction")

model = joblib.load("movie_revenue_model.pkl")
features = joblib.load("movie_features.pkl")

st.subheader("Enter Movie Details")

budget = st.number_input(
    "Movie Budget (USD)", min_value=0.0, value=100000000.0
)

popularity = st.number_input(
    "Popularity", min_value=0.0, value=50.0
)

runtime = st.number_input(
    "Runtime (Minutes)", min_value=0.0, value=120.0
)

vote_average = st.number_input(
    "Vote Average", min_value=0.0,
    max_value=10.0, value=7.0
)

vote_count = st.number_input(
    "Vote Count", min_value=0.0, value=1000.0
)

if st.button("Predict Box Office Collection"):

    input_data = pd.DataFrame([{
        "budget": budget,
        "popularity": popularity,
        "runtime": runtime,
        "vote_average": vote_average,
        "vote_count": vote_count
    }])

    input_data = input_data[features]

    prediction = model.predict(input_data)[0]

    prediction = max(0, prediction)

    st.success(
        f"Estimated Box Office Revenue: ${prediction:,.2f}"
    )