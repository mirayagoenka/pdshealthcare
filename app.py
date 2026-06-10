import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn import metrics
from sklearn.preprocessing import LabelEncoder
import pathlib

st.set_page_config(page_title="Healthcare Cost Analysis", layout="centered")

FONT = "Verdana"
COLOR_SEQ = px.colors.qualitative.Pastel

def styled(fig):
    fig.update_layout(
        font_family=FONT,
        plot_bgcolor="white",
        paper_bgcolor="white",
        font_color="#333333",
        margin=dict(t=50, b=40, l=40, r=20),
    )
    fig.update_xaxes(showgrid=True, gridcolor="#eeeeee", linecolor="#cccccc")
    fig.update_yaxes(showgrid=True, gridcolor="#eeeeee", linecolor="#cccccc")
    return fig

st.sidebar.title("Healthcare Insurance Costs")
page = st.sidebar.selectbox("Select Page", ["Introduction", "Visualization", "Prediction"])

local = pathlib.Path(__file__).parent / "insurance.csv"
if local.exists():
    df = pd.read_csv(local)
else:
    df = pd.read_csv("https://raw.githubusercontent.com/stedy/Machine-Learning-with-R-datasets/master/insurance.csv")


if page == "Introduction":

    st.subheader("01 Introduction")

    st.markdown("##### About the Dataset")
    st.write(
        "This dataset contains medical insurance records for 1338 individuals across the United States. "
        "It includes personal attributes such as age, BMI, smoking status, number of dependents, and region, "
        "alongside the annual insurance charges billed to each individual."
    )

    st.markdown("##### The Problem We Are Solving")
    st.write(
        "Insurance companies need accurate ways to price their policies. "
        "By identifying the key drivers of medical costs we can build a transparent "
        "pricing model using linear regression."
    )

    st.markdown("##### Data Preview")
    rows = st.slider("Select number of rows to display", 5, 50, 10)
    st.dataframe(df.head(rows))

    st.markdown("##### Missing Values")
    missing = df.isnull().sum()
    st.write(missing)
    if missing.sum() == 0:
        st.success("No missing values found in the dataset")
    else:
        st.warning("Missing values detected")

    st.markdown("##### Summary Statistics")
    if st.button("Show Statistics Table"):
        st.dataframe(df.describe())


elif page == "Visualization":

    st.subheader("02 Visualization")

    col_x = st.selectbox("Select X axis variable", df.columns, index=0)
    col_y = st.selectbox("Select Y axis variable", df.columns, index=6)

    tab1, tab2, tab3, tab4 = st.tabs(["Distribution", "Scatter Plot", "Correlation Heatmap", "Box Plot"])

    with tab1:
        st.markdown("##### Distribution")
        if df[col_x].dtype == object:
            counts = df[col_x].value_counts().reset_index()
            counts.columns = [col_x, "count"]
            fig = px.bar(counts, x=col_x, y="count", color=col_x, color_discrete_sequence=COLOR_SEQ)
        else:
            fig = px.histogram(df, x=col_x, nbins=35, color_discrete_sequence=["#5b9bd5"])
            mean_val = df[col_x].mean()
            fig.add_vline(x=mean_val, line_dash="dash", line_color="tomato",
                          annotation_text=f"Mean {mean_val:.1f}", annotation_font_color="tomato")
        fig.update_layout(title=f"Distribution of {col_x}", showlegend=False)
        st.plotly_chart(styled(fig), use_container_width=True)

        if df[col_x].dtype != object:
            c1, c2, c3 = st.columns(3)
            c1.metric("Mean", f"{df[col_x].mean():.2f}")
            c2.metric("Median", f"{df[col_x].median():.2f}")
            c3.metric("Std Dev", f"{df[col_x].std():.2f}")

    with tab2:
        st.markdown("##### Scatter Plot")
        if df[col_x].dtype == object or df[col_y].dtype == object:
            st.warning("Please select numeric columns for the scatter plot")
        else:
            color_by = st.selectbox("Color points by", ["smoker", "sex", "region"])
            fig = px.scatter(df, x=col_x, y=col_y, color=color_by,
                             color_discrete_sequence=COLOR_SEQ, opacity=0.6)
            fig.update_layout(title=f"{col_x} vs {col_y}")
            st.plotly_chart(styled(fig), use_container_width=True)

    with tab3:
        st.markdown("##### Correlation Heatmap")
        df_num = df.copy()
        df_num["smoker"] = (df_num["smoker"] == "yes").astype(int)
        df_num["sex"] = (df_num["sex"] == "male").astype(int)
        corr = df_num.select_dtypes(include=np.number).corr().round(2)
        fig = px.imshow(corr, text_auto=True, color_continuous_scale="RdBu_r",
                        zmin=-1, zmax=1)
        fig.update_layout(title="Feature Correlation Matrix")
        st.plotly_chart(styled(fig), use_container_width=True)
        st.write(
            "Smoker has the strongest correlation with charges at 0.79. "
            "Age and BMI also show a positive relationship with cost."
        )

    with tab4:
        st.markdown("##### Box Plot")
        cat_col = st.selectbox("Select category", ["smoker", "region", "sex", "children"])
        num_col = st.selectbox("Select numeric variable", df.select_dtypes(include=np.number).columns)
        fig = px.box(df, x=cat_col, y=num_col, color=cat_col,
                     color_discrete_sequence=COLOR_SEQ)
        fig.update_layout(title=f"{num_col} by {cat_col}", showlegend=False)
        st.plotly_chart(styled(fig), use_container_width=True)


elif page == "Prediction":

    st.subheader("03 Prediction with Linear Regression")

    df2 = df.copy()
    le = LabelEncoder()
    df2["sex"] = le.fit_transform(df2["sex"])
    df2["smoker"] = le.fit_transform(df2["smoker"])
    df2["region"] = le.fit_transform(df2["region"])

    list_var = list(df2.columns)

    features_selection = st.sidebar.multiselect(
        "Select Features (X)", list_var,
        default=["age", "bmi", "children", "smoker"]
    )
    target_selection = st.sidebar.selectbox(
        "Select Target Variable (Y)", list_var,
        index=list_var.index("charges")
    )
    selected_metrics = st.sidebar.multiselect(
        "Metrics to Display",
        ["Mean Squared Error", "Mean Absolute Error", "R2 Score"],
        default=["Mean Absolute Error", "R2 Score"]
    )
    test_size = st.sidebar.slider("Test Set Size", 0.1, 0.4, 0.2, 0.05)

    if len(features_selection) == 0:
        st.warning("Please select at least one feature from the sidebar")
    elif target_selection in features_selection:
        st.warning("Target variable cannot also be a feature")
    else:
        X = df2[features_selection]
        y = df2[target_selection]

        st.markdown("##### Feature Preview")
        st.dataframe(X.head())

        st.markdown("##### Target Preview")
        st.dataframe(y.head())

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)
        model = LinearRegression()
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)

        st.markdown("##### Model Performance")

        if "Mean Squared Error" in selected_metrics:
            mse = metrics.mean_squared_error(y_test, predictions)
            st.write(f"MSE  {mse:,.2f}")
        if "Mean Absolute Error" in selected_metrics:
            mae = metrics.mean_absolute_error(y_test, predictions)
            st.write(f"MAE  {mae:,.2f}")
        if "R2 Score" in selected_metrics:
            r2 = metrics.r2_score(y_test, predictions)
            st.write(f"R2 Score  {r2:.3f}")

        mae = metrics.mean_absolute_error(y_test, predictions)
        st.success(f"On average the model prediction is off by  ${np.round(mae, 2)}")

        st.markdown("##### Actual vs Predicted")
        result_df = pd.DataFrame({"Actual": y_test.values, "Predicted": predictions})
        fig = px.scatter(result_df, x="Actual", y="Predicted",
                         opacity=0.5, color_discrete_sequence=["#5b9bd5"])
        fig.add_shape(type="line",
                      x0=y_test.min(), y0=y_test.min(),
                      x1=y_test.max(), y1=y_test.max(),
                      line=dict(color="tomato", dash="dash", width=2))
        fig.update_layout(title="Actual vs Predicted Charges")
        st.plotly_chart(styled(fig), use_container_width=True)

        st.markdown("##### Feature Coefficients")
        coef_df = pd.DataFrame({
            "Feature": features_selection,
            "Coefficient": model.coef_
        }).sort_values("Coefficient", key=abs, ascending=True)
        colors = ["tomato" if c > 0 else "#5b9bd5" for c in coef_df["Coefficient"]]
        fig2 = go.Figure(go.Bar(
            x=coef_df["Coefficient"], y=coef_df["Feature"],
            orientation="h", marker_color=colors
        ))
        fig2.update_layout(title="Linear Regression Coefficients",
                           xaxis_title="Coefficient Value")
        st.plotly_chart(styled(fig2), use_container_width=True)
