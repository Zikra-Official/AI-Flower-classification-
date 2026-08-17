import streamlit as st
import pandas as pd
import numpy as np

from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

import plotly.express as px

# ==========================================
# 1. Page Configuration
# ==========================================
st.set_page_config(
    page_title="AI Flower Classifier",
    page_icon="🌸",
    layout="wide"
)

# ==========================================
# 2. Elegant Purple & Pink Theme Styling
# ==========================================
st.markdown("""
<style>
/* App Background - Soft Blush Pink */
.stApp {
    background-color: #fdf5f7;
    color: #4a148c;
}

/* Sidebar - Lavender Purple */
[data-testid="stSidebar"] {
    background-color: #f3e5f5;
}

/* Headers - Deep Purple */
h1, h2, h3 {
    color: #880e4f;
}

/* Sidebar Text */
[data-testid="stSidebar"] * {
    color: #4a148c !important;
}

/* Buttons - Pink */
div.stButton > button {
    background-color: #ec407a !important;
    color: white !important;
    border: none;
    border-radius: 8px;
    font-weight: bold;
}

/* Sidebar Internship Button (High Visibility) */
.sidebar-btn {
    background-color: #e1bee7;
    color: #4a148c !important;
    padding: 12px;
    border-radius: 8px;
    text-align: center;
    font-weight: bold;
    font-size: 16px;
    border: 2px solid #ab47bc;
    margin-top: 25px;
    margin-bottom: 15px;
    box-shadow: 0px 2px 5px rgba(0,0,0,0.1);
}

/* Cards/Containers */
.stMetric {
    background-color: #ffffff;
    border: 1px solid #e1bee7;
    padding: 15px;
    border-radius: 12px;
    box-shadow: 2px 2px 10px rgba(0,0,0,0.05);
}

/* Footer Box */
.footer-box {
    background-color: #f3e5f5;
    padding: 22px;
    border-radius: 12px;
    border: 1px solid #e1bee7;
    text-align: center;
    margin-top: 40px;
}
.footer-line-1 { font-size: 19px; font-weight: bold; color: #880e4f; margin-bottom: 6px; }
.footer-line-2 { font-size: 16px; color: #4a148c; margin-bottom: 6px; }
</style>
""", unsafe_allow_html=True)

# ==========================================
# 3. Load Dataset & Train Model
# ==========================================
@st.cache_data
def load_data():
    iris = load_iris()
    df = pd.DataFrame(iris.data, columns=iris.feature_names)
    df["species"] = [iris.target_names[i] for i in iris.target]
    return iris, df

iris, df = load_data()
X = iris.data
y = iris.target
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)

# ==========================================
# 4. Sidebar Navigation
# ==========================================
st.sidebar.markdown("## 🌸 AI Flower Classifier")
navigation = st.sidebar.radio("Navigation", ["Home", "Dataset", "Visualization", "Train Model", "Prediction", "About"])

# Sidebar Internship Button
st.sidebar.markdown("<div class='sidebar-btn'>DecodeLabs Internship</div>", unsafe_allow_html=True)

# ==========================================
# 5. Page Contents
# ==========================================

# --- HOME PAGE ---
if navigation == "Home":
    st.title("🌸 AI Flower Classification System")
    st.write("Welcome to the **Iris Flower Classification project**. This app predicts flower species using Machine Learning.")
    
    st.markdown("### Features:")
    st.info("✅ Dataset Analysis • ✅ Interactive Data Viz • ✅ Decision Tree Training • ✅ Real-Time Live Prediction")
    
    col_f, col_c = st.columns(2)
    with col_f:
        st.subheader("Dataset Features")
        st.table(pd.DataFrame({"Feature Name": iris.feature_names}))
    with col_c:
        st.subheader("Flower Classes")
        st.table(pd.DataFrame({"Species": iris.target_names}))
        
    st.markdown("""
    <div class='footer-box'>
        <div class='footer-line-1'>Developed by Zikra</div>
        <div class='footer-line-2'>Decode Labs Artificial Intelligence Internship</div>
    </div>
    """, unsafe_allow_html=True)

# --- DATASET PAGE ---
elif navigation == "Dataset":
    st.title("📊 Iris Dataset")
    st.dataframe(df, use_container_width=True)
    st.subheader("Summary Statistics")
    st.dataframe(df.describe(), use_container_width=True)

# --- VISUALIZATION PAGE ---
elif navigation == "Visualization":
    st.title("📈 Data Visualization")
    viz_type = st.selectbox("Choose Visualization", ["Histogram", "Scatter Plot"])
    feature = st.selectbox("Select Feature", iris.feature_names)
    
    if viz_type == "Histogram":
        fig = px.histogram(df, x=feature, color="species", color_discrete_sequence=px.colors.qualitative.Pastel)
        st.plotly_chart(fig, use_container_width=True)
    else:
        feature_y = st.selectbox("Select Y-Axis Feature", iris.feature_names, index=1)
        fig = px.scatter(df, x=feature, y=feature_y, color="species", color_discrete_sequence=px.colors.qualitative.Pastel)
        st.plotly_chart(fig, use_container_width=True)

# --- TRAIN MODEL PAGE (NOW DETAILED & COMPLETE) ---
elif navigation == "Train Model":
    st.title("🤖 Train Decision Tree Model")
    st.write("Train a Decision Tree Classifier on the Iris dataset and analyze its performance metrics.")
    
    if st.button("🚀 Train Model", use_container_width=True):
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        
        st.success("✅ Decision Tree Model Trained Successfully!")
        
        # AI Metrics Dashboard
        st.write("---")
        st.subheader("📊 AI Dashboard Metrics")
        m1, m2, m3 = st.columns(3)
        with m1:
            st.metric("🎯 Model Accuracy", f"{acc * 100:.1f}%")
        with m2:
            st.metric("🌸 Target Classes", f"{len(iris.target_names)}")
        with m3:
            st.metric("📋 Total Samples Tested", f"{len(y_test)}")
            
        st.write("---")
        
        # Classification Report Table
        st.subheader("📋 Classification Report")
        report = classification_report(y_test, y_pred, target_names=iris.target_names, output_dict=True)
        st.dataframe(pd.DataFrame(report).transpose(), use_container_width=True)
        
        # Confusion Matrix Heatmap
        st.subheader("🔳 Confusion Matrix Heatmap")
        cm = confusion_matrix(y_test, y_pred)
        fig_cm = px.imshow(
            cm, 
            x=iris.target_names, 
            y=iris.target_names, 
            text_auto=True, 
            color_continuous_scale="RdPu",
            labels=dict(x="Predicted Class", y="Actual Class")
        )
        st.plotly_chart(fig_cm, use_container_width=True)
        
        # Download Prediction CSV Button
        st.subheader("📥 Download Results")
        predictions_df = pd.DataFrame({"Actual Class": y_test, "Predicted Class": y_pred})
        st.download_button(
            label="📥 Download Prediction CSV",
            data=predictions_df.to_csv(index=False),
            file_name="iris_model_predictions.csv",
            mime="text/csv"
        )

# --- PREDICTION PAGE ---
elif navigation == "Prediction":
    st.title("🌸 Iris Flower Prediction")
    st.subheader("Enter Flower Measurements")
    
    col_a, col_b = st.columns(2)
    with col_a:
        sl = st.slider("Sepal Length (cm)", 4.0, 8.0, 5.1)
        sw = st.slider("Sepal Width (cm)", 2.0, 5.0, 3.5)
    with col_b:
        pl = st.slider("Petal Length (cm)", 1.0, 7.0, 1.4)
        pw = st.slider("Petal Width (cm)", 0.1, 3.0, 0.2)
        
    if st.button("🌸 Predict Flower", use_container_width=True):
        pred = model.predict([[sl, sw, pl, pw]])
        species_name = iris.target_names[pred[0]].upper()
        
        st.write("---")
        st.success(f"🌸 Predicted Flower Species: **{species_name}**")
        
        # Input Summary Table
        st.subheader("Selected Input Measurements")
        input_data = pd.DataFrame({
            "Feature Metric": ["Sepal Length", "Sepal Width", "Petal Length", "Petal Width"],
            "Value (cm)": [sl, sw, pl, pw]
        })
        st.table(input_data)

# --- ABOUT PAGE ---
elif navigation == "About":
    st.title("ℹ️ About This Project")
    st.markdown("""
    ### 🌸 AI Flower Classification System
    This project is an **End-to-End Supervised Machine Learning Application** designed to classify Iris flowers into three distinct species (*Setosa, Versicolor, and Virginica*) based on physical flower measurements.

    ---

    ### 🎯 Project Objectives & Purpose
    * **Data Exploration:** Provide an intuitive dashboard for analyzing raw flower dataset metrics, checking data distributions, and understanding statistics.
    * **Visual Analytics:** Offer interactive visual graphs like histograms and scatter plots to analyze relationships between sepal and petal features.
    * **Automated Machine Learning:** Train a supervised Decision Tree Classifier in real-time, outputting complete model evaluation metrics such as classification reports and confusion matrices.
    * **Live Real-time Inference:** Allow users to manually adjust slider values for customized flower measurements and immediately receive prediction results.

    ---

    ### 🛠️ Tech Stack & Technologies Used
    * **Streamlit:** Framework used for developing the interactive web user interface (UI) and application architecture.
    * **scikit-learn:** Python Machine Learning library used for data splitting, training the Decision Tree model, and evaluating model accuracy.
    * **Pandas & NumPy:** Core statistical tools used for structuring, transforming, and processing tabular data.
    * **Plotly:** Advanced interactive charting library utilized for generating dynamic histograms, scatter plots, and confusion matrix heatmaps.

    ---

    ### 🔄 End-to-End Workflow
    1. **Data Ingestion:** Load and clean the classic 150-sample Iris dataset.
    2. **Exploration & Visualization:** Understand data split across various flower classes.
    3. **Model Training:** Split data into training and test sets (80/20 ratio) and train a **Decision Tree Classifier**.
    4. **Inference & Prediction:** Input new custom feature values via sliders and output live predictions instantly.
    """)