import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
)

# Page configuration
st.set_page_config(page_title="Streamlit Data Science App", layout="wide")

# Styling
st.markdown("""
    <style>
    [data-testid="stAppViewContainer"] {
        background-color: #0e1117;
    }
    [data-testid="stHeader"] {
        background-color: rgba(0,0,0,0);
    }
    .main {
        background-color: #0e1117;
    }
    div.stButton > button:first-child {
        background-color: #ff4b4b !important;
        color: white !important;
        border: none;
    }
    [data-testid="stSidebar"] {
        background-color: #262730 !important;
    }
    /* Ensure text is white */
    .stMarkdown, p, h1, h2, h3, h4, h5, h6, label {
        color: #ffffff !important;
    }
    </style>
    """, unsafe_allow_html=True)

st.title("🚀 Comprehensive Data Science App")
st.sidebar.title("Navigation")

# SESSION STATE INITIALIZATION
if 'df' not in st.session_state:
    st.session_state.df = None
if 'model' not in st.session_state:
    st.session_state.model = None
if 'features' not in st.session_state:
    st.session_state.features = None
if 'target' not in st.session_state:
    st.session_state.target = None
if 'task_type' not in st.session_state:
    st.session_state.task_type = None

# Sidebar options
options = [
    "Upload Dataset", 
    "Understand Dataset", 
    "Data Cleaning", 
    "Visualization", 
    "Feature Selection", 
    "Train/Test Split", 
    "Model Training", 
    "Model Evaluation",
    "Prediction"
]
choice = st.sidebar.radio("Go to", options)

# --- 1. UPLOAD DATASET ---
if choice == "Upload Dataset":
    st.header("📤 Upload Your Dataset")
    uploaded_file = st.file_uploader("Choose a CSV or Excel file", type=["csv", "xlsx"])
    
    if uploaded_file is not None:
        try:
            if uploaded_file.name.endswith('.csv'):
                st.session_state.df = pd.read_csv(uploaded_file)
            else:
                st.session_state.df = pd.read_excel(uploaded_file)
            st.success("Dataset uploaded successfully!")
            st.write("### Dataset Preview:")
            st.dataframe(st.session_state.df.head())
        except Exception as e:
            st.error(f"Error: {e}")
    elif st.session_state.df is not None:
        st.info("Using previously uploaded dataset.")
        st.dataframe(st.session_state.df.head())

# --- 2. UNDERSTAND DATASET ---
elif choice == "Understand Dataset":
    st.header("🔍 Understand Your Dataset")
    if st.session_state.df is not None:
        df = st.session_state.df
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("### Dataset Shape")
            st.write(df.shape)
            st.write("### Data Types")
            st.write(df.dtypes)
            
        with col2:
            st.write("### Missing Values")
            st.write(df.isnull().sum())
            st.write("### Data Description")
            st.write(df.describe())
            
        st.write("### Dataset Info")
        import io
        buffer = io.StringIO()
        df.info(buf=buffer)
        s = buffer.getvalue()
        st.text(s)
    else:
        st.warning("Please upload a dataset first.")

# --- 3. DATA CLEANING ---
elif choice == "Data Cleaning":
    st.header("🧹 Data Cleaning")
    if st.session_state.df is not None:
        df = st.session_state.df.copy()
        
        st.write("### Missing Values")
        st.write(df.isnull().sum())
        
        clean_method = st.selectbox("Choose a method to handle missing values", ["Select...", "Mean Imputation", "Median Imputation", "Mode Imputation", "Drop Rows", "None"])
        
        if clean_method != "Select..." and clean_method != "None":
            num_cols = df.select_dtypes(include=[np.number]).columns
            cat_cols = df.select_dtypes(include=['object']).columns
            
            if clean_method == "Mean Imputation":
                df[num_cols] = df[num_cols].fillna(df[num_cols].mean())
            elif clean_method == "Median Imputation":
                df[num_cols] = df[num_cols].fillna(df[num_cols].median())
            elif clean_method == "Mode Imputation":
                for col in cat_cols:
                    df[col] = df[col].fillna(df[col].mode()[0])
            elif clean_method == "Drop Rows":
                df = df.dropna()
            
            st.session_state.df = df
            st.success(f"Missing values handled using {clean_method}")
            st.write(st.session_state.df.isnull().sum())
            
        if st.checkbox("Handle Duplicates"):
            df = df.drop_duplicates()
            st.session_state.df = df
            st.success("Duplicates removed.")
    else:
        st.warning("Please upload a dataset first.")

# --- 4. VISUALIZATION ---
elif choice == "Visualization":
    st.header("📊 Visualization")
    if st.session_state.df is not None:
        df = st.session_state.df
        viz_type = st.selectbox("Select Plot Type", ["Correlation Heatmap", "Distribution Plot", "Scatter Plot"])
        
        if viz_type == "Correlation Heatmap":
            st.write("### Correlation Heatmap")
            plt.figure(figsize=(10, 8))
            sns.heatmap(df.corr(numeric_only=True), annot=True, cmap='coolwarm', fmt=".2f")
            st.pyplot(plt)
            
        elif viz_type == "Distribution Plot":
            col = st.selectbox("Select Column for Distribution", df.columns)
            st.write(f"### Distribution of {col}")
            plt.figure(figsize=(8, 6))
            sns.histplot(df[col], kde=True, color='purple')
            st.pyplot(plt)
            
        elif viz_type == "Scatter Plot":
            x_axis = st.selectbox("X-axis", df.columns)
            y_axis = st.selectbox("Y-axis", df.columns, index=1 if len(df.columns) > 1 else 0)
            st.write(f"### Scatter Plot: {x_axis} vs {y_axis}")
            plt.figure(figsize=(8, 6))
            sns.scatterplot(x=df[x_axis], y=df[y_axis], hue=df[y_axis], palette='viridis')
            st.pyplot(plt)
    else:
        st.warning("Please upload a dataset first.")

# --- 5. FEATURE SELECTION ---
elif choice == "Feature Selection":
    st.header("🎯 Feature Selection")
    if st.session_state.df is not None:
        df = st.session_state.df
        
        st.session_state.target = st.selectbox("Select Target Variable (Y)", df.columns)
        st.session_state.features = st.multiselect("Select Feature Variables (X)", [col for col in df.columns if col != st.session_state.target])
        
        if st.session_state.features and st.session_state.target:
            st.success(f"Selected Target: {st.session_state.target}")
            st.success(f"Selected Features: {st.session_state.features}")
            
            st.session_state.task_type = st.radio("Is this a Regression or Classification task?", ["Regression", "Classification"])
    else:
        st.warning("Please upload a dataset first.")

# --- 6. TRAIN/TEST SPLIT ---
elif choice == "Train/Test Split":
    st.header("✂️ Train/Test Split")
    if st.session_state.features and st.session_state.target:
        split_size = st.slider("Test Size (%)", 10, 50, 20) / 100
        
        X = st.session_state.df[st.session_state.features]
        y = st.session_state.df[st.session_state.target]
        
        # Simple encoding for categorical features
        X = pd.get_dummies(X)
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=split_size, random_state=42)
        
        st.session_state.X_train, st.session_state.X_test = X_train, X_test
        st.session_state.y_train, st.session_state.y_test = y_train, y_test
        
        st.write(f"Training set size: {len(X_train)}")
        st.write(f"Testing set size: {len(X_test)}")
        st.success("Train/Test Split successful!")
    else:
        st.warning("Please select features and target in the Feature Selection section.")

# --- 7. MODEL TRAINING ---
elif choice == "Model Training":
    st.header("🤖 Model Training")
    if 'X_train' in st.session_state:
        if st.session_state.task_type == "Regression":
            algo = st.selectbox("Select Regression Algorithm", ["Linear Regression", "Random Forest Regressor"])
            if st.button("Train Model"):
                model = LinearRegression() if algo == "Linear Regression" else RandomForestRegressor()
                model.fit(st.session_state.X_train, st.session_state.y_train)
                st.session_state.model = model
                st.success(f"{algo} trained successfully!")
        
        elif st.session_state.task_type == "Classification":
            algo = st.selectbox("Select Classification Algorithm", ["Logistic Regression", "Random Forest Classifier"])
            if st.button("Train Model"):
                model = LogisticRegression(max_iter=1000) if algo == "Logistic Regression" else RandomForestClassifier()
                model.fit(st.session_state.X_train, st.session_state.y_train)
                st.session_state.model = model
                st.success(f"{algo} trained successfully!")
    else:
        st.warning("Please perform Train/Test Split first.")

# --- 8. MODEL EVALUATION ---
elif choice == "Model Evaluation":
    st.header("📈 Model Evaluation")
    if st.session_state.model is not None:
        y_pred = st.session_state.model.predict(st.session_state.X_test)
        
        if st.session_state.task_type == "Regression":
            mse = mean_squared_error(st.session_state.y_test, y_pred)
            mae = mean_absolute_error(st.session_state.y_test, y_pred)
            r2 = r2_score(st.session_state.y_test, y_pred)
            
            st.write(f"**Mean Squared Error (MSE):** {mse:.4f}")
            st.write(f"**Mean Absolute Error (MAE):** {mae:.4f}")
            st.write(f"**R2 Score:** {r2:.4f}")
            
        elif st.session_state.task_type == "Classification":
            acc = accuracy_score(st.session_state.y_test, y_pred)
            st.write(f"**Accuracy:** {acc:.4f}")
            
            # Simple confusion matrix
            st.write("### Confusion Matrix")
            cm = confusion_matrix(st.session_state.y_test, y_pred)
            plt.figure(figsize=(6, 4))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
            st.pyplot(plt)
    else:
        st.warning("Please train a model first.")

# --- 9. PREDICTION ---
elif choice == "Prediction":
    st.header("🔮 Make a Prediction")
    if st.session_state.model is not None:
        st.write("Provide input for the selected features:")
        input_data = {}
        
        for feature in st.session_state.features:
            if st.session_state.df[feature].dtype in [np.float64, np.int64]:
                input_data[feature] = st.number_input(f"Enter {feature}", value=float(st.session_state.df[feature].mean()))
            else:
                input_data[feature] = st.selectbox(f"Select {feature}", st.session_state.df[feature].unique())
        
        if st.button("Predict"):
            input_df = pd.DataFrame([input_data])
            # Handle categorical encoding as in training
            X_train_cols = st.session_state.X_train.columns
            input_df_encoded = pd.get_dummies(input_df)
            
            # Align columns
            for col in X_train_cols:
                if col not in input_df_encoded.columns:
                    input_df_encoded[col] = 0
            input_df_encoded = input_df_encoded[X_train_cols]
            
            prediction = st.session_state.model.predict(input_df_encoded)
            st.success(f"Predicted {st.session_state.target}: {prediction[0]}")
    else:
        st.warning("Please train a model first.")
