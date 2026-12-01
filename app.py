
import streamlit as st
import pandas as pd
import plotly.express as px
import joblib

from modules.data_loader import load_data

# Page configuration
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

# Load dataset
df = load_data()

# Application title
st.title("📊 Customer Churn Prediction")
st.write("Analyze customer behavior and predict customer churn.")

# Display dataset information
st.subheader("Dataset Overview")

col1, col2 = st.columns(2)

with col1:
    st.metric("Total Customers", df.shape[0])

with col2:
    st.metric("Total Features", df.shape[1])

# Display dataset
st.subheader("Customer Dataset")
st.dataframe(df.head(10), width="stretch")

# --------------------------------
# Exploratory Data Analysis (EDA)
# --------------------------------

st.header("Exploratory Data Analysis")

st.subheader("Customer Churn Distribution")

# Count customers in each churn category
churn_counts = df["Churn"].value_counts()

# Display the counts
st.write(churn_counts)

# Calculate churn percentage
churn_percentage = df["Churn"].value_counts(normalize=True) * 100

# Display churn percentage
st.subheader("Churn Percentage")
st.write(churn_percentage)

# Create a bar chart for churn distribution

fig = px.bar(
    x=churn_counts.index,
    y=churn_counts.values,
    labels={
        "x": "Churn Status",
        "y": "Number of Customers"
    },
    title="Customer Churn Distribution"
)

# Display the chart in Streamlit
st.plotly_chart(fig, use_container_width=True)

# Customer Tenure Analysis

st.subheader("Customer Tenure Analysis")

# Calculate average tenure for each churn category
tenure_analysis = df.groupby("Churn")["tenure"].mean()

# Display the result
st.write(tenure_analysis)

# Create a bar chart for average customer tenure

fig = px.bar(
    x=tenure_analysis.index,
    y=tenure_analysis.values,
    labels={
        "x": "Churn Status",
        "y": "Average Tenure (Months)"
    },
    title="Average Customer Tenure by Churn Status"
)

# Display the chart
st.plotly_chart(fig, use_container_width=True)

# Grouping and aggregation

st.subheader("Tenure Statistical Analysis")

tenure_stats = df.groupby("Churn")["tenure"].agg(
    ["mean", "min", "max"]
)

st.write(tenure_stats)

# Categorical Data Analysis

st.header("Categorical Data Analysis")

st.subheader("Contract Type Distribution")

contract_counts = df["Contract"].value_counts()

st.write(contract_counts)

fig = px.bar(
    x=contract_counts.index,
    y=contract_counts.values,
    labels={
        "x": "Contract Type",
        "y": "Number of Records"
    },
    title="Contract Type Distribution"
)

st.plotly_chart(fig, use_container_width=True)

# Data Preprocessing

st.header("Data Preprocessing")

# Check missing values in each column
missing_values = df.isnull().sum()

st.subheader("Missing Values")
st.write(missing_values)

# Calculate total missing values
total_missing = df.isnull().sum().sum()

st.write("Total Missing Values:", total_missing)

# Handle missing values

# Calculate median of TotalCharges
#median_value = df["TotalCharges"].median()

# Fill missing values with median
#df["TotalCharges"] = df["TotalCharges"].fillna(median_value)

# Check missing values again
# st.subheader("Missing Values After Cleaning")

# st.write(df.isnull().sum().sum())

# # One-Hot Encoding

# encoded_data = pd.get_dummies(
#     df[["Contract"]],
#     columns=["Contract"],
#     dtype=int
# )

# st.subheader("One-Hot Encoding Example")
# st.dataframe(encoded_data.head(10))


# # --------------------------------
# # Prepare Data for Machine Learning
# # --------------------------------

# # Step 1: Separate Features (X) and Target (y)

# X = df.drop(columns=["Churn", "customerID"])

# y = df["Churn"]


# # Step 2: Convert categorical columns into numerical columns

# X = pd.get_dummies(
#     X,
#     drop_first=True,
#     dtype=int
# )


# # Step 3: Split the dataset into training and testing data

# from sklearn.model_selection import train_test_split

# X_train, X_test, y_train, y_test = train_test_split(
#     X,
#     y,
#     test_size=0.2,
#     random_state=42,
#     stratify=y
# )

# # Step 4: Display dataset information

# st.header("Machine Learning Data Preparation")

# st.subheader("Encoded Feature Dataset")

# st.write("Original Dataset Shape:", df.shape)
# st.write("Encoded Feature Shape:", X.shape)

# st.dataframe(X.head())

# st.subheader("Training and Testing Data")

# st.write("Training Features:", X_train.shape)
# st.write("Testing Features:", X_test.shape)

# st.write("Training Target:", y_train.shape)
# st.write("Testing Target:", y_test.shape)

# # --------------------------------
# # Logistic Regression Model
# # --------------------------------

# # Create the model
# model = LogisticRegression(max_iter=1000)

# # Train the model
# model.fit(X_train, y_train)

# st.header("Logistic Regression Model")

# st.write("Model training completed successfully!")

# # --------------------------------
# # Make Predictions
# # --------------------------------

# y_pred = model.predict(X_test)

# st.header("Machine Learning Predictions")

# st.write("Actual Churn Values:")
# st.write(y_test.head(10))

# st.write("Predicted Churn Values:")
# st.write(y_pred[:10])

# # --------------------------------
# # Model Evaluation
# # --------------------------------

# accuracy = accuracy_score(y_test, y_pred)

# st.header("Model Evaluation")

# st.write("Model Accuracy:", accuracy)

# st.write("Accuracy Percentage:", accuracy * 100)

# #confusion matrix

# from sklearn.metrics import confusion_matrix

# cm = confusion_matrix(y_test, y_pred)

# st.subheader("Confusion Matrix")

# st.write("Rows = Actual Values | Columns = Predicted Values")

# st.dataframe(
#     pd.DataFrame(
#         cm,
#         index=["Actual No", "Actual Yes"],
#         columns=["Predicted No", "Predicted Yes"]
#     )
# )

# # --------------------------------
# # Precision, Recall and F1-score
# # --------------------------------

# from sklearn.metrics import precision_score, recall_score, f1_score

# precision = precision_score(y_test, y_pred, pos_label="Yes")

# recall = recall_score(y_test, y_pred, pos_label="Yes")

# f1 = f1_score(y_test, y_pred, pos_label="Yes")

# st.subheader("Classification Metrics")

# st.write("Precision:", precision)
# st.write("Recall:", recall)
# st.write("F1 Score:", f1)

# # --------------------------------
# # Classification Report
# # --------------------------------



# # Classification Report
# st.subheader("Classification Report")

# report = classification_report(
#     y_test,
#     y_pred,
#     output_dict=True
# )

# report_df = pd.DataFrame(report).transpose()

# st.dataframe(report_df.round(2))

# from sklearn.ensemble import RandomForestClassifier

# Create Random Forest model
# rf_model = RandomForestClassifier(
#     n_estimators=100,
#     random_state=42
# )

# # Train the model
# rf_model.fit(X_train, y_train)

# # Make predictions
# rf_pred = rf_model.predict(X_test)

# from sklearn.metrics import accuracy_score
# from sklearn.metrics import classification_report
# from sklearn.metrics import confusion_matrix

# # Calculate accuracy
# rf_accuracy = accuracy_score(y_test, rf_pred)

# # Generate classification report
# rf_report = classification_report(
#     y_test,
#     rf_pred
# )

# # Generate confusion matrix
# rf_cm = confusion_matrix(y_test, rf_pred)

# # Display results
# st.header("Random Forest Evaluation")

# st.write("Random Forest Accuracy:", round(rf_accuracy, 4))

# st.subheader("Classification Report")
# st.text(rf_report)

# st.subheader("Confusion Matrix")

# st.write("Rows = Actual Values | Columns = Predicted Values")

# st.dataframe(
#     pd.DataFrame(
#         rf_cm,
#         index=["Actual No", "Actual Yes"],
#         columns=["Predicted No", "Predicted Yes"]
#     )
# )

# from sklearn.model_selection import GridSearchCV
# from sklearn.ensemble import RandomForestClassifier

# from sklearn.model_selection import GridSearchCV
# from sklearn.ensemble import RandomForestClassifier

# # Define hyperparameter combinations
# param_grid = {
#     "n_estimators": [100, 200],
#     "max_depth": [10, 20],
#     "min_samples_split": [2, 10],
#     "min_samples_leaf": [1, 4]
# }

# # Create the Random Forest model
# rf_model = RandomForestClassifier(random_state=42)

# # Create GridSearchCV
# grid_search = GridSearchCV(
#     estimator=rf_model,
#     param_grid=param_grid,
#     cv=5,
#     scoring="accuracy",
#     n_jobs=-1,
#     verbose=1
# )

# # Train and search for the best settings
# grid_search.fit(X_train, y_train)

# # Get the best model
# best_rf_model = grid_search.best_estimator_

# # Make predictions
# rf_tuned_pred = best_rf_model.predict(X_test)

# # Evaluate accuracy on test data
# rf_tuned_accuracy = accuracy_score(y_test, rf_tuned_pred)

# st.header("Tuned Random Forest Results")

# st.write("Best Parameters:", grid_search.best_params_)
# st.write("Best Cross-Validation Accuracy:", round(grid_search.best_score_, 4))
# st.write("Test Accuracy:", round(rf_tuned_accuracy, 4))

# st.subheader("TunedRandom Forest Evaluation")

# # Generate classification report
# trf_report = classification_report(
#     y_test,
#     rf_tuned_pred
# )

# st.text(trf_report)

# # Get feature importance
# importances = best_rf_model.feature_importances_

# # Create a DataFrame
# feature_importance_df = pd.DataFrame({
#     "Feature": X.columns,
#     "Importance": importances
# })

# # Sort from highest to lowest
# feature_importance_df = feature_importance_df.sort_values(
#     by="Importance",
#     ascending=False
# )

# # Display top 10 features
# st.header("Feature Importance")

# st.dataframe(feature_importance_df.head(10))


# # Save Logistic Regression
# joblib.dump(model, "models/logistic_model.pkl")

# # Save Tuned Random Forest
# joblib.dump(best_rf_model, "models/tuned_random_forest_model.pkl")

# st.success("Models saved successfully!")

# # Load Logistic Regression
# loaded_lr_model = joblib.load(
#     "models/logistic_model.pkl"
# )

# # Load Tuned Random Forest
# loaded_rf_model = joblib.load(
#     "models/tuned_random_forest_model.pkl"
# )

# st.success("Saved models loaded successfully!")

#Data Preprocessing for Deployment

# X = df.drop(columns=["Churn", "customerID"])
# y = df["Churn"]

# X_train, X_test, y_train, y_test = train_test_split(
#     X,
#     y,
#     test_size=0.2,
#     random_state=42,
#     stratify=y
# )

# numeric_features = X.select_dtypes(
#     include=["int64", "float64"]
# ).columns

# categorical_features = X.select_dtypes(
#     include=["object"]
# ).columns

# numeric_transformer = Pipeline(steps=[
#     ("imputer", SimpleImputer(strategy="median")),
#     ("scaler", StandardScaler())
# ])

# categorical_transformer = Pipeline(steps=[
#     ("imputer", SimpleImputer(strategy="most_frequent")),
#     ("encoder", OneHotEncoder(
#         drop="first",
#         handle_unknown="ignore"
#     ))
# ])

# preprocessor = ColumnTransformer(
#     transformers=[
#         ("num", numeric_transformer, numeric_features),
#         ("cat", categorical_transformer, categorical_features)
#     ]
# )

# lr_pipeline = Pipeline(steps=[
#     ("preprocessor", preprocessor),
#     ("model", LogisticRegression(max_iter=1000))
# ])

# lr_pipeline.fit(X_train, y_train)

# lr_predictions = lr_pipeline.predict(X_test)

# lr_accuracy = accuracy_score(y_test, lr_predictions)

# st.header("Pipeline Model Evaluation")

# st.write("Pipeline Accuracy:", round(lr_accuracy, 4))

# st.subheader("Classification Report")

# st.text(
#     classification_report(y_test, lr_predictions)
# )

# Save the complete trained Pipeline

# joblib.dump(
#     lr_pipeline,
#     "models/logistic_pipeline.pkl"
# )

#st.success("Complete Pipeline saved successfully!")

loaded_pipeline = joblib.load(
    "models/logistic_pipeline.pkl"
)
st.success("Saved Pipeline loaded successfully!")

# --------------------------------
# Customer Input Collection
# --------------------------------

st.header("Customer Information")

with st.form("customer_form"):

    gender = st.selectbox(
        "Gender",
        ["Female", "Male"]
    )

    senior_citizen = st.selectbox(
        "Senior Citizen",
        [0, 1]
    )

    partner = st.selectbox(
        "Partner",
        ["Yes", "No"]
    )

    dependents = st.selectbox(
        "Dependents",
        ["Yes", "No"]
    )

    tenure = st.number_input(
        "Tenure (Months)",
        min_value=0,
        max_value=72,
        value=12
    )

    phone_service = st.selectbox(
        "Phone Service",
        ["Yes", "No"]
    )

    multiple_lines = st.selectbox(
        "Multiple Lines",
        ["Yes", "No", "No phone service"]
    )

    internet_service = st.selectbox(
        "Internet Service",
        ["DSL", "Fiber optic", "No"]
    )

    online_security = st.selectbox(
        "Online Security",
        ["Yes", "No", "No internet service"]
    )

    online_backup = st.selectbox(
        "Online Backup",
        ["Yes", "No", "No internet service"]
    )

    device_protection = st.selectbox(
        "Device Protection",
        ["Yes", "No", "No internet service"]
    )

    tech_support = st.selectbox(
        "Tech Support",
        ["Yes", "No", "No internet service"]
    )

    streaming_tv = st.selectbox(
        "Streaming TV",
        ["Yes", "No", "No internet service"]
    )

    streaming_movies = st.selectbox(
        "Streaming Movies",
        ["Yes", "No", "No internet service"]
    )

    contract = st.selectbox(
        "Contract",
        ["Month-to-month", "One year", "Two year"]
    )

    paperless_billing = st.selectbox(
        "Paperless Billing",
        ["Yes", "No"]
    )

    payment_method = st.selectbox(
        "Payment Method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)"
        ]
    )

    monthly_charges = st.number_input(
        "Monthly Charges",
        min_value=0.0,
        value=75.0
    )

    total_charges = st.number_input(
        "Total Charges",
        min_value=0.0,
        value=900.0
    )

    submit_button = st.form_submit_button(
        "Submit Customer Information"
    )

# --------------------------------
# Collect Customer Information
# --------------------------------

if submit_button:

    customer_data = pd.DataFrame({
        "gender": [gender],
        "SeniorCitizen": [senior_citizen],
        "Partner": [partner],
        "Dependents": [dependents],
        "tenure": [tenure],
        "PhoneService": [phone_service],
        "MultipleLines": [multiple_lines],
        "InternetService": [internet_service],
        "OnlineSecurity": [online_security],
        "OnlineBackup": [online_backup],
        "DeviceProtection": [device_protection],
        "TechSupport": [tech_support],
        "StreamingTV": [streaming_tv],
        "StreamingMovies": [streaming_movies],
        "Contract": [contract],
        "PaperlessBilling": [paperless_billing],
        "PaymentMethod": [payment_method],
        "MonthlyCharges": [monthly_charges],
        "TotalCharges": [total_charges]
    })

    st.subheader("Submitted Customer Information")

    st.dataframe(customer_data)

    # Input validation
    if tenure < 0 or tenure > 72:
        st.error("Tenure must be between 0 and 72 months.")

    elif monthly_charges < 0:
        st.error("Monthly Charges cannot be negative.")

    elif total_charges < 0:
        st.error("Total Charges cannot be negative.")

    else:
        st.success("Customer information is valid!")

        # Get churn probabilities
        probabilities = loaded_pipeline.predict_proba(customer_data)

        # Find the probability of churn (Yes)
        yes_index = list(loaded_pipeline.classes_).index("Yes")
        churn_probability = probabilities[0][yes_index]

        # Set our decision threshold
        threshold = 0.30
        # Make prediction using our threshold
        if churn_probability >= threshold:
            prediction = "Yes"
        else:
            prediction = "No"

        st.subheader("Customer Churn Prediction")
        st.write("Predicted Churn:", prediction)

        st.subheader("Prediction Probabilities")
        st.write(f"Churn Probability: {churn_probability * 100:.2f}%")
        st.write(f"No Churn Probability: {(1 - churn_probability) * 100:.2f}%")

        st.write("Decision Threshold:", f"{threshold * 100:.0f}%")



