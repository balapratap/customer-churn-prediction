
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

st.markdown("""
    <style>
    div[data-testid="stProgress"] > div > div > div {
        background-color: #16A34A;
    }
    </style>
    """, unsafe_allow_html=True)

# Load dataset

# Load dataset
df = load_data()

# Application heading
st.title("Customer Insights")
st.write("Understand customer retention and identify churn risk.")

# Calculate business metrics
total_customers = len(df)

churned_customers = (df["Churn"] == "Yes").sum()

retained_customers = (df["Churn"] == "No").sum()

churn_rate = (churned_customers / total_customers) * 100


# Customer churn chart
st.subheader("Customer Retention Overview")

churn_counts = df["Churn"].value_counts().reindex(
    ["Yes", "No"],
    fill_value=0
)

fig = px.bar(
    x=["Churned", "Retained"],
    y=churn_counts.values,
    labels={
        "x": "Customer Status",
        "y": "Number of Customers"
    },
    color=["Churned", "Retained"],
    color_discrete_map={
        "Churned": "#2563EB",
        "Retained": "#94A3B8"
    }
)

fig.update_layout(
    showlegend=False,
    height=500,
    plot_bgcolor="white",
    paper_bgcolor="white",
    margin=dict(l=20, r=20, t=20, b=20)
)

fig.update_traces(
    width=0.35
)

col1, col2 = st.columns([1, 1])

with col1:
    st.plotly_chart(
        fig,
        use_container_width=True
    )
with col2:
    st.subheader("Business Metrics")
    
with col2:
    with st.container(border=True):
        st.subheader("Business Overview")

        # First row of metrics
        metric1, metric2 = st.columns(2)

        with metric1:
            st.metric(
                "Total Customers",
                f"{len(df):,}"
            )

        with metric2:
            st.metric(
                "Customers Churned",
                f"{churn_counts.get('Yes', 0):,}"
            )

        # Second row of metrics
        metric3, metric4 = st.columns(2)

        with metric3:
            st.metric(
                "Churn Rate",
                f"{churn_rate:.1f}%"
            )

        with metric4:
            st.metric(
                "Customers Retained",
                f"{churn_counts.get('No', 0):,}"
            )

        # Retention progress indicator
        retention_rate = (retained_customers / total_customers) * 100

        st.divider()

        st.caption("Customer Retention Rate")

        st.progress(
            int(round(retention_rate))
        )

        st.write(f"{retention_rate:.1f}% of customers retained")


# --------------------------------
# Exploratory Data Analysis (EDA)
# --------------------------------


# --------------------------------
# Customer Analytics
# --------------------------------

st.header("Customer Analytics")

# Calculate customer metrics
churn_counts = df["Churn"].value_counts()

churn_percentage = (
    df["Churn"].value_counts(normalize=True) * 100
)

tenure_analysis = df.groupby("Churn")["tenure"].mean()

tenure_stats = df.groupby("Churn")["tenure"].agg(
    ["mean", "min", "max"]
).round(1)

contract_counts = df["Contract"].value_counts()

# --------------------------------
# Section 1: Customer Overview
# --------------------------------

col1, col2 = st.columns(2)

with col1:
    with st.container(border=True):
        st.subheader("Customer Distribution")

        churn_table = pd.DataFrame({
            "Customer Status": ["Retained", "Churned"],
            "Customers": [
                churn_counts.get("No", 0),
                churn_counts.get("Yes", 0)
            ],
            "Percentage": [
                round(churn_percentage.get("No", 0), 1),
                round(churn_percentage.get("Yes", 0), 1)
            ]
        })

        st.dataframe(
            churn_table,
            width="stretch",
            hide_index=True
        )

with col2:
    with st.container(border=True):
        st.subheader("Average Customer Tenure")

        fig = px.bar(
            x=tenure_analysis.index,
            y=tenure_analysis.values,
            labels={
                "x": "Customer Status",
                "y": "Average Tenure (Months)"
            },
            color=tenure_analysis.index,
            color_discrete_map={
                "Yes": "#2563EB",
                "No": "#94A3B8"
            }
        )

        fig.update_traces(
                width=0.35
        )

        fig.update_layout(
            showlegend=False,
            margin=dict(l=10, r=10, t=20, b=10),
            plot_bgcolor="white",
            paper_bgcolor="white"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        
# --------------------------------
# Section 2: Contract Analysis
# --------------------------------

col1, col2 = st.columns(2)

with col1:
    with st.container(border=True):
        st.subheader("Contract Distribution")

        contract_table = contract_counts.rename(
            "Customers"
        ).reset_index()

        st.dataframe(
            contract_table,
            width="stretch",
            hide_index=True
        )


with col2:
    with st.container(border=True):
        st.subheader("Customer Tenure Statistics")

        tenure_table = tenure_stats.reset_index()

        tenure_table.columns = [
            "Customer Status",
            "Average Months",
            "Minimum Months",
            "Maximum Months"
        ]

        styled_tenure_table = (
            tenure_table.style
                .format({"Average Months": "{:.1f}"})
                .set_properties(**{"text-align": "center"})
                .set_table_styles([
                    {
                        "selector": "th",
                        "props": [("text-align", "center")]
                    }
                ])
        )

        st.table(styled_tenure_table)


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
# st.success("Saved Pipeline loaded successfully!")

# --------------------------------
# Customer Input Collection
# --------------------------------


# --------------------------------
# Customer Input Collection
# --------------------------------

st.header("Predict Customer Churn")

st.write(
    "Enter the customer details below to estimate their churn risk."
)

with st.form("customer_form"):

    # Section 1: Personal Information
    st.subheader("1. Personal Information")

    col1, col2 = st.columns(2)

    with col1:
        gender = st.selectbox(
            "Gender",
            ["Female", "Male"],
            index=None,
            placeholder="Select gender"
        )

    with col2:
        senior_citizen = st.selectbox(
            "Senior Citizen",
            ["Yes", "No"],
            index=None,
            placeholder="Select an option",
        )

    col1, col2 = st.columns(2)

    with col1:
        partner = st.selectbox(
            "Partner",
            ["Yes", "No"],
            index=None,
            placeholder="Select an option"
        )

    with col2:
        dependents = st.selectbox(
            "Dependents",
            ["Yes", "No"],
            index=None,
            placeholder="Select an option"
        )

    tenure = st.number_input(
        "Customer Tenure (Months)",
        min_value=0,
        max_value=72,
        value=None,
        placeholder="Enter tenure"
    )

    # Section 2: Services
    st.subheader("2. Customer Services")

    col1, col2 = st.columns(2)

    with col1:
        phone_service = st.selectbox(
            "Phone Service",
            ["Yes", "No"],
            index=None,
            placeholder="Select an option"
        )

    with col2:
        multiple_lines = st.selectbox(
            "Multiple Lines",
            ["Yes", "No", "No phone service"],
            index=None,
            placeholder="Select an option"
        )

    col1, col2 = st.columns(2)

    with col1:
        internet_service = st.selectbox(
            "Internet Service",
            ["DSL", "Fiber optic", "No"],
            index=None,
            placeholder="Select internet service"
        )

    with col2:
        online_security = st.selectbox(
            "Online Security",
            ["Yes", "No", "No internet service"],
            index=None,
            placeholder="Select an option"
        )

    col1, col2 = st.columns(2)

    with col1:
        online_backup = st.selectbox(
            "Online Backup",
            ["Yes", "No", "No internet service"],
            index=None,
            placeholder="Select an option"
        )

    with col2:
        device_protection = st.selectbox(
            "Device Protection",
            ["Yes", "No", "No internet service"],
            index=None,
            placeholder="Select an option"
        )

    col1, col2 = st.columns(2)

    with col1:
        tech_support = st.selectbox(
            "Tech Support",
            ["Yes", "No", "No internet service"],
            index=None,
            placeholder="Select an option"
        )

    with col2:
        streaming_tv = st.selectbox(
            "Streaming TV",
            ["Yes", "No", "No internet service"],
            index=None,
            placeholder="Select an option"
        )

    streaming_movies = st.selectbox(
        "Streaming Movies",
        ["Yes", "No", "No internet service"],
        index=None,
        placeholder="Select an option"
    )

    # Section 3: Billing and Contract
    st.subheader("3. Billing & Contract")

    contract = st.selectbox(
        "Contract Type",
        ["Month-to-month", "One year", "Two year"],
        index=None,
        placeholder="Select contract type"
    )

    paperless_billing = st.selectbox(
        "Paperless Billing",
        ["Yes", "No"],
        index=None,
        placeholder="Select an option"
    )

    payment_method = st.selectbox(
        "Payment Method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)"
        ],
        index=None,
        placeholder="Select payment method"
    )

    col1, col2 = st.columns(2)

    with col1:
        monthly_charges = st.number_input(
            "Monthly Charges",
            min_value=0.0,
            value=None,
            placeholder="Enter monthly charges"
        )

    with col2:
        total_charges = st.number_input(
            "Total Charges",
            min_value=0.0,
            value=None,
            placeholder="Enter total charges"
        )

    st.divider()

    submit_button = st.form_submit_button(
        "Predict Customer Churn",
        use_container_width=True
    )


# --------------------------------
# Collect Customer Information
# --------------------------------


if submit_button:

    # Check whether all fields have been completed
    required_fields = {
        "Gender": gender,
        "Senior Citizen": senior_citizen,
        "Partner": partner,
        "Dependents": dependents,
        "Tenure": tenure,
        "Phone Service": phone_service,
        "Multiple Lines": multiple_lines,
        "Internet Service": internet_service,
        "Online Security": online_security,
        "Online Backup": online_backup,
        "Device Protection": device_protection,
        "Tech Support": tech_support,
        "Streaming TV": streaming_tv,
        "Streaming Movies": streaming_movies,
        "Contract": contract,
        "Paperless Billing": paperless_billing,
        "Payment Method": payment_method,
        "Monthly Charges": monthly_charges,
        "Total Charges": total_charges
    }

    missing_fields = []

    for field, value in required_fields.items():
        if value is None:
            missing_fields.append(field)

    if missing_fields:
        st.error(
            "Please complete all customer information fields."
        )

    else:
        if senior_citizen == "Yes":
            senior_citizen_value = 1
        else:
            senior_citizen_value = 0

        # Prepare customer information
        customer_data = pd.DataFrame({
            "gender": [gender],
            "SeniorCitizen": [senior_citizen_value],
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

        # Input validation
        if tenure < 0 or tenure > 72:
            st.error("Tenure must be between 0 and 72 months.")

        elif monthly_charges < 0:
            st.error("Monthly Charges cannot be negative.")

        elif total_charges < 0:
            st.error("Total Charges cannot be negative.")

        else:

            # Get churn probabilities
            probabilities = loaded_pipeline.predict_proba(
                customer_data
            )

            # Find probability of churn
            yes_index = list(
                loaded_pipeline.classes_
            ).index("Yes")

            churn_probability = probabilities[0][yes_index]

            # Decision threshold
            threshold = 0.30

            if churn_probability >= threshold:
                prediction = "Yes"
            else:
                prediction = "No"

            # Display prediction
            st.subheader("Customer Churn Prediction")

            if prediction == "Yes":
                st.warning("This customer has a higher churn risk.")
            else:
                st.success("This customer has a lower churn risk.")

            st.metric(
                "Churn Probability",
                f"{churn_probability * 100:.2f}%"
            )

            st.metric(
                "Retention Probability",
                f"{(1 - churn_probability) * 100:.2f}%"
            )
