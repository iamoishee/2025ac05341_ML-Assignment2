import os
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

st.set_page_config(
    page_title="Bank Subscription Prediction System",
    layout="wide",
    initial_sidebar_state="collapsed",
    menu_items={"About": "ML-Powered Bank Marketing Campaign Predictor"}
)

# Custom CSS with green/teal theme
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Roboto:wght@400;500;700;900&display=swap');

    * {
        font-family: 'Roboto', sans-serif;
    }

    .main {
        padding: 1.5rem;
    }

    h1 {
        color: #0d7377;
        text-align: center;
        font-size: 2.5rem;
        margin-bottom: 0.3rem;
        font-weight: 900;
    }

    h2 {
        color: #14919b;
        border-left: 5px solid #0d7377;
        padding-left: 1rem;
        margin-top: 2rem;
        font-weight: 700;
    }

    h3 {
        color: #0d7377;
        font-weight: 600;
    }

    .metric-card {
        background: linear-gradient(135deg, #e6f9f7 0%, #ccf2ef 100%);
        border-radius: 12px;
        padding: 1.5rem;
        border: 2px solid #0d7377;
        margin: 0.5rem 0;
    }

    .prediction-positive {
        background-color: #d4edda;
        color: #155724;
        padding: 1.5rem;
        border-radius: 8px;
        border-left: 5px solid #28a745;
        font-weight: 600;
    }

    .prediction-negative {
        background-color: #f8d7da;
        color: #721c24;
        padding: 1.5rem;
        border-radius: 8px;
        border-left: 5px solid #dc3545;
        font-weight: 600;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 0.5rem;
    }

    .stTabs [data-baseweb="tab"] {
        padding: 0.8rem 1.2rem;
        border-radius: 6px;
        font-weight: 600;
        color: #666;
        background-color: #f0f0f0;
    }

    .stTabs [aria-selected="true"] {
        color: white;
        background-color: #0d7377;
    }

    .stButton>button {
        background-color: #0d7377;
        color: white;
        font-weight: 600;
        border-radius: 8px;
        padding: 0.5rem 2rem;
    }

    .stButton>button:hover {
        background-color: #14919b;
    }
</style>
""", unsafe_allow_html=True)

# Load persisted evaluation statistics
try:
    with open('saved_models/metrics.json') as stats_file:
        performance_stats = json.load(stats_file)
except:
    performance_stats = {}

# Classifiers available for selection
classifier_options = list(performance_stats.keys()) if performance_stats else [
    'LogisticRegression', 'DecisionTree', 'KNN', 'GaussianNB', 'RandomForest'
]

# ============================================================================
# HEADER
# ============================================================================
st.markdown("# 🏦 Bank Subscription Prediction System")
st.markdown("**ML-Powered Term Deposit Campaign Analysis**")
st.markdown("---")

# ============================================================================
# SIDEBAR
# ============================================================================
with st.sidebar:
    st.markdown("## ⚙️ Settings")

    chosen_classifier = st.selectbox(
        "Choose Classification Model",
        classifier_options,
        help="Select the ML model for prediction"
    )

    if performance_stats and chosen_classifier in performance_stats:
        st.markdown("### 📊 Model Performance")

        stats = performance_stats[chosen_classifier]

        st.metric("Accuracy", f"{stats.get('Accuracy', 0):.4f}")
        st.metric("AUC", f"{stats.get('AUC', 0):.4f}")
        st.metric("Precision", f"{stats.get('Precision', 0):.4f}")
        st.metric("Recall", f"{stats.get('Recall', 0):.4f}")
        st.metric("F1 Score", f"{stats.get('F1', 0):.4f}")
        st.metric("MCC", f"{stats.get('MCC', 0):.4f}")

    st.markdown("---")
    st.markdown("""
    ### 📖 About

    This system predicts whether a bank client will subscribe to a term deposit based on:

    - Demographics (age, job, education)
    - Financial status (balance, loans)
    - Campaign details (contact, duration)
    - Previous interactions
    """)

# ============================================================================
# MAIN TABS
# ============================================================================
tab_individual, tab_bulk, tab_leaderboard = st.tabs([
    "👤 Single Prediction",
    "📁 Batch Prediction",
    "📈 Model Comparison"
])

# ============================================================================
# TAB 1: SINGLE PREDICTION
# ============================================================================
with tab_individual:
    st.markdown("## Enter Client Information")

    # Build the client input form
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("### 👤 Personal Details")
        client_age = st.number_input("Age", min_value=18, max_value=100, value=40)
        client_job = st.selectbox("Job Type", [
            'admin.', 'blue-collar', 'entrepreneur', 'housemaid',
            'management', 'retired', 'self-employed', 'services',
            'student', 'technician', 'unemployed', 'unknown'
        ])
        marital_state = st.selectbox("Marital Status", ['married', 'single', 'divorced'])
        education_level = st.selectbox("Education", ['primary', 'secondary', 'tertiary', 'unknown'])

    with col2:
        st.markdown("### 💰 Financial Details")
        credit_default = st.selectbox("Has Credit Default?", ['no', 'yes'])
        avg_balance = st.number_input("Average Balance (€)", value=1000)
        housing_loan = st.selectbox("Has Housing Loan?", ['no', 'yes'])
        personal_loan = st.selectbox("Has Personal Loan?", ['no', 'yes'])

    with col3:
        st.markdown("### 📞 Campaign Details")
        contact_channel = st.selectbox("Contact Type", ['cellular', 'telephone', 'unknown'])
        contact_day = st.number_input("Last Contact Day", min_value=1, max_value=31, value=15)
        contact_month = st.selectbox("Last Contact Month", [
            'jan', 'feb', 'mar', 'apr', 'may', 'jun',
            'jul', 'aug', 'sep', 'oct', 'nov', 'dec'
        ])
        call_duration = st.number_input("Last Contact Duration (sec)", value=200)
        contact_count = st.number_input("Number of Contacts", min_value=1, value=2)
        days_since_contact = st.number_input("Days Since Last Contact", value=-1)
        prior_contacts = st.number_input("Previous Contacts", min_value=0, value=0)
        prior_outcome = st.selectbox("Previous Campaign Outcome", [
            'success', 'failure', 'other', 'unknown'
        ])

    # Prediction button
    if st.button("🔮 Predict Subscription", key="single_predict"):
        # Assemble the client profile dataframe
        client_profile_frame = pd.DataFrame({
            'age': [client_age],
            'job': [client_job],
            'marital': [marital_state],
            'education': [education_level],
            'default': [credit_default],
            'balance': [avg_balance],
            'housing': [housing_loan],
            'loan': [personal_loan],
            'contact': [contact_channel],
            'day': [contact_day],
            'month': [contact_month],
            'duration': [call_duration],
            'campaign': [contact_count],
            'pdays': [days_since_contact],
            'previous': [prior_contacts],
            'poutcome': [prior_outcome]
        })

        try:
            # Load the saved pipeline and score the client
            trained_pipeline = joblib.load(f"saved_models/{chosen_classifier}.joblib")
            outcome_label = trained_pipeline.predict(client_profile_frame)[0]
            outcome_confidence = trained_pipeline.predict_proba(client_profile_frame)[0]

            # Display result
            st.markdown("---")
            st.markdown("## 📊 Prediction Result")

            if outcome_label == 'yes':
                st.markdown(f"""
                <div class="prediction-positive">
                    <h3>✅ LIKELY TO SUBSCRIBE</h3>
                    <p><strong>Model:</strong> {chosen_classifier}</p>
                    <p><strong>Confidence:</strong> {outcome_confidence[1]:.2%}</p>
                    <p><strong>Recommendation:</strong> High priority client - focus marketing efforts</p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="prediction-negative">
                    <h3>❌ UNLIKELY TO SUBSCRIBE</h3>
                    <p><strong>Model:</strong> {chosen_classifier}</p>
                    <p><strong>Confidence:</strong> {outcome_confidence[0]:.2%}</p>
                    <p><strong>Recommendation:</strong> Low priority - consider alternative products</p>
                </div>
                """, unsafe_allow_html=True)

        except Exception as e:
            st.error(f"❌ Error: {str(e)}")

# ============================================================================
# TAB 2: BATCH PREDICTION
# ============================================================================
with tab_bulk:
    st.markdown("## Batch Prediction from CSV")
    st.markdown("Upload a CSV file with client data to get predictions for multiple clients")

    uploaded_csv = st.file_uploader(
        "Choose CSV File",
        type="csv",
        help="CSV should have the same columns as test_data.csv"
    )

    if uploaded_csv is not None:
        bulk_records = pd.read_csv(uploaded_csv)

        st.markdown(f"**Loaded {len(bulk_records)} records**")
        st.dataframe(bulk_records.head(), use_container_width=True)

        if st.button("🔮 Predict All", key="batch_predict"):
            try:
                with st.spinner("Processing predictions..."):
                    # Load the saved pipeline
                    trained_pipeline = joblib.load(f"saved_models/{chosen_classifier}.joblib")

                    # Score every record in the file
                    outcome_labels = trained_pipeline.predict(bulk_records)
                    confidence_matrix = trained_pipeline.predict_proba(bulk_records)

                    # Attach results to the records
                    bulk_records['prediction'] = outcome_labels
                    bulk_records['subscription_probability'] = confidence_matrix[:, 1]

                    # Display results
                    st.success(f"✅ Predictions complete for {len(bulk_records)} clients")

                    # Summary
                    col1, col2, col3 = st.columns(3)

                    subscriber_tally = sum(outcome_labels == 'yes')
                    decliner_tally = sum(outcome_labels == 'no')

                    with col1:
                        st.metric("Total Clients", len(bulk_records))

                    with col2:
                        st.metric("Likely Subscribers", subscriber_tally,
                                 f"{100*subscriber_tally/len(bulk_records):.1f}%")

                    with col3:
                        st.metric("Unlikely Subscribers", decliner_tally,
                                 f"{100*decliner_tally/len(bulk_records):.1f}%")

                    # Show detailed results
                    st.markdown("### 📋 Detailed Results")
                    st.dataframe(
                        bulk_records[['age', 'job', 'balance', 'prediction', 'subscription_probability']],
                        use_container_width=True
                    )

                    # Download button
                    export_payload = bulk_records.to_csv(index=False)
                    st.download_button(
                        label="📥 Download Predictions (CSV)",
                        data=export_payload,
                        file_name="batch_predictions.csv",
                        mime="text/csv"
                    )

                    # ---- Model evaluation on the labelled test set ----
                    if 'y' in bulk_records.columns:
                        from sklearn.metrics import (
                            accuracy_score, precision_score, recall_score,
                            f1_score, confusion_matrix, classification_report
                        )

                        truth_series = bulk_records['y'].replace({0: 'no', 1: 'yes'}).astype(str)

                        st.markdown("---")
                        st.markdown("### 📏 Evaluation on Test Data")

                        eval_col1, eval_col2, eval_col3, eval_col4 = st.columns(4)
                        with eval_col1:
                            st.metric("Accuracy", f"{accuracy_score(truth_series, outcome_labels):.4f}")
                        with eval_col2:
                            st.metric("Precision", f"{precision_score(truth_series, outcome_labels, pos_label='yes', zero_division=0):.4f}")
                        with eval_col3:
                            st.metric("Recall", f"{recall_score(truth_series, outcome_labels, pos_label='yes', zero_division=0):.4f}")
                        with eval_col4:
                            st.metric("F1 Score", f"{f1_score(truth_series, outcome_labels, pos_label='yes', zero_division=0):.4f}")

                        st.markdown("---")
                        st.markdown("### 🔢 Confusion Matrix & Classification Report")
                        matrix_col, report_col = st.columns(2)

                        with matrix_col:
                            st.markdown("**Confusion Matrix**")
                            conf_matrix = confusion_matrix(truth_series, outcome_labels, labels=['no', 'yes'])
                            matrix_fig, matrix_ax = plt.subplots(figsize=(5.5, 4.5))
                            matrix_img = matrix_ax.imshow(conf_matrix, interpolation='nearest', cmap=plt.cm.Greens)
                            matrix_fig.colorbar(matrix_img, ax=matrix_ax)
                            class_names = ['No', 'Yes']
                            tick_positions = np.arange(len(class_names))
                            matrix_ax.set_xticks(tick_positions)
                            matrix_ax.set_xticklabels(class_names)
                            matrix_ax.set_yticks(tick_positions)
                            matrix_ax.set_yticklabels(class_names)
                            intensity_cutoff = conf_matrix.max() / 2.
                            for row_idx in range(conf_matrix.shape[0]):
                                for col_idx in range(conf_matrix.shape[1]):
                                    matrix_ax.text(
                                        col_idx, row_idx, format(conf_matrix[row_idx, col_idx], 'd'),
                                        ha="center", va="center",
                                        color="white" if conf_matrix[row_idx, col_idx] > intensity_cutoff else "black"
                                    )
                            matrix_ax.set_ylabel('True Label')
                            matrix_ax.set_xlabel('Predicted Label')
                            matrix_fig.tight_layout()
                            st.pyplot(matrix_fig)

                        with report_col:
                            st.markdown("**Classification Report**")
                            report_payload = classification_report(
                                truth_series, outcome_labels,
                                labels=['no', 'yes'], target_names=['No', 'Yes'],
                                output_dict=True, zero_division=0
                            )
                            report_frame = pd.DataFrame(report_payload).transpose().round(4)
                            st.dataframe(report_frame, use_container_width=True)
                    else:
                        st.info("ℹ️ No 'y' label column found in the uploaded file - skipping confusion matrix and classification report.")

            except Exception as e:
                st.error(f"❌ Error: {str(e)}")

# ============================================================================
# TAB 3: MODEL COMPARISON
# ============================================================================
with tab_leaderboard:
    st.markdown("## 📊 Model Performance Comparison")

    if performance_stats:
        # Create comparison table
        stats_table = pd.DataFrame(performance_stats).T

        st.dataframe(stats_table, use_container_width=True)

        # Best model identification
        st.markdown("---")
        st.markdown("### 🏆 Best Performing Models")

        top_accuracy_model = stats_table['Accuracy'].idxmax()
        top_auc_model = stats_table['AUC'].idxmax()
        top_f1_model = stats_table['F1'].idxmax()

        col1, col2, col3 = st.columns(3)

        with col1:
            st.success(f"""
            **Best Accuracy**
            - Model: {top_accuracy_model}
            - Score: {stats_table.loc[top_accuracy_model, 'Accuracy']:.4f}
            """)

        with col2:
            st.success(f"""
            **Best AUC**
            - Model: {top_auc_model}
            - Score: {stats_table.loc[top_auc_model, 'AUC']:.4f}
            """)

        with col3:
            st.success(f"""
            **Best F1 Score**
            - Model: {top_f1_model}
            - Score: {stats_table.loc[top_f1_model, 'F1']:.4f}
            """)
    else:
        st.warning("⚠️ No metrics data available. Please train models first.")
