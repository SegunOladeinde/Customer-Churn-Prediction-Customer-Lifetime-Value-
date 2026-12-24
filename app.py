"""
ChurnGuard AI - Customer Churn Prediction Dashboard
Version: 2.0.1 - December 2025

This is the pretty website where users can:
- Type in customer information and get a prediction: "Will they leave?"
- See how smart our AI models are (like looking at report cards)
- Explore which customers are worth the most money

Think of it like a crystal ball for businesses - but powered by math and AI!
"""

import streamlit as st
import pandas as pd
import json
import sys
import pickle
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent / 'src'))

# Shared with the command-line predictor so inputs match the training pipeline
from predict import prepare_input_data

# Handle imports with fallbacks for Streamlit Cloud
try:
    import joblib
except ImportError:
    joblib = pickle

# Handle optional imports with fallbacks
try:
    import shap
except ImportError:
    shap = None

# --- 1. SETUP AND CONFIGURATION ---

# Set page config for a modern, responsive layout
st.set_page_config(
    page_title="ChurnGuard AI | Predict & Retain",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="collapsed",  # Mobile-first: starts closed, easily opened with tap
    menu_items={
        'Get Help': 'https://github.com/SegunOladeinde/customer-churn-prediction-customer-lifetime-value-',
        'Report a bug': 'https://github.com/SegunOladeinde/customer-churn-prediction-customer-lifetime-value-/issues',
        'About': """
        # ChurnGuard AI 🎯
        **Customer Churn Prediction & CLV Analysis**
        
        A machine learning demo that predicts customer churn and estimates customer lifetime value.
        
        Built with ❤️ by Segun Oladeinde
        """
    }
)

# Define key directory paths
BASE_DIR = Path(__file__).parent
MODELS_DIR = BASE_DIR / 'models'
DATA_DIR = BASE_DIR / 'data' / 'processed'
FIGURES_DIR = BASE_DIR / 'figures'
ASSETS_DIR = BASE_DIR / 'assets'

# --- 2. UI/UX ENHANCEMENTS ---

def load_css(file_path):
    """
    Loads our pretty design colors and fonts to make the website look professional.
    Like putting on makeup and nice clothes before going out!
    """
    try:
        with open(file_path) as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
    except FileNotFoundError:
        st.warning(f"CSS file not found at {file_path}. Using default styles.")

def add_mobile_viewport_meta():
    """
    Tells mobile phones: "Hey, display this website nicely on small screens!"
    Like telling a TV to switch to widescreen mode.
    """
    st.markdown("""
        <meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=5.0, user-scalable=yes">
    """, unsafe_allow_html=True)

# Inject the custom CSS
load_css(ASSETS_DIR / 'style.css')
add_mobile_viewport_meta()

# --- 3. HELPER FUNCTIONS (DATA & MODEL LOADING) ---

@st.cache_resource
def load_models():
    """
    Opens the saved AI brain files so they're ready to make predictions.
    Like waking up 3 sleeping robots who studied customer data all night!
    Caches them so we don't have to reload every time (saves time).
    """
    try:
        # Use Path objects for better cross-platform compatibility
        lr_path = MODELS_DIR / 'logistic_regression.pkl'
        rf_path = MODELS_DIR / 'random_forest.pkl'
        xgb_path = MODELS_DIR / 'xgboost.pkl'
        scaler_path = MODELS_DIR / 'scaler.pkl'
        
        # Validate all model files exist before loading
        missing_files = []
        for name, path in [('Logistic Regression', lr_path), ('Random Forest', rf_path), 
                          ('XGBoost', xgb_path), ('Scaler', scaler_path)]:
            if not path.exists():
                missing_files.append(name)
        
        if missing_files:
            st.error(f"🚨 Missing model files: {', '.join(missing_files)}. Please train models first using: python src/train_models.py")
            return None, None, None, None, None, None
        
        # Load models using explicit file opening with error handling
        with open(lr_path, 'rb') as f:
            lr_model = joblib.load(f)
        with open(rf_path, 'rb') as f:
            rf_model = joblib.load(f)
        with open(xgb_path, 'rb') as f:
            xgb_model = joblib.load(f)
        with open(scaler_path, 'rb') as f:
            scaler = joblib.load(f)
        
        # Create SHAP explainers once and cache them
        rf_explainer = None
        xgb_explainer = None
        if shap is not None:
            try:
                rf_explainer = shap.TreeExplainer(rf_model)
                xgb_explainer = shap.TreeExplainer(xgb_model)
            except Exception as e:
                # SHAP explainers are optional, continue without them
                st.warning(f"⚠️ SHAP explainers unavailable: {str(e)[:100]}")
        
        return lr_model, rf_model, xgb_model, scaler, rf_explainer, xgb_explainer
    except FileNotFoundError as e:
        st.error(f"🚨 Model file not found: {e}. Please ensure models are trained and saved.")
        return None, None, None, None, None, None
    except (EOFError, pickle.UnpicklingError) as e:
        st.error(f"🚨 Corrupted model file: {e}. Please retrain models.")
        return None, None, None, None, None, None
    except Exception as e:
        st.error(f"🚨 Unexpected error loading models: {str(e)[:200]}")
        return None, None, None, None, None, None

@st.cache_data
def load_supporting_data():
    """
    Loads extra helpful files: translation dictionaries, test data, and report cards.
    Like a teacher gathering answer keys and old test results before class starts!
    """
    try:
        # Use Path objects consistently
        encoding_path = DATA_DIR / 'encoding_mapping.json'
        test_path = DATA_DIR / 'test.csv'
        model_comp_path = MODELS_DIR / 'model_comparison.csv'
        feature_comp_path = MODELS_DIR / 'feature_importance_comparison.csv'
        
        # Validate files exist
        missing_files = []
        for name, path in [('Encoding mapping', encoding_path), ('Test data', test_path),
                          ('Model comparison', model_comp_path), ('Feature importance', feature_comp_path)]:
            if not path.exists():
                missing_files.append(name)
        
        if missing_files:
            st.error(f"🚨 Missing files: {', '.join(missing_files)}. Please run: python src/data_prep.py && python src/train_models.py")
            return None, None, None, None
        
        # Load files with individual error handling
        with open(encoding_path, 'r') as f:
            encoding_mapping = json.load(f)
        
        test_data = pd.read_csv(test_path)
        model_comparison = pd.read_csv(model_comp_path)
        feature_comp = pd.read_csv(feature_comp_path)
        
        return encoding_mapping, test_data, model_comparison, feature_comp
    except FileNotFoundError as e:
        st.error(f"🚨 Data file not found: {e}")
        return None, None, None, None
    except json.JSONDecodeError as e:
        st.error(f"🚨 Invalid JSON format in encoding_mapping.json: {e}")
        return None, None, None, None
    except pd.errors.EmptyDataError as e:
        st.error(f"🚨 Empty data file: {e}")
        return None, None, None, None
    except Exception as e:
        st.error(f"🚨 Error loading data: {str(e)[:200]}")
        return None, None, None, None

def calculate_clv_estimate(monthly_charges, expected_tenure_months=24):
    """
    Quickly calculates how much money a customer is worth over 2 years.
    Like saying: "If they pay $50/month for 24 months = $1,200 total value!"
    """
    return monthly_charges * expected_tenure_months

def get_responsive_columns(num_columns, mobile_stack=True):
    """
    Creates smart webpage columns that rearrange on phones vs computers.
    
    Like furniture that automatically adjusts - on a big screen (desktop), things sit side-by-side.
    On a small screen (phone), they stack vertically so you can read them better!
    
    What you give it: Number of columns you want (like 3)
    What you get back: Smart columns that adapt to screen size
    """
    # Note: Streamlit doesn't have built-in viewport detection
    # This creates a layout that CSS will handle responsively
    return st.columns(num_columns)

def get_feature_explanation(feature_name, feature_value, shap_value, customer):
    """
    Translates one SHAP value into a plain English sentence.
    
    Uses the customer's own answers (e.g. "Contract: Two year"), so the sentence
    is true whichever option was selected.
    """
    impact = "increases" if shap_value > 0 else "decreases"
    
    labels = {
        'tenure': "Tenure (months)",
        'MonthlyCharges': "Monthly charges ($)",
        'InternetService': "Internet service",
        'OnlineSecurity': "Online security",
        'TechSupport': "Tech support",
        'PaymentMethod': "Payment method",
        'contract_tenure_ratio': "Contract length combined with tenure",
        'contract_services_ratio': "Contract length combined with number of services",
        'tenure_charges_ratio': "Tenure relative to monthly charges",
        'tenure_log': "Tenure (log scale)",
        'tenure_squared': "Tenure (squared)",
        'charges_log': "Monthly charges (log scale)",
        'charges_squared': "Monthly charges (squared)",
        'tenure_charges_interaction': "Tenure × monthly charges",
        'tenure_charges_product': "Tenure × monthly charges",
        'month_to_month_short_tenure': "Month-to-month contract within the first year",
        'electronic_check_monthly': "Electronic check on a month-to-month contract",
        'electronic_check_flag': "Paying by electronic check",
        'fiber_no_security': "Fiber optic without online security",
        'fiber_no_support': "Fiber optic without tech support",
        'no_support_services': "Neither online security nor tech support",
        'internet_no_support': "Internet without tech support",
    }
    label = labels.get(feature_name, feature_name.replace('_', ' '))
    
    if feature_name in customer:
        shown = customer[feature_name]
    elif feature_name in FLAG_FEATURES:
        shown = "Yes" if feature_value else "No"
    else:
        shown = f"{feature_value:,.2f}"
    return f"**{label}: {shown}** {impact} the predicted churn risk."

# 0/1 features that read better as Yes/No
FLAG_FEATURES = {
    'month_to_month_short_tenure', 'electronic_check_monthly', 'electronic_check_flag',
    'fiber_no_security', 'fiber_no_support', 'no_support_services', 'internet_no_support',
    'expensive_no_support', 'established', 'very_new', 'early_exit_window', 'auto_payment_flag',
    'monthly_short_tenure', 'monthly_new_customer', 'payment_service_risk', 'family_stability',
    'isolated_customer', 'isolated_no_support', 'risky_payment_high_charge',
}

# --- 4. LOAD RESOURCES ---

# Load all models and data at the start
lr_model, rf_model, xgb_model, scaler, rf_explainer, xgb_explainer = load_models()
encoding_mapping, test_data, model_comparison, feature_comp = load_supporting_data()

# --- 5. SIDEBAR ---

with st.sidebar:
    # Main title — centered, bold, larger, and clearer
    st.markdown(
        "<h1 style='text-align: center; font-weight: 900; font-size: 28px;'>🎯 Churn Prediction & CLV Insights</h1>", 
        unsafe_allow_html=True
    )
    
    # Developer name - centered
    st.markdown(
        "<h3 style='text-align: center;'>Developed by Segun Oladeinde</h3>",
        unsafe_allow_html=True
    )
    
    # Centered professional title
    st.markdown(
        "<p style='text-align: center; font-weight: bold; color: #000000;'>Data Scientist & ML Engineer</p>",
        unsafe_allow_html=True
    )
    
    # Add social links with icons
    st.markdown(
        """
        <div style="display: flex; justify-content: center; align-items: center; gap: 20px; margin-top: 10px;">
            <a href="https://github.com/SegunOladeinde" target="_blank" style="text-decoration: none;" title="GitHub Profile">
                <svg width="32" height="32" viewBox="0 0 24 24" fill="#000000">
                    <path d="M12 0c-6.626 0-12 5.373-12 12 0 5.302 3.438 9.8 8.207 11.387.599.111.793-.261.793-.577v-2.234c-3.338.726-4.033-1.416-4.033-1.416-.546-1.387-1.333-1.756-1.333-1.756-1.089-.745.083-.729.083-.729 1.205.084 1.839 1.237 1.839 1.237 1.07 1.834 2.807 1.304 3.492.997.107-.775.418-1.305.762-1.604-2.665-.305-5.467-1.334-5.467-5.931 0-1.311.469-2.381 1.236-3.221-.124-.303-.535-1.524.117-3.176 0 0 1.008-.322 3.301 1.23.957-.266 1.983-.399 3.003-.404 1.02.005 2.047.138 3.006.404 2.291-1.552 3.297-1.23 3.297-1.23.653 1.653.242 2.874.118 3.176.77.84 1.235 1.911 1.235 3.221 0 4.609-2.807 5.624-5.479 5.921.43.372.823 1.102.823 2.222v3.293c0 .319.192.694.801.576 4.765-1.589 8.199-6.086 8.199-11.386 0-6.627-5.373-12-12-12z"/>
                </svg>
            </a>
            <a href="https://www.linkedin.com/in/segun-oladeinde/" target="_blank" style="text-decoration: none;" title="LinkedIn Profile">
                <svg width="32" height="32" viewBox="0 0 24 24" fill="#0A66C2">
                    <path d="M20.447 20.452h-3.554v-5.569c0-1.328-.027-3.037-1.852-3.037-1.853 0-2.136 1.445-2.136 2.939v5.667H9.351V9h3.414v1.561h.046c.477-.9 1.637-1.85 3.37-1.85 3.601 0 4.267 2.37 4.267 5.455v6.286zM5.337 7.433c-1.144 0-2.063-.926-2.063-2.065 0-1.138.92-2.063 2.063-2.063 1.14 0 2.064.925 2.064 2.063 0 1.139-.925 2.065-2.064 2.065zm1.782 13.019H3.555V9h3.564v11.452zM22.225 0H1.771C.792 0 0 .774 0 1.729v20.542C0 23.227.792 24 1.771 24h20.451C23.2 24 24 23.227 24 22.271V1.729C24 .774 23.2 0 22.222 0h.003z"/>
                </svg>
            </a>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("---")
    
   
    
    

    st.markdown("---")
    
    if test_data is not None:
        st.header("📊 Key Metrics")
        st.metric("Total Customers in Test Set", f"{len(test_data):,}")
        st.metric("Overall Churn Rate", f"{test_data['Churn'].mean()*100:.1f}%")
        st.metric("Average CLV", f"${test_data['CLV'].mean():,.2f}")
    
    st.markdown("---")
    st.header("⚙️ Model Info")
    if model_comparison is not None:
        best_auc_model = model_comparison.loc[model_comparison['AUC-ROC'].idxmax()]
        st.markdown(f"**Best Model (AUC):** `{best_auc_model['Model']}`")
        st.markdown(f"**AUC-ROC:** `{best_auc_model['AUC-ROC']:.1%}`")
        st.markdown(f"**Recall:** `{best_auc_model['Recall']:.1%}`")
    
    st.markdown("---")
    st.info("A portfolio project built on the public IBM Telco Customer Churn dataset.")

# --- 6. MAIN APPLICATION ---

st.title("Customer Churn & Lifetime Value Dashboard")
st.markdown("Enter customer details to get a real-time churn prediction, or explore model performance and CLV analytics.")

if lr_model is None or test_data is None:
    st.error("Application cannot start because essential model or data files are missing. Please check the logs.")
else:
    # Create tabs for a clean, organized interface
    tab1, tab2, tab3 = st.tabs(["🎯 Predict Churn", "📊 Model Performance", "💰 CLV Analysis"])

    # ============================================================
    # TAB 1: PREDICT CHURN
    # ============================================================
    with tab1:
        st.markdown(
            """
            <h2 style='display: flex; align-items: center; gap: 10px;'>
                <svg width="32" height="32" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                    <path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2"></path>
                    <circle cx="12" cy="7" r="4"></circle>
                </svg>
                Customer Profile
            </h2>
            """,
            unsafe_allow_html=True
        )
        
        # Use containers for better visual grouping of input fields
        with st.container(border=True):
            col1, col2, col3 = st.columns(3)
            with col1:
                st.subheader("Demographics")
                gender = st.selectbox("Gender", ["Female", "Male"])
                senior_citizen = st.selectbox("Senior Citizen", ["No", "Yes"])
                partner = st.selectbox("Has Partner", ["No", "Yes"])
                dependents = st.selectbox("Has Dependents", ["No", "Yes"])
            
            with col2:
                st.subheader("Account Details")
                tenure = st.slider("Tenure (months)", 0, 72, 12)
                contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
                paperless_billing = st.selectbox("Paperless Billing", ["No", "Yes"])
                payment_method = st.selectbox("Payment Method", 
                                             ["Electronic check", "Mailed check", 
                                              "Bank transfer (automatic)", "Credit card (automatic)"])
                monthly_charges = st.number_input("Monthly Charges ($)", 18.0, 120.0, 70.0, 0.5)

            with col3:
                st.subheader("Subscribed Services")
                phone_service = st.selectbox("Phone Service", ["No", "Yes"])
                if phone_service == "Yes":
                    multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes"])
                else:
                    multiple_lines = "No phone service"
                internet_service = st.selectbox("Internet Service", ["No", "DSL", "Fiber optic"])
                
                # Conditional inputs for internet-related services
                if internet_service != "No":
                    online_security = st.selectbox("Online Security", ["No", "Yes"])
                    online_backup = st.selectbox("Online Backup", ["No", "Yes"])
                    device_protection = st.selectbox("Device Protection", ["No", "Yes"])
                    tech_support = st.selectbox("Tech Support", ["No", "Yes"])
                    streaming_tv = st.selectbox("Streaming TV", ["No", "Yes"])
                    streaming_movies = st.selectbox("Streaming Movies", ["No", "Yes"])
                else:
                    # Set to "No internet service" if no internet
                    online_security, online_backup, device_protection, tech_support, streaming_tv, streaming_movies = ["No internet service"] * 6

        # Centralized prediction button
        st.markdown("<br>", unsafe_allow_html=True)
        if st.button(" Predict Churn Risk", type="primary", use_container_width=True):
            
            # Input validation
            if tenure < 0 or tenure > 100:
                st.error("⚠️ Invalid tenure value. Please enter a value between 0 and 100 months.")
                st.stop()
            
            if monthly_charges < 0 or monthly_charges > 200:
                st.error("⚠️ Invalid monthly charges. Please enter a value between $0 and $200.")
                st.stop()
            
            # --- Data Preparation for Prediction ---
            customer = {
                'gender': gender,
                'SeniorCitizen': 1 if senior_citizen == "Yes" else 0,
                'Partner': partner,
                'Dependents': dependents,
                'tenure': tenure,
                'PhoneService': phone_service,
                'MultipleLines': multiple_lines,
                'InternetService': internet_service,
                'OnlineSecurity': online_security,
                'OnlineBackup': online_backup,
                'DeviceProtection': device_protection,
                'TechSupport': tech_support,
                'StreamingTV': streaming_tv,
                'StreamingMovies': streaming_movies,
                'Contract': contract,
                'PaperlessBilling': paperless_billing,
                'PaymentMethod': payment_method,
                'MonthlyCharges': monthly_charges,
            }
            
            try:
                input_df_enhanced = prepare_input_data(customer, scaler.feature_names_in_)
                
                # --- Model Prediction ---
                X_scaled = pd.DataFrame(scaler.transform(input_df_enhanced), columns=input_df_enhanced.columns)
                lr_proba = lr_model.predict_proba(X_scaled)[0, 1]
                rf_proba = rf_model.predict_proba(input_df_enhanced)[0, 1]
                xgb_proba = xgb_model.predict_proba(input_df_enhanced)[0, 1]
                ensemble_proba = (lr_proba + rf_proba + xgb_proba) / 3
                clv_estimate = calculate_clv_estimate(monthly_charges)
            except ValueError as e:
                st.error(f"🚨 Data validation error: {str(e)[:100]}")
                st.stop()
            except AttributeError as e:
                st.error(f"🚨 Feature mismatch error. Models may need retraining: {str(e)[:100]}")
                st.stop()
            except Exception as e:
                st.error(f"🚨 Prediction error: {str(e)[:200]}")
                st.stop()
            
            # --- Display Prediction Results (Modernized UI) ---
            st.markdown("---")
            st.header("🎯 Prediction Outcome")
            
            result_col1, result_col2 = st.columns(2)
            
            with result_col1:
                with st.container(border=True):
                    st.metric("Ensemble Churn Probability", f"{ensemble_proba*100:.1f}%")
                    
                    if ensemble_proba >= 0.7:
                        risk_level, risk_color = "HIGH RISK", "error"
                    elif ensemble_proba >= 0.4:
                        risk_level, risk_color = "MEDIUM RISK", "warning"
                    else:
                        risk_level, risk_color = "LOW RISK", "success"
                    
                    st.markdown(f"**Risk Level:** <span class='{risk_color}-text'>{risk_level}</span>", unsafe_allow_html=True)

            with result_col2:
                with st.container(border=True):
                    st.metric("💰 Estimated CLV (24 months)", f"${clv_estimate:,.2f}")
                    st.markdown("**How it is calculated:** monthly charges × 24 months, assuming the customer stays.")

            with st.expander("Show Individual Model Predictions", expanded=False):
                p_col1, p_col2, p_col3 = st.columns(3)
                p_col1.metric("Logistic Regression", f"{lr_proba*100:.1f}%")
                p_col2.metric("Random Forest", f"{rf_proba*100:.1f}%")
                p_col3.metric("XGBoost", f"{xgb_proba*100:.1f}%")

            # --- SHAP Explanation & Recommendation (Modernized UI) ---
            st.markdown("---")
            st.header("🧠 Why This Prediction?")
            
            shap_col1, shap_col2 = st.columns([1, 1])
            
            with shap_col1:
                with st.container(border=True):
                    st.subheader("Top Factors Influencing Churn")
                    try:
                        shap_values = rf_explainer.shap_values(input_df_enhanced)
                        shap_values_pos = shap_values[1][0] if isinstance(shap_values, list) else shap_values[0]
                        
                        shap_df = pd.DataFrame({
                            'feature': input_df_enhanced.columns,
                            'value': input_df_enhanced.iloc[0].values,
                            'shap_value': shap_values_pos
                        }).assign(abs_shap=lambda x: abs(x.shap_value)).sort_values('abs_shap', ascending=False).head(7)
                        
                        for _, row in shap_df.iterrows():
                            icon = "🔴" if row['shap_value'] > 0 else "🟢"
                            explanation = get_feature_explanation(row['feature'], row['value'], row['shap_value'], customer)
                            st.markdown(f"{icon} {explanation}")
                    except Exception:
                        st.info("SHAP explanations are currently unavailable. The prediction itself is not affected.")

            with shap_col2:
                with st.container(border=True):
                    st.subheader("💡 Recommended Action")
                    if risk_level == "HIGH RISK":
                        st.error(f"**Priority: Contact Soon**  \nHigh predicted churn risk. Consider a personal retention offer. Estimated 24-month value if the customer stays: **\\${clv_estimate:,.2f}**.")
                    elif risk_level == "MEDIUM RISK":
                        st.warning("**Priority: Proactive Engagement**  \nMedium predicted churn risk. Consider a loyalty offer or personal outreach.")
                    else:
                        st.success("**Priority: Growth & Upsell**  \nLow predicted churn risk. Consider offering additional services.")

    # ============================================================
    # TAB 2: MODEL PERFORMANCE
    # ============================================================
    with tab2:
        st.header("Model Performance Deep-Dive")
        
        with st.container(border=True):
            st.subheader("📊 Comparative Metrics")
            metrics_df = model_comparison
            metric_cols = metrics_df.columns[1:]
            st.dataframe(
                metrics_df.style
                .format('{:.1%}', subset=metric_cols)
                .highlight_max(axis=0, subset=metric_cols, props='font-weight:bold;background-color:lightgreen;'),
                use_container_width=True,
                hide_index=True
            )
            
            st.caption("Measured on the validation set. On the held-out test set, AUC-ROC is 83.9% (Logistic Regression), 83.0% (Random Forest) and 83.4% (XGBoost).")
            
            st.markdown("---")
            m_col1, m_col2, m_col3 = st.columns(3)
            best_auc = metrics_df.loc[metrics_df['AUC-ROC'].idxmax()]
            best_recall = metrics_df.loc[metrics_df['Recall'].idxmax()]
            best_precision = metrics_df.loc[metrics_df['Precision'].idxmax()]
            
            m_col1.metric("🏆 Best AUC-ROC", f"{best_auc['AUC-ROC']:.1%}", delta=best_auc['Model'])
            m_col2.metric("🎯 Best Recall", f"{best_recall['Recall']:.1%}", delta=best_recall['Model'])
            m_col3.metric("🎯 Best Precision", f"{best_precision['Precision']:.1%}", delta=best_precision['Model'])

        with st.container(border=True):
            st.subheader("🔑 Feature Importance Analysis")
            st.dataframe(
                feature_comp.head(15).style.background_gradient(subset=['LR', 'RF', 'XGB', 'avg_importance'], cmap='viridis'),
                use_container_width=True
            )
            with st.expander("View Key Insights"):
                st.markdown("""
                - **Contract Type:** Ranked most important by all three models. 42.7% of month-to-month customers left, against 2.8% on two-year contracts.
                - **Tenure:** 47.4% of customers in their first year left, against 9.5% of those past four years.
                - **Core Services:** About 42% of internet customers without `OnlineSecurity` or without `TechSupport` left, against about 15% of those with them.
                
                These are patterns across all 7,043 customers, not proof of what causes churn.
                """)

        with st.container(border=True):
            st.subheader("📈 Visualizations")
            viz_col1, viz_col2 = st.columns(2)
            if (FIGURES_DIR / 'feature_importance_comparison.png').exists():
                viz_col1.image(str(FIGURES_DIR / 'feature_importance_comparison.png'), caption="Overall Feature Importance")
            if (FIGURES_DIR / 'xgboost_shap_summary.png').exists():
                viz_col2.image(str(FIGURES_DIR / 'xgboost_shap_summary.png'), caption="XGBoost SHAP Summary")

    # ============================================================
    # TAB 3: CLV ANALYSIS
    # ============================================================
    with tab3:
        st.header("Customer Lifetime Value Deep-Dive")
        test_with_clv = test_data.copy()
        
        with st.container(border=True):
            st.subheader("💰 CLV Summary Statistics")
            c_col1, c_col2, c_col3, c_col4 = st.columns(4)
            c_col1.metric("Average CLV", f"${test_with_clv['CLV'].mean():,.2f}")
            c_col2.metric("Median CLV", f"${test_with_clv['CLV'].median():,.2f}")
            c_col3.metric("Min CLV", f"${test_with_clv['CLV'].min():,.2f}")
            c_col4.metric("Max CLV", f"${test_with_clv['CLV'].max():,.2f}")

        with st.container(border=True):
            st.subheader("🎯 Churn Rate by CLV Quartile")
            test_with_clv['CLV_Quartile'] = pd.qcut(test_with_clv['CLV'], q=4, labels=['Low', 'Medium', 'High', 'Premium'])
            quartile_analysis = test_with_clv.groupby('CLV_Quartile', observed=True).agg(
                Churn_Rate=('Churn', 'mean'),
                Customer_Count=('Churn', 'count'),
                Avg_CLV=('CLV', 'mean')
            ).reset_index()
            
            st.dataframe(
                quartile_analysis.style
                .format({'Churn_Rate': '{:.1%}', 'Avg_CLV': '${:,.2f}'})
                .background_gradient(subset=['Churn_Rate'], cmap='Reds'),
                use_container_width=True
            )
            st.info("""
            **💡 Insight:** Premium customers churn far less than Low-value customers (4.8% vs 62.3%), but part of that gap comes from how CLV is calculated. 
            The formula adds 36 expected months for customers who stayed and none for those who left, so loyalty and value are partly linked by design. 
            Without those extra months the gap is smaller: 14.8% vs 44.2%. The 'High' and 'Premium' tiers hold about 84% of total estimated CLV.
            """)

        with st.container(border=True):
            st.subheader("💵 Past Revenue from Churned Customers")
            churned_customers = test_with_clv[test_with_clv['Churn'] == 1]
            total_billed = churned_customers['CLV'].sum()
            
            r_col1, r_col2 = st.columns(2)
            r_col1.metric("Estimated Total Billed Before Leaving", f"${total_billed:,.2f}",
                          delta=f"{len(churned_customers)} customers", delta_color="off")
            r_col2.metric("Average per Churned Customer", f"${churned_customers['CLV'].mean():,.2f}")
            st.caption("Monthly charges × months stayed, for test customers who left. This is money already billed, not a forecast of losses.")

        with st.container(border=True):
            st.subheader("🖼️ CLV Visualizations")
            img_col1, img_col2 = st.columns(2)
            if (FIGURES_DIR / 'clv_distribution.png').exists():
                img_col1.image(str(FIGURES_DIR / 'clv_distribution.png'), caption="CLV Distribution")
            # Assuming a plot named 'clv_quartile_analysis.png' exists
            if (FIGURES_DIR / 'clv_quartile_analysis.png').exists():
                img_col2.image(str(FIGURES_DIR / 'clv_quartile_analysis.png'), caption="Churn Rate by CLV Quartile (all 7,043 customers)")
