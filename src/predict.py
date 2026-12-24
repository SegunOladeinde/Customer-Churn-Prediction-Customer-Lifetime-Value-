"""
Prediction Module - Making Churn Guesses for New Customers

This is like a fortune teller's crystal ball, but powered by math and data!
When someone types in a new customer's information, this module wakes up our
trained AI models and asks them: "Will this person leave?"

Think of it like: You show a photo to 3 different teachers and ask "Will this
student pass?" Each teacher gives their opinion, and we average their answers.
"""

import pandas as pd
import joblib
import json
import os
import logging
from train_models import create_interaction_features

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, 'models')
ENCODING_PATH = os.path.join(BASE_DIR, 'data', 'processed', 'encoding_mapping.json')

# Dataset medians used by data_prep.py for the high_charges_low_services flag.
# A single customer has no median, so the training-time values are fixed here.
MEDIAN_MONTHLY_CHARGES = 70.35
MEDIAN_SERVICES_COUNT = 3

SERVICE_COLUMNS = [
    'PhoneService', 'MultipleLines', 'OnlineSecurity', 'OnlineBackup',
    'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies'
]


def load_models():
    """
    Opens the saved AI brains we trained earlier so they're ready to make guesses.
    
    Like waking up a sleeping robot - we load all 3 AI models (Logistic Regression,
    Random Forest, XGBoost) plus the "scaler" that helps them understand numbers correctly.
    
    What you get back: All 3 trained AI models + the number-helper tool (scaler)
    """
    try:
        lr_model = joblib.load(os.path.join(MODELS_DIR, 'logistic_regression.pkl'))
        rf_model = joblib.load(os.path.join(MODELS_DIR, 'random_forest.pkl'))
        xgb_model = joblib.load(os.path.join(MODELS_DIR, 'xgboost.pkl'))
        scaler = joblib.load(os.path.join(MODELS_DIR, 'scaler.pkl'))
        
        logging.info("✅ Models loaded successfully")
        return lr_model, rf_model, xgb_model, scaler
    except FileNotFoundError as e:
        logging.error(f"Model file not found: {e}. Please train models first using: python src/train_models.py")
        raise
    except Exception as e:
        logging.error(f"Error loading models: {e}")
        raise


def prepare_input_data(customer_data, feature_names=None):
    """
    Transforms a single customer's info into the exact format our AI expects.
    
    Repeats every step the training data went through: the features and flags from
    data_prep.py, the saved label encoding, then the interactions from train_models.py.
    
    What you give it: A dictionary of plain labels, e.g. {'Contract': 'One year', ...}.
    SeniorCitizen is 0/1; tenure and MonthlyCharges are numbers.
    What you get back: A one-row table with all 62 features, in the order the models expect
    """
    c = customer_data
    with open(ENCODING_PATH, 'r') as f:
        encoding = json.load(f)
    
    month_to_month = c['Contract'] == 'Month-to-month'
    fiber = c['InternetService'] == 'Fiber optic'
    services_count = sum(c[col] == 'Yes' for col in SERVICE_COLUMNS)
    tenure_bucket = pd.cut(
        [c['tenure']], bins=[-1, 6, 12, 24, 100], labels=['0-6m', '6-12m', '12-24m', '24m+']
    )[0]
    
    row = {
        'SeniorCitizen': c['SeniorCitizen'],
        'tenure': c['tenure'],
        'MonthlyCharges': c['MonthlyCharges'],
        'tenure_bucket': encoding['tenure_bucket'][tenure_bucket],
        'services_count': services_count,
        # Features and flags created in data_prep.py
        'internet_no_support': int(c['InternetService'] != 'No' and c['TechSupport'] == 'No'),
        'senior_fiber_optic': int(c['SeniorCitizen'] == 1 and fiber),
        'month_to_month_short_tenure': int(month_to_month and c['tenure'] <= 12),
        'high_charges_low_services': int(
            c['MonthlyCharges'] > MEDIAN_MONTHLY_CHARGES and services_count <= MEDIAN_SERVICES_COUNT
        ),
        'fiber_no_security': int(fiber and c['OnlineSecurity'] == 'No'),
        'electronic_check_monthly': int(c['PaymentMethod'] == 'Electronic check' and month_to_month),
        'no_phone_multiple_lines': int(c['PhoneService'] == 'No' and c['MultipleLines'] == 'Yes'),
        'family_stability': int(c['Partner'] == 'Yes' and c['Dependents'] == 'Yes'),
        'no_support_services': int(c['TechSupport'] == 'No' and c['OnlineSecurity'] == 'No'),
        'tenure_charges_product': c['tenure'] * c['MonthlyCharges'],
        'contract_services_ratio': encoding['Contract'][c['Contract']] * services_count,
    }
    for col, codes in encoding.items():
        if col not in ('Churn', 'tenure_bucket'):
            row[col] = codes[c[col]]
    
    features = create_interaction_features(pd.DataFrame([row]))
    
    if feature_names is None:
        feature_names = joblib.load(os.path.join(MODELS_DIR, 'scaler.pkl')).feature_names_in_
    # Plain indexing on purpose: a missing feature must fail loudly, not become 0
    return features[list(feature_names)]


def predict_churn(customer_data):
    """
    Asks our 3 AI models: "Will this customer leave?"
    Like polling 3 expert teachers for their opinion, then averaging their answers.
    The final score tells us if the customer is HIGH risk (70%+), MEDIUM risk (40-70%), or LOW risk (below 40%).
    
    What you give it: Customer details in a dictionary (age, services, payment info, etc.)
    What you get back: A report card with all 3 AI opinions + average risk score + risk level (HIGH/MEDIUM/LOW)
    """
    try:
        # Load models
        lr_model, rf_model, xgb_model, scaler = load_models()
        
        # Prepare input data
        input_df_enhanced = prepare_input_data(customer_data, scaler.feature_names_in_)
        
        # Make predictions
        # Logistic Regression uses scaled features
        X_scaled = pd.DataFrame(scaler.transform(input_df_enhanced), columns=input_df_enhanced.columns)
        lr_proba = lr_model.predict_proba(X_scaled)[0, 1]
        
        # Random Forest and XGBoost use unscaled features
        rf_proba = rf_model.predict_proba(input_df_enhanced)[0, 1]
        xgb_proba = xgb_model.predict_proba(input_df_enhanced)[0, 1]
        
        # Ensemble prediction (average)
        ensemble_proba = (lr_proba + rf_proba + xgb_proba) / 3
    except ValueError as e:
        logging.error(f"Data validation error in prediction: {e}")
        raise
    except AttributeError as e:
        logging.error(f"Model attribute error: {e}. Models may be incompatible.")
        raise
    except Exception as e:
        logging.error(f"Prediction failed: {e}")
        raise
    
    # Determine risk level
    if ensemble_proba >= 0.7:
        risk_level = 'HIGH'
    elif ensemble_proba >= 0.4:
        risk_level = 'MEDIUM'
    else:
        risk_level = 'LOW'
    
    return {
        'lr_proba': lr_proba,
        'rf_proba': rf_proba,
        'xgb_proba': xgb_proba,
        'ensemble_proba': ensemble_proba,
        'risk_level': risk_level
    }


def calculate_clv(monthly_charges, expected_tenure_months=24):
    """
    Calculates how much money a customer is worth over their lifetime.
    Like estimating total allowance: if you get $50/month and stay for 24 months, you're worth $1,200!
    
    What you give it: Monthly bill amount (like $70.50) and how long they'll stay (default is 24 months)
    What you get back: Total dollar value (example: $70.50 × 24 = $1,692)
    """
    return monthly_charges * expected_tenure_months


if __name__ == "__main__":
    # Example usage
    print("=" * 60)
    print("CUSTOMER CHURN PREDICTION - EXAMPLE")
    print("=" * 60)
    
    # High-risk customer example
    high_risk_customer = {
        'gender': 'Male',
        'SeniorCitizen': 1,
        'Partner': 'No',
        'Dependents': 'No',
        'tenure': 1,
        'PhoneService': 'Yes',
        'MultipleLines': 'No',
        'InternetService': 'Fiber optic',
        'OnlineSecurity': 'No',
        'OnlineBackup': 'No',
        'DeviceProtection': 'No',
        'TechSupport': 'No',
        'StreamingTV': 'No',
        'StreamingMovies': 'No',
        'Contract': 'Month-to-month',
        'PaperlessBilling': 'Yes',
        'PaymentMethod': 'Electronic check',
        'MonthlyCharges': 85.0,
    }
    
    print("\nHigh-Risk Customer Profile:")
    print(f"  Senior Citizen, New Customer (1 month)")
    print(f"  Fiber Optic, No Support Services")
    print(f"  Month-to-month Contract, Electronic Check Payment")
    print(f"  Monthly Charges: ${high_risk_customer['MonthlyCharges']:.2f}")
    
    # Make prediction
    result = predict_churn(high_risk_customer)
    
    print(f"\nPrediction Results:")
    print(f"  Logistic Regression: {result['lr_proba']*100:.1f}%")
    print(f"  Random Forest: {result['rf_proba']*100:.1f}%")
    print(f"  XGBoost: {result['xgb_proba']*100:.1f}%")
    print(f"  Ensemble (Average): {result['ensemble_proba']*100:.1f}%")
    print(f"  Risk Level: {result['risk_level']}")
    
    # Calculate CLV
    clv = calculate_clv(high_risk_customer['MonthlyCharges'])
    print(f"  Estimated CLV (24 months): ${clv:,.2f}")
    
    print("\n" + "=" * 60)
    print("✅ Prediction completed successfully!")
    print("=" * 60)
