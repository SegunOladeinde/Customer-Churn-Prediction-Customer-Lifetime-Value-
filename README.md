# 🎯 ChurnGuard AI: Customer Churn Prediction & CLV Analysis

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://segscustomerchurnpredict.streamlit.app/)

[![Python](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)

[![License: All rights reserved](https://img.shields.io/badge/License-All%20rights%20reserved-lightgrey.svg)](LICENSE)
[![Mobile Friendly](https://img.shields.io/badge/Mobile-Responsive-brightgreen.svg)](https://segscustomerchurnpredict.streamlit.app/)

**A friendly tool that helps businesses predict which customers might quit their service and figure out which customers are most valuable to keep.**

**✨ The layout adapts to phones, tablets, and desktops.** 📱💻

**🔗 Live app: [segscustomerchurnpredict.streamlit.app](https://segscustomerchurnpredict.streamlit.app/)** (if it is asleep, click the wake-up button and wait a minute)

*Think of it like a weather forecast for customers - it estimates who might leave, but it is not always right.*

## 📋 What You'll Find in This Guide

- [🎯 What is This Project?](#-what-is-this-project)
- [✨ What Can It Do?](#-what-can-it-do)
- [🏗️ How Does It Work?](#️-how-does-it-work)
- [📁 Project Files Explained](#-project-files-explained)
- [🛠️ How to Get It Running](#️-how-to-get-it-running)
- [🚀 How to Use It](#-how-to-use-it)
- [🔧 Making Changes](#-making-changes)
- [📄 License](#-license)

## 🎯 What is This Project?

**The Big Problem**: Many companies lose money when customers stop using their service (we call this "churn"). It's like when people cancel their Netflix subscription or stop going to a gym.

**Our Solution**: We built a smart computer program that can:
1. **Guess who might quit** - Like having a friend who can tell when you're about to give up on something
2. **Figure out customer value** - Calculate how much money each customer will bring to the business over time
3. **Show why it makes these guesses** - Explain its thinking like a teacher showing work on a math problem

**Who is this for?** Business owners, managers, and anyone who wants to keep customers happy and save money.

## ✨ What Can It Do?

### 🔮 Predict Who Might Quit (Churn Prediction)
- **Uses 3 different smart programs** working together (like having 3 friends give you advice)
- **Instant answers** - Type in customer info and get a "quit risk" score right away
- **Smart clues** - Creates helpful information from basic customer data
- **Clear risk levels** - Low (below 40%), medium (40-70%) or high (70% and above)

### 💰 Customer Value Calculator (CLV Analysis)
- **Customer groups** - Sorts customers into 4 groups based on their value
- **Churn by value group** - Shows how the quit rate differs between low-value and premium customers
- **Pretty charts** - Makes graphs to help you understand the data
- **Money talk** - Shows how much customers who left had been billed

### 📊 Performance Checker
- **Score cards** - Shows how well each smart program is doing
- **Comparison charts** - Like report cards comparing different students
- **Important factors** - Shows what matters most in decisions
- **Explanation pictures** - Visual guides showing why decisions are made

### 🎨 Easy-to-Use Interface
- **Clean design** - Looks professional and is easy to read
- **Three sections** - Organized like tabs in a notebook
- **Custom styling** - Pretty colors and layouts
- **Works on different screens** - Looks good on phones, tablets, and computers

### 📱 Mobile-Responsive Design
- **Touch-friendly** - Buttons and inputs are big enough for your thumb (44px minimum!)
- **Readable text** - 16px+ font size, no zooming needed
- **Smart layout** - Columns stack vertically on phones for easy scrolling

## 🏗️ How Does It Work?

Imagine you're teaching a computer to recognize cats. You show it thousands of cat pictures, and eventually it learns what makes a cat a cat. That's basically what we did here!

```
📂 Project Files:
├── app.py                 # The main website (like the front door)
├── src/                   # Helper programs (like tools in a toolbox)
│   ├── data_prep.py       # Data cleaner and organizer
│   ├── train_models.py    # Teacher that trains the smart programs
│   ├── predict.py         # Fortune teller for new customers
│   ├── clv_analysis.py    # Money calculator
│   └── interpretability.py # Explainer (like showing your work in math)
├── data/                  # Information storage
│   └── processed/         # Test data and label encoding (raw data is not included)
├── models/                # Trained smart programs (like trained dogs)
├── figures/               # Charts and graphs (like drawings)
├── assets/                # Pretty styling (like decorations)
├── tests/                 # Checks that the app and its features work
└── requirements.txt       # Shopping list of needed tools
```

### The Journey of Data
1. **Get Data Ready** → Clean up messy info → Create smart clues → Organize everything
2. **Train Smart Programs** → Teach 3 different programs → Test them → Save the best ones
3. **Calculate Money Value** → Figure out customer worth → Group them → Make charts
4. **Create Explanations** → Show why decisions are made → Make it understandable
5. **Build Website** → Load smart programs → Make predictions → Show results

The app averages the three models' probabilities. Each model sees 62 features built from the customer's answers.

### How Good Are the Models?

| Model | Validation AUC-ROC | Validation recall | Test AUC-ROC |
|---|---|---|---|
| Logistic Regression | 0.861 | 0.826 | 0.839 |
| Random Forest | 0.856 | 0.767 | 0.830 |
| XGBoost | 0.860 | 0.826 | 0.834 |

The test set is 1,409 customers the models never saw. AUC-ROC measures ranking: 0.5 is guessing and 1.0 is perfect.

**Limits:** the models are trained to catch more leavers, which pushes the percentages up, so read them as risk scores and not exact odds. CLV is a simple estimate. The prediction tab uses monthly charges × 24 months. The CLV tab uses monthly charges × tenure, plus 36 expected months for customers who stayed. Those extra months mean value and loyalty are partly linked by design: on the test set, churn is 62.3% in the Low group and 4.8% in the Premium group, but 44.2% and 14.8% if the extra months are left out.

## 📁 Project Files Explained

### Main Helper Programs (in the `src/` folder)

#### `src/data_prep.py` - The Data Chef 🍳
This program is like a chef preparing ingredients:
- Gets customer data from the public Telco Customer Churn dataset (7,043 customers!)
- Fixes missing information (like filling in blanks)
- Creates smart clues from basic info:
  - `tenure_bucket`: Groups customers by how long they've been with us (0-6 months, 6-12 months, etc.)
  - `services_count`: Counts how many services each customer uses
  - `monthly_to_total_ratio`: Compares monthly bills to total spending (not given to the models, to avoid leaking the answer)
- Changes text answers to numbers (like changing "Yes/No" to 1/0)
- Splits data into practice and test groups (like dividing a pizza fairly)

#### `src/train_models.py` - The Teacher 👩‍🏫
This teaches three different smart programs:
- **Logistic Regression** - Simple, reliable (like a good student)
- **Random Forest** - Smart group decision maker (like a team of experts)
- **XGBoost** - Builds many small decision trees, each correcting the last
- Tests them with practice questions
- Saves the trained programs for later use

#### `src/predict.py` - The Fortune Teller 🔮
Makes predictions for new customers:
- Loads the trained smart programs
- Takes customer info and prepares it
- Asks each program "Will this customer quit?"
- Gives a percentage chance (like "70% chance they'll leave")

#### `src/clv_analysis.py` - The Money Calculator 💰
Figures out how valuable customers are:
- Calculates lifetime value using past data
- Groups customers by value (top 25%, bottom 25%, etc.)
- Makes charts showing money patterns
- Compares quit risk with customer value

#### `src/interpretability.py` - The Explainer 📚
Shows why the smart programs make certain guesses:
- Uses special tools to understand decisions
- Shows which customer details matter most
- Makes charts explaining individual predictions
- Creates summary pictures of patterns

### Important Data Files

#### `data/processed/` - Ready-to-Use Information
- `test.csv`: Held-out test data used by the app
- `encoding_mapping.json`: Translation guide for text-to-numbers
- `train.csv`, `val.csv`, `clv_insights.txt`: Created when you run the scripts; not stored in the repository

#### `models/` - Trained Smart Programs
- Three trained programs saved as files
- Tools for preparing data the same way
- Explanation helpers
- Score comparison sheets

#### `figures/` - Charts and Pictures
- Money value distribution charts
- Performance comparison graphs
- Explanation visualizations
- Feature importance pictures

## 🛠️ How to Get It Running

### What You Need First
- **Python 3.11** (the version the pinned packages are tested on)
- **pip** (a tool that installs Python helpers)

### Step-by-Step Setup

1. **Get the project files** (like downloading a game)
   ```bash
   git clone https://github.com/SegunOladeinde/customer-churn-prediction-customer-lifetime-value-.git
   cd customer-churn-prediction-customer-lifetime-value-
   ```

2. **Create a clean workspace** (like having your own room)
   ```bash
   python -m venv venv
   # On Windows, type:
   venv\Scripts\activate
   # On Mac/Linux, type:
   source venv/bin/activate
   ```

3. **Install the tools** (like gathering ingredients for cooking)
   ```bash
   pip install -r requirements.txt
   ```

4. **Start the website** (like opening a store)
   ```bash
   streamlit run app.py
   ```

The website will open in your internet browser at `http://localhost:8501`!

## 🚀 How to Use It

### The Website Interface

Our website has three main sections (like chapters in a book):

#### 1. Make Predictions 📝
- Fill out the customer information form and click **Predict Churn Risk**
- See the "quit risk" score
- Compare what each smart program thinks
- Get explanations for why they made that guess

#### 2. Check Performance 📊
- See how well each program is doing (like grades)
- Look at comparison charts
- Find out which customer details matter most
- Explore explanation pictures

#### 3. Money Analysis 💵
- See how customer values are spread out
- Check quit risk by value groups
- Get business tips and advice
- Look at customer group charts

### Using the Code Directly

To run a prediction from Python instead of the website:

```python
import sys
sys.path.insert(0, 'src')  # run this from the project root

from predict import predict_churn

customer = {
    'gender': 'Female',
    'SeniorCitizen': 0,  # 0 = No, 1 = Yes
    'Partner': 'Yes',
    'Dependents': 'No',
    'tenure': 24,  # months they've been a customer
    'PhoneService': 'Yes',
    'MultipleLines': 'No',  # or 'Yes' / 'No phone service'
    'InternetService': 'DSL',  # or 'Fiber optic' / 'No'
    'OnlineSecurity': 'Yes',  # without internet, use 'No internet service'
    'OnlineBackup': 'No',
    'DeviceProtection': 'No',
    'TechSupport': 'Yes',
    'StreamingTV': 'No',
    'StreamingMovies': 'No',
    'Contract': 'One year',  # or 'Month-to-month' / 'Two year'
    'PaperlessBilling': 'Yes',
    'PaymentMethod': 'Mailed check',
    'MonthlyCharges': 65.0,
}

result = predict_churn(customer)
print(result['ensemble_proba'], result['risk_level'])
```

## 🔧 Making Changes

### Basic Settings
You don't need to change anything to use it normally.

### Training New Smart Programs
If you want to retrain the programs (like teaching new tricks):

First download the [IBM Telco Customer Churn dataset](https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv) and save it as `data/raw/Telco-Customer-Churn.csv`. Then, from the project root:

```bash
python src/data_prep.py
python src/train_models.py
python src/clv_analysis.py
python src/interpretability.py
```

### Running the Tests
```bash
python -m unittest discover tests
```

### Using Different Data
To use your own customer data:
1. Put your data file in the `data/raw/` folder
2. Change the `src/data_prep.py` file to match your data
3. Retrain the smart programs

## 📄 License

Copyright (c) 2026 Segun Oladeinde. All rights reserved; the code is published for viewing and evaluation only (see [LICENSE](LICENSE)).

---

**Made with ❤️ to help businesses keep customers happy**

*Created by Segun Oladeinde | Data Scientist & ML Engineer*