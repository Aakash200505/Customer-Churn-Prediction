# Customer Churn Prediction

## Project Overview

Customer Churn Prediction is a Machine Learning project that predicts whether a telecom customer is likely to leave the company.

The project uses customer information such as tenure, contract type, internet service, monthly charges, payment method, and other service details to estimate churn probability.

A Streamlit web application allows users to enter customer details and view the prediction.

## Objectives

- Analyze customer data and identify churn patterns.
- Perform data cleaning and preprocessing.
- Train and compare multiple Machine Learning models.
- Predict customer churn probability.
- Display model performance through an interactive dashboard.

## Technologies Used

- **Programming Language:** Python
- **Data Analysis:** Pandas, NumPy
- **Data Visualization:** Matplotlib, Seaborn
- **Machine Learning:** Scikit-learn
- **Web Application:** Streamlit
- **Model Storage:** Joblib
- **Development Environment:** VS Code, Jupyter Notebook

## Dataset

**Dataset:** IBM Telco Customer Churn

- Total records: 7,043
- Original columns: 21
- Target variable: `Churn`
- Churn categories: Yes and No

The dataset contains customer demographics, account information, subscribed services, contract details, and billing information.

## Project Workflow

1. Data collection
2. Data cleaning and preprocessing
3. Exploratory Data Analysis (EDA)
4. Feature encoding and scaling
5. Train-test splitting
6. Machine Learning model training
7. Model evaluation and comparison
8. Threshold tuning
9. Streamlit application development

## Machine Learning Models

The following models were trained and compared:

- Logistic Regression
- Decision Tree
- Random Forest

Logistic Regression achieved the highest F1 Score among the three baseline models and was selected for the final prediction application.

## Model Evaluation

The models were evaluated using:

- Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix

A classification threshold of 0.4 was selected using validation data to balance precision and recall for churn prediction.

## Streamlit Application Features

- Customer information input form
- Customer churn probability prediction
- Churn / No Churn result
- Model performance metrics
- Confusion matrix visualization
- Model comparison chart
- Feature coefficient visualization

## Project Structure

```text
Customer_Churn_Prediction/
│
├── app/
│   └── app.py
│
├── dataset/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
│
├── models/
│   ├── final_churn_model.pkl
│   ├── encoder.pkl
│   ├── scaler.pkl
│   ├── logistic_regression.pkl
│   ├── decision_tree.pkl
│   ├── random_forest.pkl
│   └── preprocessed_data.pkl
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_data_preprocessing.ipynb
│   └── 03_model_training.ipynb
│
├── outputs/
│   └── model_comparison.csv
│
└── README.md
```

## How to Run the Project

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to the project folder

```bash
cd Customer_Churn_Prediction
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the virtual environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
pip install pandas numpy matplotlib seaborn scikit-learn streamlit joblib jupyter
```

### 6. Run the Streamlit application

```bash
streamlit run app/app.py
```

The application will open in your browser.

## Key Insights

EDA identified several customer groups with higher observed churn rates:

- Month-to-month contract customers
- Customers using electronic check payments
- Customers with fiber optic internet service
- Customers with shorter tenure
- Customers without online security or technical support

These are observed associations in the dataset, not proof of causation.

## Future Improvements

- Experiment with additional Machine Learning algorithms.
- Improve model performance through hyperparameter tuning.
- Add customer segmentation.
- Develop personalized customer retention recommendations.
- Deploy the application online.

## Author

**Aakash A**

BCA Graduate | Aspiring Machine Learning / AI Engineer