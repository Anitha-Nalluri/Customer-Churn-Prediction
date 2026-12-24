# Customer Churn Prediction Using Machine Learning

## Project Overview
Customer Churn Prediction is a Machine Learning project that predicts whether a customer is likely to leave a telecom service.

The project uses a Random Forest Classifier to analyze customer information and identify customers who may stop using the service.

## Objectives
- Predict customer churn.
- Analyze customer behavior.
- Identify customers who may leave.
- Help businesses improve customer retention.

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit
- Joblib

## Machine Learning Algorithm
Random Forest Classifier

## Model Performance
- Accuracy: 78.82%

## Dataset
IBM Telco Customer Churn Dataset.

The dataset contains customer information, service details, billing information, and churn status.

## Project Features
- Data cleaning and preprocessing.
- Exploratory Data Analysis (EDA).
- Machine Learning model training.
- Model evaluation.
- Customer churn prediction.
- Interactive Streamlit web application.
- Churn probability visualization.

## Project Structure

```text
Customer_Churn_Prediction/
│
├── dataset/
│   └── customer_churn.csv
│
├── customer_churn.py
├── app.py
├── churn_model.pkl
├── model_columns.pkl
├── encoders.pkl
├── churn_distribution.png
├── contract_churn.png
├── monthly_charges.png
└── README.md
```

## How to Run the Project

### Step 1: Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_LINK
```

### Step 2: Install dependencies

```bash
pip install pandas numpy matplotlib seaborn scikit-learn streamlit joblib
```

### Step 3: Run the application

```bash
streamlit run app.py
```

## Model Accuracy
The Random Forest model achieved approximately 78.82% accuracy on the test dataset.

## Future Enhancements
- Improve model performance.
- Add more customer behavior analysis.
- Improve prediction accuracy.
- Deploy the application online.

## Author
Anitha Nalluri

B.Tech – Computer Science and Engineering