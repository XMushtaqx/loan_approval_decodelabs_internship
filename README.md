# Loan Approval Prediction System

A Machine Learning-based loan approval prediction system built using Python and Logistic Regression.  
The model predicts whether a loan application should be approved or rejected based on financial attributes such as income, credit score, and loan amount.

---

## Features

- Loan approval prediction using Logistic Regression
- Data preprocessing and feature scaling
- Custom user input prediction system
- Model evaluation using accuracy score
- Simple and beginner-friendly implementation

---

## Technologies Used

- Python
- :contentReference[oaicite:0]{index=0}
- :contentReference[oaicite:1]{index=1}

---

## Dataset Attributes

| Feature | Description |
|---|---|
| Income | Applicant income |
| Credit_Score | Applicant credit score |
| Loan_Amount | Requested loan amount |
| Approved | Loan status (1 = Approved, 0 = Rejected) |

---

## Machine Learning Workflow

1. Create and prepare dataset
2. Split dataset into training and testing sets
3. Apply feature scaling using `StandardScaler`
4. Train model using Logistic Regression
5. Evaluate model performance
6. Predict custom user loan approval status

---

## Installation

Install required dependencies:

```bash
pip install pandas scikit-learn