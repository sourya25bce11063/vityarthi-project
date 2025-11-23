# Loan Eligibility ML Predictor

A machine learning-based loan eligibility prediction system using Random Forest classifier.

## Features

- Predicts loan approval/rejection with probability scores
- Uses 8 key financial and personal factors
- Interactive command-line interface
- Feature importance analysis

## Requirements

```
pandas
scikit-learn
```

## Installation

```bash
pip install pandas scikit-learn
```

## Usage

1. Ensure `Loan_approval_data_2025.csv` is in the same directory
2. Run the script:
```bash
python loan_eligibility_ml.py
```
3. Enter your details when prompted

## Input Parameters

- Age
- Credit score
- Annual income ($)
- Debt-to-income ratio (0-1)
- Defaults on file
- Delinquencies (last 2 years)
- Years employed
- Occupation (Employed/Self-Employed/Student)

## Output

- Approval/Rejection decision
- Probability percentage
- Top 3 most important factors