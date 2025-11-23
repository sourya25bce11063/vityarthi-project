# Project Statement: Loan Eligibility ML Predictor

## Problem Statement

Traditional loan approval processes are time-consuming and subjective. Financial institutions need an automated, data-driven approach to assess loan eligibility quickly and consistently.

## Solution

This project implements a machine learning model that predicts loan eligibility based on applicant financial and personal data using a Random Forest classifier.

## Methodology

1. **Data Processing**: Load and preprocess loan approval dataset
2. **Feature Engineering**: Encode categorical variables (occupation status)
3. **Model Training**: Train Random Forest classifier on historical data
4. **Prediction**: Provide real-time loan eligibility predictions
5. **Analysis**: Display feature importance for transparency

## Key Features

- **Accuracy**: Model trained on historical loan data
- **Transparency**: Shows which factors most influence decisions
- **User-Friendly**: Interactive command-line interface
- **Probability Scoring**: Provides confidence levels for predictions

## Technical Implementation

- **Algorithm**: Random Forest Classifier (100 estimators)
- **Features**: 8 financial and personal attributes
- **Validation**: 80/20 train-test split
- **Encoding**: Label encoding for categorical variables

## Expected Outcomes

- Faster loan processing decisions
- Consistent evaluation criteria
- Reduced human bias in loan approval
- Clear insight into decision factors