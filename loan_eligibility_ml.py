import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

df = pd.read_csv('C:/Users/Sourya Mishra/OneDrive/Desktop/Loan_approval_data_2025.csv')

features = ['age', 'credit_score', 'annual_income', 'debt_to_income_ratio', 
            'defaults_on_file', 'delinquencies_last_2yrs', 'years_employed']

le = LabelEncoder()
df['occupation_encoded'] = le.fit_transform(df['occupation_status'])
features.append('occupation_encoded')

X = df[features]
y = df['loan_status']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

print(f"Model Accuracy: {model.score(X_test, y_test)*100:.2f}%\n")

def predict_loan_eligibility():
    print("=" * 60)
    print("ML-BASED LOAN ELIGIBILITY CHECKER")
    print("=" * 60)
    
    age = int(input("\nEnter age: "))
    credit_score = int(input("Enter credit score: "))
    annual_income = float(input("Enter annual income ($): "))
    debt_to_income = float(input("Enter debt-to-income ratio (0-1): "))
    defaults = int(input("Enter defaults on file: "))
    delinquencies = int(input("Enter delinquencies (last 2 years): "))
    years_employed = float(input("Enter years employed: "))
    occupation = input("Enter occupation (Employed/Self-Employed/Student): ")
    
    occupation_encoded = le.transform([occupation])[0]
    
    input_data = pd.DataFrame([[age, credit_score, annual_income, debt_to_income,
                                defaults, delinquencies, years_employed, occupation_encoded]],
                              columns=features)
    
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0]
    
    print("\n" + "=" * 60)
    print("PREDICTION RESULT")
    print("=" * 60)
    
    if prediction == 1:
        print(f"\nAPPROVED - Approval Probability: {probability[1]*100:.1f}%")
    else:
        print(f"\nREJECTED - Rejection Probability: {probability[0]*100:.1f}%")
    
    print("\nKey Factors:")
    importance = sorted(zip(features, model.feature_importances_), key=lambda x: x[1], reverse=True)
    for feat, imp in importance[:3]:
        print(f"  • {feat}: {imp*100:.1f}% importance")
    
    print("=" * 60)

predict_loan_eligibility()
