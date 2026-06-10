import pandas as pd
import numpy as np

def clean_and_engineer_features(file_path, output_path):
    print("Loading dataset...")
    df = pd.read_csv(file_path)
    
    # ----------------------------------------------------
    # 1. DATA CLEANING & SAFEGUARDS
    # ----------------------------------------------------
    initial_rows = df.shape[0]
    df = df.drop_duplicates()
    dropped_duplicates = initial_rows - df.shape[0]
    print(f"Removed {dropped_duplicates} duplicate rows.")
    
    # Ensure there are no unhandled missing values
    missing_summary = df.isnull().sum()
    if missing_summary.sum() > 0:
        print("Handling missing values...")
        # Numeric columns get median imputation, categorical get mode imputation
        for col in df.columns:
            if df[col].dtype in ['int64', 'float64']:
                df[col] = df[col].fillna(df[col].median())
            else:
                df[col] = df[col].fillna(df[col].mode()[0])
    else:
        print("No missing values detected.")

    # ----------------------------------------------------
    # 2. FEATURE ENGINEERING
    # ----------------------------------------------------
    print("Engineering features...")
    
    # Financial ratios
    df['LoanToIncomeRatio'] = df['LoanAmount'] / df['Income']
    df['MonthlyIncome'] = df['Income'] / 12.0
    
    # Estimated monthly payment assuming a simple interest formula over the term
    total_interest = df['LoanAmount'] * (df['InterestRate'] / 100.0) * (df['LoanTerm'] / 12.0)
    df['EstimatedMonthlyPayment'] = (df['LoanAmount'] + total_interest) / df['LoanTerm']
    
    # Financial commitment ratios
    df['PaymentToIncomeRatio'] = df['EstimatedMonthlyPayment'] / df['MonthlyIncome']
    df['RemainingMonthlyIncome'] = df['MonthlyIncome'] - df['EstimatedMonthlyPayment']
    
    # Employment and demographic features
    df['YearsEmployed'] = df['MonthsEmployed'] / 12.0
    df['EmploymentToAgeRatio'] = df['YearsEmployed'] / df['Age']
    
    # Credit risk metrics
    df['InterestRatePerLine'] = df['InterestRate'] / df['NumCreditLines']
    
    # Binning Credit Scores into standard tiers
    score_bins = [300, 580, 670, 740, 800, 851]
    score_labels = ['Poor', 'Fair', 'Good', 'Very Good', 'Exceptional']
    df['CreditScoreTier'] = pd.cut(df['CreditScore'], bins=score_bins, labels=score_labels, right=False)

    # ----------------------------------------------------
    # 3. ENCODING CATEGORICAL VARIABLES
    # ----------------------------------------------------
    print("Encoding categorical variables...")
    
    # Binary variables (Yes/No -> 1/0)
    binary_cols = ['HasMortgage', 'HasDependents', 'HasCoSigner']
    for col in binary_cols:
        if col in df.columns:
            df[col] = df[col].map({'Yes': 1, 'No': 0})
            
    # Ordinal mapping for Education hierarchy
    education_map = {'High School': 1, "Bachelor's": 2, "Master's": 3, 'PhD': 4}
    df['Education_Encoded'] = df['Education'].map(education_map)
    
    # One-hot encoding nominal variables (drops original categorical columns)
    nominal_cols = ['EmploymentType', 'MaritalStatus', 'LoanPurpose', 'CreditScoreTier']
    df = pd.get_dummies(df, columns=nominal_cols, drop_first=True, dtype=int)
    
    # Drop uniquely identifying non-predictive columns if needed for modeling
    # Keep LoanID or Education intact if needed, or drop them depending on your ML pipeline
    
    # Save the clean dataset
    df.to_csv(output_path, index=False)
    print(f"Successfully processed dataset! Saved to: {output_path}")
    print(f"Final shape: {df.shape}")
    
    return df

if __name__ == "__main__":
    input_file = r"C:\Users\sarth\OneDrive\Desktop\Code alpha credit scoring\Loan_default.csv.zip"
    output_file = "cleaned_loan_data.csv"
    
    processed_df = clean_and_engineer_features(input_file, output_file)