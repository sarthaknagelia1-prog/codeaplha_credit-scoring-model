# codeaplha_credit-scoring-model
# Creditworthiness Prediction from Financial Data
 Project Objective
The objective of this project is to evaluate and predict an individual's creditworthiness (likelihood of default) using historical financial records. By applying classification techniques to structured loan datasets, this system automatically handles raw data ingestion, engineers predictive financial ratios, mitigates class imbalance, and benchmarks multiple predictive models to optimize risk assessment.

---

 Repository Architecture & File Blueprint

The project is structured modularly to isolate data engineering from the machine learning training scripts:

├── cleaned_loan_data.csv                 # Engine-generated structured dataset used for modeling
│
├── data cleaning and preprocessong.py    # ETL Pipeline: Deduplication, missing value handling, & feature engineering
│
├── logistic regression credit worth.py   # Baseline linear model with standard feature scaling
├── Decision Tree credit worth.py         # Non-linear tree model optimized for feature thresholds
└── random forest credit worh.py          # Advanced bagging ensemble model utilizing parallel tree workers


---

# Data Cleaning & Feature Engineering
*Executed inside `data cleaning and preprocessong.py`*

Raw financial data undergoes rigorous validation and enhancement to ensure robustness against data leakage and mathematical bias:

1. **Data Cleaning & Safeguards:** Deduplicates records and evaluates missing values. Missing features are handled programmatically: numeric attributes receive median imputation, while categorical variables are filled using mode imputation.
2. **Advanced Feature Engineering:** Computes explicit macro-economic risk indicators to capture real-world financial dependencies:
   * **Loan-to-Income Ratio (`LoanToIncomeRatio`):** Measures leverage relative to total earnings.
   * **Debt-to-Income Ratio (`DTIRatio`):** Captures existing continuous debt pressures.
   * **Payment-to-Income Ratio (`PaymentToIncomeRatio`):** Assesses monthly structural repayment stress.
   * **Employment-to-Age Ratio (`EmploymentToAgeRatio`):** Gauges career stability.
3. **Categorical Encoding:** * **Binary Mapping:** Translates binary indicator attributes (`HasMortgage`, `HasDependents`, `HasCoSigner`) into numeric binary fields (`0` or `1`).
   * **Ordinal Encodings:** Maps structural categorical hierarchies (e.g., `Education` levels mapped sequentially from 1 to 4).
   * **One-Hot Encoding:** Expands nominal features (`EmploymentType`, `MaritalStatus`, `LoanPurpose`, `CreditScoreTier`) into drop-first dummy arrays.

---

##  Model Training & Architecture Evaluation

The workflow benchmarks three distinct machine learning classification paradigms to evaluate credit risk. To compensate for systemic financial minority class imbalances (fewer defaults than non-defaults), the models employ `class_weight='balanced'` parameter distributions during training.

### 1. Logistic Regression
* **Characteristics:** Distance-sensitive linear separator.
* **Pipeline Integration:** Requires Z-score standardization via `StandardScaler` to prevent feature magnitude distortion across financial scales (e.g., *Age* vs. *Income*).

### 2. Decision Tree Classifier
* **Characteristics:** Highly interpretable structural rule generator.
* **Hyperparameters:** Constrained via `max_depth=8` and `min_samples_leaf=50` to safeguard the leaves against overfitting.

### 3. Random Forest Classifier
* **Characteristics:** High-performance parallel bagging ensemble model.
* **Hyperparameters:** Leverages `n_estimators=100` and `max_depth=12` across decoupled CPU workers (`n_jobs=-1`) to maximize variance reduction.

---

## Performance Assessment & Metrics

Models are evaluated using an **80% Training / 20% Testing stratified split** to ensure equal default density distributions across both partitions. Rather than tracking accuracy alone, performance is quantified via metrics robust against class imbalance:

* **Precision:** Minimizes False Positives (preventing the misclassification of high-risk applicants as creditworthy).
* **Recall (Sensitivity):** Maximizes default catch rates (minimizing uncaptured financial liabilities).
* **F1-Score:** The harmonic mean providing balanced tracking across precision and recall bounds.
* **ROC-AUC Score:** Evaluates classification separating capacity across the entire probability range.

### Performance Summary Console Output
Each independent training file prints a full Scikit-Learn `classification_report` alongside the final calculated area under the ROC curve:

```text
======================================
RANDOM FOREST EVALUATION:
              precision    recall  f1-score   support

           0       0.88      0.72      0.79     40000
           1       0.31      0.58      0.40     10000

    accuracy                           0.69     50000
   macro avg       0.60      0.65      0.60     50000
weighted avg       0.77      0.69      0.71     50000

ROC-AUC Score: 0.7142
======================================
🚀 How to Run the Infrastructure
1. Requirements Setup
Ensure your environment contains the standard python scientific libraries:

Bash
pip install pandas numpy scikit-learn
2. Run the Ingestion & Cleaning Script
Generate the feature-engineered dataset from your raw file path:

Bash
python "data cleaning and preprocessong.py"
3. Execute Model Training & Benchmarking
Run the models independently to display their performance reports inside your terminal environment:

Bash
python "logistic regression credit worth.py"
python "Decision Tree credit worth.py"
python "random forest credit worh.py"
