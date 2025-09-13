# Loan Approval Prediction using Machine Learning

Predict whether a loan application will be approved using common applicant features (Gender, Marital Status, Income, Credit History, etc.).  

This project demonstrates end-to-end steps of data preprocessing, visualization, model training, and evaluation using multiple machine learning classifiers.

---
## 📊 Dataset Schema

| #  | Column             | Description |
|----|--------------------|-------------|
| 1  | `Loan_ID`          | A unique id |
| 2  | `Gender`           | Gender of the applicant — `Male` / `Female` |
| 3  | `Married`          | Marital status — `Yes` / `No` |
| 4  | `Dependents`       | Number of dependents (0,1,2,3+) |
| 5  | `Education`        | Graduate / Not Graduate |
| 6  | `Self_Employed`    | Self employed — `Yes` / `No` |
| 7  | `ApplicantIncome`  | Applicant monthly income |
| 8  | `CoapplicantIncome`| Co-applicant monthly income |
| 9  | `LoanAmount`       | Loan amount (in thousands) |
| 10 | `Loan_Amount_Term` | Term of loan in months |
| 11 | `Credit_History`   | Credit history flag (1 = meets guidelines, 0 = does not) |
| 12 | `Property_Area`    | Property location — `Rural` / `Semiurban` / `Urban` |
| 13 | `Loan_Status`      | Target — `Y` (approved) / `N` (not approved) |

---
## ⚙️ Quick Start

**Requirements**
```bash
python >= 3.8
pip install -r requirements.txt
pandas
numpy
matplotlib
seaborn
scikit-learn
jupyterlab
git clone <repo-url>
cd loan-approval-prediction
jupyter lab
```
## 📂 Project Structure
```plaintext
loan-approval-prediction/
├─ data/
│ └─ loan_data.csv
├─ notebooks/
│ └─ loan_eda_and_modeling.ipynb
├─ src/
│ ├─ data_processing.py
│ ├─ models.py
│ └─ train.py
├─ requirements.txt
├─ README.md
└─ LICENSE
```
## 🔧 Workflow

- **Import Libraries**
  - `pandas`, `numpy`, `matplotlib`, `seaborn` → data handling & visualization
  - `scikit-learn` → preprocessing, training, and evaluation  

- **Data Preprocessing**
  - Drop `Loan_ID` (not predictive)  
  - Encode categorical features using `LabelEncoder`  
  - Verify missing values (handle if needed)  

- **Exploratory Data Analysis (EDA)**
  - Visualize categorical distributions with barplots  
  - Check correlations with a heatmap  
  - Use `catplot` to compare Gender / Marital Status vs Loan Status  

- **Train-Test Split**
  - Split dataset into **60% training, 40% testing**  

- **Model Training**
  - Classifiers used:  
    - RandomForestClassifier  
    - KNeighborsClassifier  
    - Support Vector Classifier (SVC)  
    - Logistic Regression  

- **Evaluation**
  - Metric: accuracy score (train & test)  
  - ✅ RandomForest performed best with **82.5% test accuracy**
 
## 📈 Results

- **Training Accuracy**
  - RandomForestClassifier → **98.0%**
  - KNeighborsClassifier → **78.5%**
  - SVC → **68.7%**
  - LogisticRegression → **80.4%**

- **Testing Accuracy**
  - RandomForestClassifier → **82.5%**
  - KNeighborsClassifier → **63.7%**
  - SVC → **69.1%**
  - LogisticRegression → **80.8%**

✅ **Conclusion:** Random Forest is the best-performing model for this dataset.

## 🔮 Future Improvements

- Hyperparameter tuning (`GridSearchCV` / `RandomizedSearchCV`)  
- Cross-validation for robust performance estimates  
- Handle class imbalance with **SMOTE** or class weighting  
- Try advanced algorithms:
  - XGBoost  
  - LightGBM  
  - CatBoost  
- Add feature engineering:
  - Income ratio  
  - Log-transform skewed features  
  - Interaction terms  

---

## 📜 License

This project is for **educational purposes**.  
Feel free to **fork**, **modify**, and **improve** 🚀

