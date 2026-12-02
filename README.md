# Customer Churn Prediction (`CODSOFT_TASK3`)

Machine learning project to predict bank customer churn (`Exited`) using [churn_prediction.ipynb](churn_prediction.ipynb) and the [Churn_Modelling.csv](Churn_Modelling.csv) dataset.

## Project Structure

- `churn_prediction.ipynb` — End-to-end Jupyter notebook covering preprocessing, model training, evaluation, feature importance analysis, and sample inference.
- `Churn_Modelling.csv` — Dataset with 10,000 customer records and 14 columns.

## Dataset & Preprocessing

1. **Dropped Identifier Columns**: `RowNumber`, `CustomerId`, and `Surname`.
2. **Encoding**: One-hot encoded `Geography` and `Gender` (`pd.get_dummies(..., drop_first=True)`), resulting in 11 input features:
   - `CreditScore`, `Age`, `Tenure`, `Balance`, `NumOfProducts`, `HasCrCard`, `IsActiveMember`, `EstimatedSalary`, `Geography_Germany`, `Geography_Spain`, `Gender_Male`
3. **Target Variable**: `Exited` (`0` = stayed, `1` = churned).
4. **Train/Test Split**: Stratified 80/20 split (`8,000` training rows, `2,000` testing rows, `random_state=42`).
5. **Feature Scaling**: `StandardScaler` applied to train/test features for Logistic Regression.

## Models & Test Results

Evaluated on the 2,000-row test split (`1,593` non-churn, `407` churn):

| Model | Accuracy | Precision (churn) | Recall (churn) | F1 (churn) |
| --- | :---: | :---: | :---: | :---: |
| Logistic Regression (`max_iter=1000`) | 0.808 | 0.5891 | 0.1867 | 0.2836 |
| Random Forest (`n_estimators=200`) | 0.863 | 0.7759 | 0.4595 | 0.5772 |
| Gradient Boosting | **0.870** | **0.7928** | 0.4889 | 0.6049 |
| Random Forest (`class_weight="balanced"`) | 0.85 | 0.63 | **0.60** | **0.62** |

## Top Feature Importances (Gradient Boosting)

1. `Age` (`0.3881`)
2. `NumOfProducts` (`0.2999`)
3. `IsActiveMember` (`0.1139`)
4. `Balance` (`0.0892`)
5. `Geography_Germany` (`0.0556`)

## Getting Started

1. Install dependencies:
   ```bash
   pip install pandas scikit-learn matplotlib jupyter
   ```
2. Open and run `churn_prediction.ipynb`:
   ```bash
   jupyter notebook churn_prediction.ipynb
   ```
