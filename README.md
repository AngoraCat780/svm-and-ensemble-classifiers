# Classification with SVM and Ensemble Methods

This project focuses on binary and multi-class classification using different machine learning models.

The project includes two main parts:

* Binary classification with Support Vector Machine on the Sonar Dataset
* Multi-class classification on the Dry Bean Dataset using Logistic Regression, Decision Tree, and XGBoost

---

## Datasets

### Sonar Dataset

The Sonar Dataset is used for binary classification.

It contains sonar signal data and the goal is to classify each sample as:

* Mine
* Rock

The dataset contains:

* 208 samples
* 60 numerical features
* 2 target classes

---

### Dry Bean Dataset

The Dry Bean Dataset is used for multi-class classification.

The goal is to classify dry bean samples into different bean varieties.

The dataset contains:

* 13,611 samples
* 16 numerical features
* 7 target classes

The classes are:

* BARBUNYA
* BOMBAY
* CALI
* DERMASON
* HOROZ
* SEKER
* SIRA

---

## Libraries Used

```python
numpy
pandas
matplotlib
seaborn
scikit-learn
xgboost
ucimlrepo
```

---

## Project Content

This project includes:

* Loading datasets from UCI Machine Learning Repository
* Encoding categorical target labels
* Splitting data into train and test sets
* Feature scaling with StandardScaler
* Linear SVM model
* SVM hyperparameter tuning with GridSearchCV
* Multinomial Logistic Regression model
* Decision Tree model
* XGBoost model
* 5-fold cross-validation
* Classification reports
* Confusion matrices
* Model comparison and analysis

---

## How to Run

Install the required libraries:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn xgboost ucimlrepo notebook
```

Run the notebook:

```bash
jupyter notebook assignment2.ipynb
```

Then run all cells from top to bottom.

---

## Part 1: Binary Classification with SVM

In the first part, the Sonar Dataset is used for binary classification.

Two SVM models are trained:

1. Linear SVM without hyperparameter tuning
2. Tuned SVM with GridSearchCV

The data is split into:

* 80% training data
* 20% test data

StandardScaler is used before training because SVM is sensitive to feature scale.

---

## Linear SVM Results

The Linear SVM model was trained without hyperparameter tuning.

| Metric            |  Value |
| ----------------- | -----: |
| Training Accuracy | 0.9518 |
| Test Accuracy     | 0.7619 |

The model performs well on the training set, but the lower test accuracy shows that the linear kernel may not fully capture the structure of the data.

---

## Tuned SVM Results

GridSearchCV with 5-fold cross-validation was used to find the best SVM parameters.

Best parameters:

```text
kernel = rbf
C = 10
gamma = scale
```

| Metric           |  Value |
| ---------------- | -----: |
| Best CV Accuracy | 0.8615 |
| Test Accuracy    | 0.8810 |

The tuned SVM model performs better than the basic Linear SVM model.
The RBF kernel improves classification performance because it can model non-linear relationships.

---

## Part 2: Multi-Class Classification

In the second part, the Dry Bean Dataset is used for multi-class classification.

Three models are trained and compared:

* Multinomial Logistic Regression
* Decision Tree
* XGBoost

The data is split into:

* 80% training data
* 20% test data

The same train-test split is used for all models to make the comparison fair.

---

## Multinomial Logistic Regression Results

GridSearchCV was used to tune the Logistic Regression model.

Best parameters:

```text
C = 10
l1_ratio = 0.9
max_iter = 2000
penalty = elasticnet
solver = saga
```

| Metric           |  Value |
| ---------------- | -----: |
| Best CV Accuracy | 0.9257 |
| Test Accuracy    | 0.9214 |

The model gives strong results and performs well across most bean classes.

---

## Decision Tree Results

GridSearchCV was used to tune the Decision Tree model.

Best parameters:

```text
criterion = entropy
max_depth = 10
max_features = None
min_samples_leaf = 8
min_samples_split = 2
```

| Metric           |  Value |
| ---------------- | -----: |
| Best CV Accuracy | 0.9127 |
| Test Accuracy    | 0.9034 |

The Decision Tree model is easier to interpret, but it performs slightly worse than Logistic Regression and XGBoost.

---

## XGBoost Results

GridSearchCV was used to tune the XGBoost model.

Best parameters:

```text
colsample_bytree = 1.0
gamma = 0.0
learning_rate = 0.1
max_depth = 7
min_child_weight = 5
n_estimators = 800
subsample = 1.0
```

| Metric           |  Value |
| ---------------- | -----: |
| Best CV Accuracy | 0.9319 |
| Test Accuracy    | 0.9221 |

XGBoost achieved the highest test accuracy among the tested models.

---

## Model Comparison

| Model                           | Test Accuracy |
| ------------------------------- | ------------: |
| Linear SVM                      |        0.7619 |
| Tuned SVM                       |        0.8810 |
| Multinomial Logistic Regression |        0.9214 |
| Decision Tree                   |        0.9034 |
| XGBoost                         |        0.9221 |

The tuned SVM performs much better than the untuned Linear SVM.

For the Dry Bean Dataset, XGBoost gives the best result, but Logistic Regression performs very close to it. Decision Tree has slightly lower accuracy, but it is more interpretable.

---

## Conclusion

This project compares different classification models on binary and multi-class datasets.

The main observations are:

* Feature scaling is important for SVM and Logistic Regression.
* Hyperparameter tuning improves model performance.
* RBF kernel performs better than a simple linear kernel on the Sonar Dataset.
* Logistic Regression performs strongly on the Dry Bean Dataset.
* Decision Tree is interpretable but may have a higher risk of overfitting.
* XGBoost gives the best overall performance among the tested multi-class models.

Overall, the results show that model selection, preprocessing, and hyperparameter tuning have a significant effect on classification performance.
