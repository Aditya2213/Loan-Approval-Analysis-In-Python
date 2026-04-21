
# 🏦 Loan Approval Analysis — Python

An end-to-end data science project that explores loan approval patterns, performs hypothesis testing, and builds a machine learning classifier to predict loan outcomes.

---

## 📌 Project Overview

This project analyzes a real-world loan approval dataset to uncover what factors drive approval decisions — from CIBIL scores and annual income to education level and asset values. It combines **Exploratory Data Analysis (EDA)**, **statistical testing**, and **Logistic Regression** into a complete data science pipeline.

---

## 📁 Repository Structure

```
loan-approval-analysis-python/
│
├── loan_approval_dataset.csv   # Raw dataset (4,269 records)
├── projectca2.py               # Main Python script (EDA + Model)
└── README.md                   # Project documentation
```

---

## 📊 Dataset Details

| Property        | Value                  |
|-----------------|------------------------|
| Total Records   | 4,269                  |
| Total Features  | 13                     |
| Missing Values  | None                   |
| Target Column   | `loan_status`          |
| Approved        | 2,656 (62.2%)          |
| Rejected        | 1,613 (37.8%)          |

### 🔑 Features

| Column | Description |
|--------|-------------|
| `loan_id` | Unique identifier |
| `no_of_dependents` | Number of dependents |
| `education` | Graduate / Not Graduate |
| `self_employed` | Yes / No |
| `income_annum` | Annual income (₹) |
| `loan_amount` | Requested loan amount (₹) |
| `loan_term` | Loan tenure (months) |
| `cibil_score` | Credit score |
| `residential_assets_value` | Value of residential assets (₹) |
| `commercial_assets_value` | Value of commercial assets (₹) |
| `luxury_assets_value` | Value of luxury assets (₹) |
| `bank_asset_value` | Bank asset value (₹) |
| `loan_status` | **Target** — Approved / Rejected |

---

## 🔍 What This Project Does

### Step 1 — Data Cleaning & EDA
- Stripped whitespace from column names and text fields
- Removed duplicate rows
- Explored summary statistics and correlation matrix

### Step 2 — Visualizations (10 Charts, Dark Theme)

| # | Chart | Type |
|---|-------|------|
| 1 | Loan Approval Status | Bar Chart |
| 2 | Annual Income Distribution | Histogram + KDE |
| 3 | Loan Amount Distribution | Histogram + KDE |
| 4 | Loan Status Breakdown | Pie Chart |
| 5 | Education Category Distribution | Pie Chart |
| 6 | Loan Approval Rate by Education | Bar Chart |
| 7 | CIBIL Score by Loan Status | Boxplot |
| 8 | Loan Approval by Number of Dependents | Grouped Bar Chart |
| 9 | Correlation Heatmap | Heatmap |
| 10 | Annual Income vs Loan Amount | Scatter Plot |

### Step 3 — Hypothesis Testing (Z-Test)
- **Null Hypothesis:** Sample mean income = ₹50,00,000
- **Result:** Null hypothesis **rejected** (p < 0.05)
- Income distribution in the dataset differs significantly from the assumed population mean

### Step 4 — Logistic Regression Model
- Label encoded categorical features (`education`, `self_employed`, `loan_status`)
- Standardized all features using `StandardScaler`
- 80/20 train-test split (`random_state=42`)
- Evaluated using accuracy score, classification report & confusion matrix

---

## 🛠️ Tech Stack

![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458?logo=pandas)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-F7931E?logo=scikit-learn)
![Seaborn](https://img.shields.io/badge/Seaborn-Visualization-4C8CBF)
![Matplotlib](https://img.shields.io/badge/Matplotlib-Plotting-11557C)
![SciPy](https://img.shields.io/badge/SciPy-Statistics-8CAAE6?logo=scipy)

---

## ⚙️ How to Run

### 1. Clone the repository
```bash
git clone https://github.com/your-username/loan-approval-analysis-python.git
cd loan-approval-analysis-python
```

### 2. Install dependencies
```bash
pip install pandas matplotlib seaborn numpy scipy scikit-learn
```

### 3. Update the dataset path
In `projectca2.py`, update this line to your local path:
```python
df = pd.read_csv("loan_approval_dataset.csv")
```

### 4. Run the script
```bash
python projectca2.py
```

---

## 💡 Key Findings

- **CIBIL score** is the strongest predictor of loan approval — applicants with higher scores are approved at dramatically higher rates
- **Graduate** applicants had a noticeably higher approval rate than non-graduates
- **Annual income** alone does not guarantee approval — credit behavior matters more
- The Z-Test confirmed that income distribution in the dataset is statistically different from a ₹50L population mean

---

## 📜 License

This project is for **academic and educational purposes** only.

---

## 🙋‍♂️ Author

**Your Name**
- LinkedIn: [your-linkedin-url]
- GitHub: [your-github-url]
