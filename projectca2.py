
#  LOAN APPROVAL ANALYSIS
#  Simple version - easy to read and understand


# --- Import libraries (tools we need) ---
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from scipy.stats import norm
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


#  DARK THEME SETTINGS (applied to all charts at once)

plt.rcParams["figure.facecolor"]  = "#0F1117"   # outer background
plt.rcParams["axes.facecolor"]    = "#1A1D2E"   # inner plot background
plt.rcParams["axes.edgecolor"]    = "#3A3F5C"   # border around plot
plt.rcParams["axes.labelcolor"]   = "#C8D0E7"   # x and y label color
plt.rcParams["axes.titlecolor"]   = "#FFFFFF"   # title color
plt.rcParams["xtick.color"]       = "#8890B0"   # x-axis tick color
plt.rcParams["ytick.color"]       = "#8890B0"   # y-axis tick color
plt.rcParams["text.color"]        = "#C8D0E7"   # general text color
plt.rcParams["grid.color"]        = "#2E3250"   # grid line color
plt.rcParams["legend.facecolor"]  = "#1A1D2E"   # legend background
plt.rcParams["legend.edgecolor"]  = "#3A3F5C"   # legend border


#  STEP 1 : LOAD THE DATA

df = pd.read_csv(r"C:\Users\chand\Downloads\loan_approval_dataset.csv")

# Remove extra spaces from column names
df.columns = df.columns.str.strip()

# Remove extra spaces from text columns
df["loan_status"]   = df["loan_status"].str.strip()
df["education"]     = df["education"].str.strip()
df["self_employed"] = df["self_employed"].str.strip()

# Remove duplicate rows
df.drop_duplicates(inplace=True)

print("First 5 rows:")
print(df.head())

print("\nDataset Shape (rows, columns):", df.shape)

print("\nSummary Statistics:")
print(df.describe())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nCorrelation Matrix:")
print(df.corr(numeric_only=True))


#  STEP 2 : VISUALISATIONS


# ── Chart 1 : Loan Approval Status (Bar Chart) ──────────────────

# Count how many Approved and Rejected
status_counts = df["loan_status"].value_counts()

plt.figure(figsize=(8, 5))
plt.bar(status_counts.index, status_counts.values,
        color=["#4ECDC4", "#FF6B6B"],   # teal = Approved, red = Rejected
        edgecolor="white", width=0.5)
plt.title("Loan Approval Status", fontsize=14, fontweight="bold")
plt.xlabel("Loan Status")
plt.ylabel("Count")
plt.grid(axis="y", linestyle="--", alpha=0.5)
plt.tight_layout()
plt.show()


# ── Chart 2 : Annual Income Distribution ────────────────────────

plt.figure(figsize=(10, 5))
sns.histplot(df["income_annum"], bins=30, kde=True,
        color="#38BDF8", edgecolor="white")
plt.title("Annual Income Distribution", fontsize=14, fontweight="bold")
plt.xlabel("Annual Income (₹)")
plt.ylabel("Frequency")
plt.grid(axis="y", linestyle="--", alpha=0.5)
plt.tight_layout()
plt.show()


# ── Chart 3 : Loan Amount Distribution ──────────────────────────

plt.figure(figsize=(10, 5))
sns.histplot(df["loan_amount"], bins=30, kde=True,
        color="#FB923C", edgecolor="white")
plt.title("Loan Amount Distribution", fontsize=14, fontweight="bold")
plt.xlabel("Loan Amount (₹)")
plt.ylabel("Frequency")
plt.grid(axis="y", linestyle="--", alpha=0.5)
plt.tight_layout()
plt.show()


# ── Chart 4 : Pie Chart – Loan Status (Approved vs Rejected) ────

status_counts = df["loan_status"].value_counts()

plt.figure(figsize=(7, 7))
plt.pie(status_counts.values,
        labels=status_counts.index,
        colors=["#4ECDC4", "#FF6B6B"],
        autopct="%1.1f%%",           # show percentage on each slice
        startangle=140,
        explode=(0.05, 0.05))        # slightly separate the slices
plt.title("Loan Status Breakdown", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.show()


# ── Chart 5 : Pie Chart – Education Category ────────────────────

edu_counts = df["education"].value_counts()

plt.figure(figsize=(7, 7))
plt.pie(edu_counts.values,
        labels=edu_counts.index,
        colors=["#A78BFA", "#F9A825"],
        autopct="%1.1f%%",
        startangle=90,
        explode=(0.05, 0.05))
plt.title("Education Category Distribution", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.show()


# ── Chart 6 : Loan Approval Rate by Education ───────────────────

# Count Approved and Rejected for each education level
edu_group = df.groupby(["education", "loan_status"]).size().unstack(fill_value=0)

# Calculate approval rate (%)
edu_group["approval_rate"] = (
    edu_group["Approved"] / (edu_group["Approved"] + edu_group["Rejected"]) * 100
)

plt.figure(figsize=(8, 5))
plt.bar(edu_group.index, edu_group["approval_rate"],
        color=["#A78BFA", "#F9A825"],
        edgecolor="white", width=0.45)
plt.title("Loan Approval Rate by Education", fontsize=14, fontweight="bold")
plt.xlabel("Education Level")
plt.ylabel("Approval Rate (%)")
plt.ylim(0, 100)
plt.grid(axis="y", linestyle="--", alpha=0.5)
plt.tight_layout()
plt.show()


# ── Chart 7 : CIBIL Score Boxplot by Loan Status ────────────────

plt.figure(figsize=(8, 5))
sns.boxplot(x="loan_status", y="cibil_score", hue="loan_status", data=df,
            palette={"Approved": "#4ECDC4", "Rejected": "#FF6B6B"}, legend=False)
plt.title("CIBIL Score by Loan Status", fontsize=14, fontweight="bold")
plt.xlabel("Loan Status")
plt.ylabel("CIBIL Score")
plt.grid(axis="y", linestyle="--", alpha=0.5)
plt.tight_layout()
plt.show()


# ── Chart 8 : Loan Approval Count by Dependents ─────────────────

dep_group = df.groupby(["no_of_dependents", "loan_status"]).size().unstack(fill_value=0)

x     = np.arange(len(dep_group))   # positions on x-axis
width = 0.4                          # bar width

plt.figure(figsize=(10, 5))
plt.bar(x - width/2, dep_group["Approved"], width=width,
        label="Approved", color="#4ECDC4", edgecolor="white")
plt.bar(x + width/2, dep_group["Rejected"], width=width,
        label="Rejected", color="#FF6B6B", edgecolor="white")
plt.xticks(x, dep_group.index)
plt.title("Loan Approval by Number of Dependents", fontsize=14, fontweight="bold")
plt.xlabel("Number of Dependents")
plt.ylabel("Count")
plt.legend()
plt.grid(axis="y", linestyle="--", alpha=0.5)
plt.tight_layout()
plt.show()


# ── Chart 9 : Correlation Heatmap ───────────────────────────────

plt.figure(figsize=(12, 8))
sns.heatmap(df.corr(numeric_only=True),
         annot=True, fmt=".2f",
         cmap="coolwarm",
         linewidths=0.5)
plt.title("Correlation Heatmap", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.show()


# ── Chart 10 : Income vs Loan Amount (Scatter) ──────────────────

plt.figure(figsize=(10, 6))
sns.scatterplot(x="income_annum", y="loan_amount",
                hue="loan_status", data=df,
                palette={"Approved": "#4ECDC4", "Rejected": "#FF6B6B"},
                alpha=0.6, s=30)
plt.title("Annual Income vs Loan Amount", fontsize=14, fontweight="bold")
plt.xlabel("Annual Income (₹)")
plt.ylabel("Loan Amount (₹)")
plt.grid(linestyle="--", alpha=0.5)
plt.tight_layout()
plt.show()



#  STEP 3 : Z-TEST FOR ANNUAL INCOME


# We want to check: is the average income in our dataset
# different from a population mean of ₹50,00,000 ?

sample_mean     = df["income_annum"].mean()
population_mean = 5_000_000    # assumed population mean
sample_std      = df["income_annum"].std()
n               = len(df)

# Z-score formula
z_stat = (sample_mean - population_mean) / (sample_std / np.sqrt(n))

# P-value (two-tailed)
p_val = 2 * (1 - norm.cdf(abs(z_stat)))

print("\n===== Z-Test for Annual Income =====")
print("Sample Mean      :", round(sample_mean, 2))
print("Population Mean  :", population_mean)
print("Z-Statistic      :", round(z_stat, 4))
print("P-Value          :", round(p_val, 6))

if p_val < 0.05:
    print("Result: Reject Null Hypothesis (significant difference)")
else:
    print("Result: Fail to Reject Null Hypothesis (no significant difference)")



#  STEP 4 : LOGISTIC REGRESSION MODEL


# --- Encode text columns to numbers (ML needs numbers) ---
le = LabelEncoder()
df_model = df.copy()

for col in ["education", "self_employed", "loan_status"]:
    df_model[col] = le.fit_transform(df_model[col])

# --- Features (X) and Target (y) ---
X = df_model.drop(["loan_id", "loan_status"], axis=1)
y = df_model["loan_status"]

# --- Scale the features (make all values similar range) ---
scaler   = StandardScaler()
X_scaled = scaler.fit_transform(X)

# --- Split into training and testing sets ---
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# --- Train the model ---
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# --- Make predictions ---
y_pred = model.predict(X_test)

# --- Print results ---
print("\n===== Model Performance =====")
print("Accuracy Score:", round(accuracy_score(y_test, y_pred), 4))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# --- Confusion Matrix Chart ---
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Rejected", "Approved"],
            yticklabels=["Rejected", "Approved"])
plt.title("Confusion Matrix", fontsize=14, fontweight="bold")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.show()
