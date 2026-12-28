
# ============================================================
# TITANIC SURVIVAL PREDICTION
# WEEK 1 - ASSIGNMENT 1
# ============================================================

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# ============================================================
# OUTPUT FOLDER AND REPORT SETUP
# ============================================================

OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

report_file = open(
    os.path.join(OUTPUT_DIR, "analysis_report.txt"),
    "w",
    encoding="utf-8"
)


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, message):
        for stream in self.streams:
            stream.write(message)
            stream.flush()

    def flush(self):
        for stream in self.streams:
            stream.flush()


original_stdout = sys.stdout
sys.stdout = Tee(original_stdout, report_file)


# Save graph without opening a desktop window
def save_plot(filename):
    plt.tight_layout()
    plt.savefig(
        os.path.join(OUTPUT_DIR, filename),
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()
    print("Graph saved:", filename)


sns.set_theme(style="whitegrid")


# ============================================================
# PART 1: DATASET UNDERSTANDING
# ============================================================

print("\n" + "=" * 65)
print("PART 1: DATASET UNDERSTANDING")
print("=" * 65)

df = pd.read_csv("train.csv")

print("\nFirst 10 Records:")
print(df.head(10).to_string(index=False))

print("\nLast 5 Records:")
print(df.tail(5).to_string(index=False))

print("\nDataset Dimensions:")
print("Rows:", df.shape[0])
print("Columns:", df.shape[1])

print("\nDataset Information:")
df.info()

print("\nData Types:")
print(df.dtypes)

print("\nStatistical Summary:")
print(df.describe(include="all").to_string())

print("\nNumerical Columns:")
print(df.select_dtypes(include="number").columns.tolist())

print("\nCategorical Columns:")
print(df.select_dtypes(exclude="number").columns.tolist())

print("\nTarget Column: Survived")
print("0 = Did not survive")
print("1 = Survived")

print("\nUseful Prediction Features:")
print("Pclass, Sex, Age, SibSp, Parch, Fare, Embarked")


# ============================================================
# PART 2: DATA CLEANING AND PREPROCESSING
# ============================================================

print("\n" + "=" * 65)
print("PART 2: DATA CLEANING AND PREPROCESSING")
print("=" * 65)

print("\nMissing Values Before Cleaning:")

missing = pd.DataFrame({
    "Missing Values": df.isnull().sum(),
    "Missing Percentage": (df.isnull().mean() * 100).round(2)
})

print(missing.to_string())

clean = df.copy()

# Standardize text values
for col in ["Name", "Sex", "Ticket", "Cabin", "Embarked"]:
    clean[col] = clean[col].str.strip()

clean["Sex"] = clean["Sex"].str.lower()
clean["Embarked"] = clean["Embarked"].str.upper()

# Remove duplicate records
print("\nDuplicate Records:", clean.duplicated().sum())

clean = clean.drop_duplicates()

# Handle missing values
clean["Age"] = clean["Age"].fillna(clean["Age"].median())

clean["Embarked"] = clean["Embarked"].fillna(
    clean["Embarked"].mode()[0]
)

clean["Cabin"] = clean["Cabin"].fillna("Unknown")

# Convert columns into categorical data types
for col in ["Sex", "Embarked", "Pclass"]:
    clean[col] = clean[col].astype("category")

print("\nMissing Values After Cleaning:")
print(clean.isnull().sum().to_string())

print("\nCleaned Dataset Shape:", clean.shape)

# Outlier Detection using IQR
print("\nOutlier Detection using IQR Method:")

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

for ax, col in zip(axes, ["Age", "Fare"]):

    q1 = df[col].quantile(0.25)
    q3 = df[col].quantile(0.75)

    iqr = q3 - q1

    lower_limit = q1 - 1.5 * iqr
    upper_limit = q3 + 1.5 * iqr

    outliers = (
        (df[col] < lower_limit) |
        (df[col] > upper_limit)
    ).sum()

    print(
        f"{col}: {outliers} outliers "
        f"(Lower: {lower_limit:.2f}, "
        f"Upper: {upper_limit:.2f})"
    )

    sns.boxplot(x=df[col], ax=ax)

    ax.set_title(
        f"{col} Distribution and Outlier Detection",
        fontsize=12
    )
    ax.set_xlabel(f"{col} Values")
    ax.set_ylabel("Distribution")

fig.suptitle(
    "Outlier Analysis of Passenger Age and Ticket Fare",
    fontsize=15
)

save_plot("01_outlier_detection.png")

print("\nOutliers are retained because extreme ages and high fares")
print("may represent valid passenger information.")

print("\nColumns Excluded from Machine Learning:")
print("PassengerId: Row identifier")
print("Name: Almost unique text")
print("Ticket: Mostly ticket codes")
print("Cabin: Approximately 77% missing values")


# ============================================================
# PART 3: EXPLORATORY DATA ANALYSIS (EDA)
# ============================================================

print("\n" + "=" * 65)
print("PART 3: EXPLORATORY DATA ANALYSIS (EDA)")
print("=" * 65)

print("\nSurvival Counts:")
print(clean["Survived"].value_counts().to_string())

print("\nSurvival Percentages:")
print(
    (clean["Survived"].value_counts(normalize=True) * 100)
    .round(2)
    .to_string()
)

# Survival rates by different features
for col in ["Sex", "Pclass", "Embarked", "SibSp", "Parch"]:

    print(f"\nSurvival Rate by {col} (%):")

    rate = (
        clean.groupby(col, observed=True)["Survived"]
        .mean() * 100
    )

    print(rate.round(2).to_string())

print("\nSurvival Rate by Gender and Passenger Class:")

gender_class = clean.groupby(
    ["Sex", "Pclass"],
    observed=True
)["Survived"].mean()

print(gender_class.unstack().round(3).to_string())

print("\nAverage Age by Survival Status:")

print(
    df.groupby("Survived")["Age"]
    .mean()
    .round(2)
    .to_string()
)

print("\nFare Statistics by Survival Status:")

fare_stats = clean.groupby("Survived")["Fare"].agg(
    ["mean", "median", "min", "max"]
)

print(fare_stats.round(2).to_string())

print("\nCorrelation Matrix:")

corr = df[
    ["Survived", "Pclass", "Age", "SibSp", "Parch", "Fare"]
].corr()

print(corr.round(2).to_string())

print("\nEDA Observations:")
print("1. Survival rate differs between male and female passengers.")
print("2. Passenger class is associated with survival.")
print("3. Age and family information may provide useful patterns.")
print("4. Ticket fare may be associated with survival.")


# ============================================================
# PART 4: DATA VISUALIZATION
# ============================================================

print("\n" + "=" * 65)
print("PART 4: DATA VISUALIZATION")
print("=" * 65)


# GRAPH 1: SURVIVAL DISTRIBUTION

plt.figure(figsize=(8, 5))

ax = sns.countplot(
    x="Survived",
    data=clean,
    hue="Survived",
    palette="Set2",
    legend=False
)

ax.bar_label(ax.containers[0], padding=3)

ax.set_xticks([0, 1])
ax.set_xticklabels(["Did Not Survive", "Survived"])

plt.title(
    "Titanic Passenger Survival Distribution",
    fontsize=15
)
plt.xlabel("Survival Status (0 = No, 1 = Yes)")
plt.ylabel("Number of Passengers")

save_plot("02_survival_distribution.png")


# GRAPH 2: SURVIVAL BY GENDER

plt.figure(figsize=(8, 5))

ax = sns.countplot(
    x="Sex",
    hue="Survived",
    data=clean,
    palette="Set1"
)

ax.set_title(
    "Passenger Survival Distribution by Gender",
    fontsize=15
)
ax.set_xlabel("Passenger Gender")
ax.set_ylabel("Number of Passengers")

plt.legend(
    title="Survival Status",
    labels=["Did Not Survive", "Survived"]
)

save_plot("03_survival_by_gender.png")


# GRAPH 3: SURVIVAL BY PASSENGER CLASS

plt.figure(figsize=(8, 5))

ax = sns.countplot(
    x="Pclass",
    hue="Survived",
    data=clean,
    palette="Set2"
)

ax.set_title(
    "Passenger Survival Distribution by Ticket Class",
    fontsize=15
)
ax.set_xlabel(
    "Passenger Class (1 = First, 2 = Second, 3 = Third)"
)
ax.set_ylabel("Number of Passengers")

plt.legend(
    title="Survival Status",
    labels=["Did Not Survive", "Survived"]
)

save_plot("04_survival_by_class.png")


# GRAPH 4: AGE DISTRIBUTION

plt.figure(figsize=(9, 5))

sns.histplot(
    df["Age"].dropna(),
    bins=30,
    kde=True
)

plt.title(
    "Age Distribution of Titanic Passengers",
    fontsize=15
)
plt.xlabel("Passenger Age (Years)")
plt.ylabel("Number of Passengers")

save_plot("05_age_distribution.png")


# GRAPH 5: FARE DISTRIBUTION BY SURVIVAL

plt.figure(figsize=(8, 5))

sns.boxplot(
    x="Survived",
    y="Fare",
    data=clean,
    hue="Survived",
    palette="Set2",
    legend=False
)

plt.title(
    "Ticket Fare Distribution by Survival Status",
    fontsize=15
)
plt.xlabel("Survival Status (0 = Did Not Survive, 1 = Survived)")
plt.ylabel("Ticket Fare")

save_plot("06_fare_by_survival.png")


# GRAPH 6: CORRELATION HEATMAP

plt.figure(figsize=(9, 7))

sns.heatmap(
    corr,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    vmin=-1,
    vmax=1,
    linewidths=0.5
)

plt.title(
    "Correlation Between Passenger Features and Survival",
    fontsize=15
)
plt.xlabel("Passenger Features")
plt.ylabel("Passenger Features")

save_plot("07_correlation_heatmap.png")


print("\nVisualization Observations:")
print("1. Most passengers did not survive.")
print("2. Female passengers had a higher survival rate.")
print("3. First-class passengers had a higher survival rate.")
print("4. Most passengers were young adults.")
print("5. Survivors generally paid higher fares.")
print("6. Pclass and Fare show noticeable relationships with survival.")


# ============================================================
# PART 5: PREPARE DATA FOR MACHINE LEARNING
# ============================================================

print("\n" + "=" * 65)
print("PART 5: PREPARE DATA FOR MACHINE LEARNING")
print("=" * 65)

features = [
    "Pclass",
    "Sex",
    "Age",
    "SibSp",
    "Parch",
    "Fare",
    "Embarked"
]

num_cols = ["Age", "SibSp", "Parch", "Fare"]

cat_cols = ["Pclass", "Sex", "Embarked"]

X = df[features]
y = df["Survived"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)

print("\nInput Features:")
print(features)

print("\nTarget Variable: Survived")

print("\nTrain/Test Split:")
print("80% Training Data")
print("20% Testing Data")

# Preprocessing pipeline
preprocess = ColumnTransformer([
    (
        "num",
        Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler())
        ]),
        num_cols
    ),
    (
        "cat",
        Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore"))
        ]),
        cat_cols
    )
])

print("\nPreprocessing Steps:")
print("1. Missing numerical values: Median imputation")
print("2. Numerical scaling: StandardScaler")
print("3. Missing categorical values: Most frequent value")
print("4. Categorical encoding: OneHotEncoder")


# ============================================================
# PART 6: CLASSIFICATION MODELS
# ============================================================

print("\n" + "=" * 65)
print("PART 6: CLASSIFICATION MODELS")
print("=" * 65)


# MODEL 1: LOGISTIC REGRESSION

print("\nMODEL 1: LOGISTIC REGRESSION")

log_model = Pipeline([
    ("prep", preprocess),
    ("model", LogisticRegression(max_iter=1000))
])

log_model.fit(X_train, y_train)

log_pred = log_model.predict(X_test)

print("\nLogistic Regression Predictions:")
print(log_pred)


# MODEL 2: DECISION TREE

print("\nMODEL 2: DECISION TREE")

tree_model = Pipeline([
    ("prep", preprocess),
    (
        "model",
        DecisionTreeClassifier(
            max_depth=3,
            random_state=42
        )
    )
])

tree_model.fit(X_train, y_train)

tree_pred = tree_model.predict(X_test)

print("\nActual vs Predicted Values:")

prediction_table = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": tree_pred
})

print(prediction_table.head(20).to_string(index=False))


# DECISION TREE DEPTH EXPERIMENT

print("\nDecision Tree Depth Experiment:")

depth_rows = []

for depth in [1, 2, 3, 4, 5, 7, 10, None]:

    model = Pipeline([
        ("prep", preprocess),
        (
            "model",
            DecisionTreeClassifier(
                max_depth=depth,
                random_state=42
            )
        )
    ])

    model.fit(X_train, y_train)

    train_accuracy = model.score(X_train, y_train)
    test_accuracy = model.score(X_test, y_test)

    depth_rows.append([
        str(depth),
        train_accuracy,
        test_accuracy
    ])

depth_results = pd.DataFrame(
    depth_rows,
    columns=[
        "Max Depth",
        "Training Accuracy",
        "Testing Accuracy"
    ]
)

print(depth_results.round(3).to_string(index=False))

print("\nObservation:")
print("Training accuracy may increase with tree depth.")
print("A deep tree may overfit the training data.")
print("Max depth 3 is used for the final Decision Tree model.")


# ============================================================
# PART 7: MODEL EVALUATION AND COMPARISON
# ============================================================

print("\n" + "=" * 65)
print("PART 7: MODEL EVALUATION AND COMPARISON")
print("=" * 65)

results = []

for name, predictions in [
    ("Logistic Regression", log_pred),
    ("Decision Tree", tree_pred)
]:

    results.append([
        name,
        accuracy_score(y_test, predictions),
        precision_score(y_test, predictions, zero_division=0),
        recall_score(y_test, predictions, zero_division=0),
        f1_score(y_test, predictions, zero_division=0)
    ])

results_df = pd.DataFrame(
    results,
    columns=[
        "Model",
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score"
    ]
)

print("\nModel Performance Comparison:")
print(results_df.round(3).to_string(index=False))


# CONFUSION MATRICES

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

for ax, (name, predictions) in zip(
    axes,
    [
        ("Logistic Regression", log_pred),
        ("Decision Tree", tree_pred)
    ]
):

    cm = confusion_matrix(y_test, predictions)

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Did Not Survive", "Survived"]
    )

    display.plot(
        ax=ax,
        colorbar=False,
        cmap="Blues"
    )

    ax.set_title(f"{name} - Confusion Matrix")
    ax.set_xlabel("Predicted Survival Status")
    ax.set_ylabel("Actual Survival Status")

fig.suptitle(
    "Confusion Matrix Comparison of Classification Models",
    fontsize=15
)

save_plot("08_model_confusion_matrices.png")


# MODEL METRIC COMPARISON GRAPH

metrics = ["Accuracy", "Precision", "Recall", "F1 Score"]

plot_data = results_df.set_index("Model")[metrics]

ax = plot_data.plot(
    kind="bar",
    figsize=(10, 6),
    ylim=(0, 1),
    rot=0
)

ax.set_title(
    "Performance Comparison: Logistic Regression vs Decision Tree",
    fontsize=14
)
ax.set_xlabel("Classification Model")
ax.set_ylabel("Evaluation Score")
ax.legend(title="Evaluation Metrics", loc="lower right")

plt.xticks(rotation=0)

save_plot("09_model_performance_comparison.png")


print("\nEvaluation Metric Definitions:")
print("Accuracy: Overall percentage of correct predictions.")
print("Precision: Correct positive predictions among predicted positives.")
print("Recall: Correctly identified actual survivors.")
print("F1 Score: Balance between precision and recall.")
print("Confusion Matrix: Displays correct and incorrect predictions.")

print("\nModel Comparison Observation:")
best_model = results_df.loc[
    results_df["Accuracy"].idxmax(),
    "Model"
]

print("Higher accuracy in this test split:", best_model)


# ============================================================
# PART 8: NEW PREDICTIONS AND SUBMISSION
# ============================================================

print("\n" + "=" * 65)
print("PART 8: NEW PREDICTIONS AND SUBMISSION")
print("=" * 65)


# NEW PASSENGER PREDICTION

new_passenger = pd.DataFrame([{
    "Pclass": 2,
    "Sex": "female",
    "Age": 28,
    "SibSp": 0,
    "Parch": 1,
    "Fare": 26.0,
    "Embarked": "S"
}])

print("\nNew Passenger Details:")
print(new_passenger.to_string(index=False))

new_prediction = log_model.predict(new_passenger)[0]

print("\nNew Passenger Prediction:")

if new_prediction == 1:
    print("Predicted Result: Survived")
else:
    print("Predicted Result: Did Not Survive")


# SAVE CLEANED DATASET

clean.to_csv(
    os.path.join(OUTPUT_DIR, "cleaned_titanic.csv"),
    index=False
)

print("\nCleaned dataset saved successfully.")


# PREDICTIONS FOR TEST DATASET

test = pd.read_csv("test.csv")

test_predictions = log_model.predict(test[features])

submission = pd.DataFrame({
    "PassengerId": test["PassengerId"],
    "Survived": test_predictions
})

submission.to_csv(
    os.path.join(OUTPUT_DIR, "submission.csv"),
    index=False
)

print("\nTest Dataset Predictions:")
print(submission.head(10).to_string(index=False))

print("\nSubmission file saved successfully.")


# COMPARE WITH SAMPLE SUBMISSION

gender_submission = pd.read_csv("gender_submission.csv")

agreement = (
    submission["Survived"] ==
    gender_submission["Survived"]
).mean()

print(
    "\nAgreement with Gender Submission Sample:",
    round(agreement, 3)
)

print(
    "Note: This is agreement with a sample prediction file, "
    "not actual test accuracy."
)


# ============================================================
# FINAL REPORT
# ============================================================

print("\n" + "=" * 65)
print("FINAL REPORT")
print("=" * 65)

print("\nDATASET SUMMARY")
print("Total Passengers:", df.shape[0])
print("Total Columns:", df.shape[1])
print("Target Variable: Survived")

print("\nDATA CLEANING SUMMARY")
print("Age: Missing values filled using median.")
print("Embarked: Missing values filled using mode.")
print("Cabin: Missing values marked as Unknown.")
print("Duplicates: Checked and removed.")
print("Outliers: Detected and retained.")

print("\nEDA FINDINGS")
survival_percent = (
    clean["Survived"].mean() * 100
)

print("Overall Survival Percentage:", round(survival_percent, 2))

gender_rates = (
    clean.groupby("Sex", observed=True)["Survived"].mean() * 100
)

class_rates = (
    clean.groupby("Pclass", observed=True)["Survived"].mean() * 100
)

print("\nSurvival Rate by Gender:")
print(gender_rates.round(2).to_string())

print("\nSurvival Rate by Passenger Class:")
print(class_rates.round(2).to_string())

print("\nFEATURES USED")
print(features)

print("\nMACHINE LEARNING MODELS")
print("1. Logistic Regression")
print("2. Decision Tree (Max Depth = 3)")

print("\nMODEL EVALUATION RESULTS")
print(results_df.round(3).to_string(index=False))

print("\nCONCLUSION")
print(
    "Gender and passenger class showed clear patterns "
    "associated with passenger survival."
)

print(
    "Logistic Regression and Decision Tree were evaluated "
    "using accuracy, precision, recall and F1 score."
)

print(
    "The results are based on one train/test split. "
    "Small differences should not be over-interpreted."
)

print("\nOUTPUT FILES")
print("1. analysis_report.txt")
print("2. cleaned_titanic.csv")
print("3. submission.csv")
print("4. Nine visualization graphs")

print("\n" + "=" * 65)
print("ASSIGNMENT COMPLETED SUCCESSFULLY")
print("=" * 65)


# ============================================================
# CLOSE REPORT FILE
# ============================================================

sys.stdout = original_stdout
report_file.close()

print("\nAll results and graphs are saved in the outputs folder.")
