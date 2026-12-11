from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

SEED = 42

# 1. Load built-in dataset
data = load_breast_cancer()
X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target, test_size=0.2, random_state=SEED, stratify=data.target
)

# 2. Train baseline model (shallow tree)
model = RandomForestClassifier(n_estimators=100, max_depth=8, random_state=SEED)
model.fit(X_train, y_train)

# 3. Evaluate
train_acc = accuracy_score(y_train, model.predict(X_train))
test_acc = accuracy_score(y_test, model.predict(X_test))
test_f1 = f1_score(y_test, model.predict(X_test))

# 4. Generate Markdown report for CML
report = f"""## Model Evaluation Report

| Metric | Score |
| :--- | :---: |
| **Train Accuracy** | {train_acc * 100:.2f}% |
| **Test Accuracy** | {test_acc * 100:.2f}% |
| **Test F1-Score** | {test_f1 * 100:.2f}% |
"""

with open("report.md", "w", encoding="utf-8") as f:
    f.write(report)

print(report)