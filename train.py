"""Small ML project: classify iris flowers using scikit-learn."""

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# 1. Load data (built into scikit-learn, no download needed)
iris = load_iris()
X, y = iris.data, iris.target

# 2. Split into training and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 3. Train the model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 4. Evaluate
predictions = model.predict(X_test)
print(f"Accuracy: {accuracy_score(y_test, predictions):.2%}")

# 5. Predict a new flower (sepal length, sepal width, petal length, petal width)
sample = [[5.1, 3.5, 1.4, 0.2]]
print("Predicted species:", iris.target_names[model.predict(sample)[0]])
