from sklearn.datasets import load_breast_cancer
from sklearn.tree import DecisionTreeClassifier, plot_tree
import matplotlib.pyplot as plt

# Load Breast Cancer Dataset
data = load_breast_cancer()
X = data.data
y = data.target

# Train Decision Tree Model
model = DecisionTreeClassifier()
model.fit(X, y)

# Classify a New Sample
result = model.predict([X[20]])
print("Prediction:", data.target_names[result[0]])

# Display Decision Tree
plt.figure(figsize=(10, 6))
plot_tree(model, filled=True)
plt.title("Decision Tree - Breast Cancer Dataset")
plt.show()