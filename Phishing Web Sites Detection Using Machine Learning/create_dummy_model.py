import pickle
from sklearn.ensemble import GradientBoostingClassifier

# Create a dummy model (same type expected in your main app)
model = GradientBoostingClassifier()
# Fit it on fake data to make it a valid model
from sklearn.datasets import make_classification
X, y = make_classification(n_samples=10, n_features=5, random_state=42)
model.fit(X, y)

# Save it in the pickle folder
with open("pickle/model.pkl", "wb") as f:
    pickle.dump(model, f)

print("✅ Dummy GradientBoostingClassifier model created at pickle/model.pkl")
