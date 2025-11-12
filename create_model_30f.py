import pickle, os
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.datasets import make_classification

# synthetic dataset with 30 features to match FeatureExtraction
X, y = make_classification(n_samples=2000, n_features=30, n_informative=10,
                           n_redundant=5, random_state=42)

model = GradientBoostingClassifier(n_estimators=100, random_state=42)
model.fit(X, y)

os.makedirs("pickle", exist_ok=True)
with open("pickle/model.pkl", "wb") as f:
    pickle.dump(model, f)

print("Saved GradientBoostingClassifier trained on 30 features to pickle/model.pkl")
print("Model n_features_in_:", getattr(model, "n_features_in_", "N/A"))
