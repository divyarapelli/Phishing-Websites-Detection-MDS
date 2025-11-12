# inspect_model.py
import pickle

try:
    with open("pickle/model.pkl","rb") as f:
        model = pickle.load(f)
    print("✅ Model loaded successfully.")
    print("Model type:", type(model))
    print("n_features_in_:", getattr(model, "n_features_in_", "N/A"))
    print("Has predict_proba:", hasattr(model, "predict_proba"))
except Exception as e:
    print("❌ Error loading model:", e)
