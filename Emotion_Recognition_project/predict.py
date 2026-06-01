# predict.py

from tensorflow.keras.models import load_model

model = load_model("emotion_model.h5")

print("Model Loaded Successfully")