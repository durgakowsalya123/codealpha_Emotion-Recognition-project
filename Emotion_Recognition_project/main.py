import os
import numpy as np
import pandas as pd
import librosa

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout

# Feature Extraction

def extract_features(file_path):
    audio, sample_rate = librosa.load(
        file_path,
        duration=3,
        offset=0.5
    )

    mfccs = librosa.feature.mfcc(
        y=audio,
        sr=sample_rate,
        n_mfcc=40
    )

    return np.mean(mfccs.T, axis=0)

# Dataset Loading

X = []
y = []

dataset_path = "dataset"

emotion_dict = {
    "01":"neutral",
    "02":"calm",
    "03":"happy",
    "04":"sad",
    "05":"angry",
    "06":"fearful",
    "07":"disgust",
    "08":"surprised"
}

for root, dirs, files in os.walk(dataset_path):
    for file in files:
        if file.endswith(".wav"):

            emotion_code = file.split("-")[2]
            emotion = emotion_dict[emotion_code]

            file_path = os.path.join(root,file)

            feature = extract_features(file_path)

            X.append(feature)
            y.append(emotion)

X = np.array(X)

encoder = LabelEncoder()
y = encoder.fit_transform(y)

X_train,X_test,y_train,y_test = train_test_split(
    X,y,
    test_size=0.2,
    random_state=42
)

# Model

model = Sequential()

model.add(Dense(256,input_shape=(40,),activation='relu'))
model.add(Dropout(0.3))

model.add(Dense(128,activation='relu'))
model.add(Dropout(0.3))

model.add(Dense(len(np.unique(y)),activation='softmax'))

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model.fit(
    X_train,
    y_train,
    epochs=50,
    batch_size=32,
    validation_data=(X_test,y_test)
)

loss,accuracy = model.evaluate(X_test,y_test)

print("Accuracy:",accuracy)

model.save("emotion_model.h5")