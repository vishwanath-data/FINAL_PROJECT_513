import numpy as np
import cv2
import librosa
import librosa.display
import os
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical

def extract_features(audio_file):
    y, sr = librosa.load(audio_file, sr=None)
    zcr = librosa.feature.zero_crossing_rate(y)[0]
    return np.mean(zcr)

# Load dataset
voice_data = []
voice_labels = []
for label, category in enumerate(['Authorized', 'Un-Authorized']):
    category_path = f'Dataset/Voice/{category}'
    for filename in os.listdir(category_path):
        feature = extract_features(os.path.join(category_path, filename))
        voice_data.append(feature)
        voice_labels.append(label)

voice_data = np.array(voice_data).reshape(-1, 1)
voice_labels = np.array(voice_labels)

X_train_v, X_test_v, y_train_v, y_test_v = train_test_split(voice_data, voice_labels, test_size=0.2)

rf_model = RandomForestClassifier(n_estimators=100)
rf_model.fit(X_train_v, y_train_v)

with open('audio_classifier.pkl', 'wb') as f:
    pickle.dump(rf_model, f)
