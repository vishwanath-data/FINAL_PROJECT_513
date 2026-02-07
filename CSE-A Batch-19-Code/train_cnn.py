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

# ---------------- CNN Model for Fingerprint and Palmprint ---------------- #
def load_images_from_folder(folder):
    images = []
    labels = []
    for label, subfolder in enumerate(os.listdir(folder)):
        subfolder_path = os.path.join(folder, subfolder)
        for filename in os.listdir(subfolder_path):
            img = cv2.imread(os.path.join(subfolder_path, filename), cv2.IMREAD_GRAYSCALE)
            if img is not None:
                img = cv2.resize(img, (50, 50))
                images.append(img)
                labels.append(label)
    return np.array(images), np.array(labels)

# Load dataset
fingerprint_data, fingerprint_labels = load_images_from_folder('D:/batch-19/CODE/Dataset/FingerPrint')
palmprint_data, palmprint_labels = load_images_from_folder('D:/batch-19/CODE/Dataset/PalmPrint')

# Normalize and reshape
fingerprint_data = fingerprint_data / 255.0
palmprint_data = palmprint_data / 255.0
fingerprint_data = fingerprint_data.reshape(-1, 50, 50, 1)
palmprint_data = palmprint_data.reshape(-1, 50, 50, 1)

# One-hot encoding
fingerprint_labels = to_categorical(fingerprint_labels)
palmprint_labels = to_categorical(palmprint_labels)

# Train-test split
X_train_f, X_test_f, y_train_f, y_test_f = train_test_split(fingerprint_data, fingerprint_labels, test_size=0.2)
X_train_p, X_test_p, y_train_p, y_test_p = train_test_split(palmprint_data, palmprint_labels, test_size=0.2)

# CNN Model
def build_cnn_model():
    model = Sequential([
        Conv2D(32, (3,3), activation='relu', input_shape=(50, 50, 1)),
        MaxPooling2D(2,2),
        Conv2D(64, (3,3), activation='relu'),
        MaxPooling2D(2,2),
        Flatten(),
        Dense(128, activation='relu'),
        Dropout(0.5),
        Dense(2, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model

cnn_fingerprint = build_cnn_model()
cnn_palmprint = build_cnn_model()

cnn_fingerprint.fit(X_train_f, y_train_f, epochs=10, validation_data=(X_test_f, y_test_f))
cnn_palmprint.fit(X_train_p, y_train_p, epochs=10, validation_data=(X_test_p, y_test_p))

cnn_fingerprint.save('cnn_fingerprint.h5')
cnn_palmprint.save('cnn_palmprint.h5')