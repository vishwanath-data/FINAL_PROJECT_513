import os
import numpy as np
import librosa
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt
import pickle

# 1. Pre-processing: Noise Injection & Stretching
def noise_injection(audio, noise_factor=0.005):
    noise = np.random.randn(len(audio))
    noisy_audio = audio + noise_factor * noise
    return np.clip(noisy_audio, -1.0, 1.0)

# Ensure we're using librosa's time_stretch function
def stretch_audio(audio, rate=1.2):
    return librosa.effects.time_stretch(audio, rate)

# 2. Feature Extraction: MFCC
def extract_features(audio):
    # MFCC
    mfcc = librosa.feature.mfcc(audio, sr=sample_rate, n_mfcc=13)
    return np.mean(mfcc)

# 3. Load and preprocess audio files
def load_audio_files(file_paths, noise_factor=0.005, stretch_rate=1.2):
    features = []
    labels = []
    
    for file_path in file_paths:
        # Load audio
        audio, sr = librosa.load(file_path, sr=None)
        
        # Apply noise injection and stretching
        audio = noise_injection(audio, noise_factor)
        # audio = stretch_audio(audio, stretch_rate)  # Uncomment if you want to apply stretching
        
        # Extract features
        feature = extract_features(audio)
        features.append(feature)
        
        # Assign label based on the file name (assuming 'fake' or 'real' is part of filename)
        label = 1 if 'fake' in file_path else 0  # 1 = Fake, 0 = Real
        labels.append(label)
    
    return np.array(features), np.array(labels)

# 4. Data Splitting
def split_data(features, labels):
    return train_test_split(features, labels, test_size=0.2, random_state=42)

# 5. Random Forest Classification
def classify_audio(train_features, test_features, train_labels, test_labels):
    # Initialize the classifier
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    
    # Train the model
    train_features = train_features.reshape(-1, 1)  # Reshape to 2D array
    clf.fit(train_features, train_labels)
    
    # Make predictions
    test_features = test_features.reshape(-1, 1)  # Reshape to 2D array
    predictions = clf.predict(test_features)
    
    # Evaluate the model
    accuracy = accuracy_score(test_labels, predictions)
    print(f"Model Accuracy: {accuracy * 100:.2f}%")
    
    # Save the model to a pickle file
    with open('audio_classifier.pkl', 'wb') as f:
        pickle.dump(clf, f)
        print("Model saved to audio_classifier.pkl")
    
    return clf

# 6. Load the model from a pickle file
def load_model_from_pickle(file_path='audio_classifier.pkl'):
    with open(file_path, 'rb') as f:
        model = pickle.load(f)
    print("Model loaded from", file_path)
    return model

# 7. Prediction for a new input audio file
def predict_audio(clf, audio_file, noise_factor=0.005, stretch_rate=1.2):
    # Load and preprocess the input audio file
    audio, sr = librosa.load(audio_file, sr=None)
    
    # Apply noise injection and stretching (same preprocessing as training data)
    audio = noise_injection(audio, noise_factor)
    # audio = stretch_audio(audio, stretch_rate)  # Uncomment if you want to apply stretching
    
    # Extract features
    feature = extract_features(audio).reshape(1, -1)  # Reshape to match the classifier input
    
    # Make prediction
    prediction = clf.predict(feature)
    
    # Print the result
    result = "Fake" if prediction == 1 else "Real"
    print(f"The audio file is: {result}")
    
    return result

# 8. Main Function to Run All Steps
def main():
    # Path to your audio dataset (replace with actual paths)
    fake_audio_dir = "Dataset/Voice/FAKE"
    real_audio_dir = "Dataset/Voice/REAL"
    
    fake_audio_files = [os.path.join(fake_audio_dir, f) for f in os.listdir(fake_audio_dir) if f.endswith('.wav')]
    real_audio_files = [os.path.join(real_audio_dir, f) for f in os.listdir(real_audio_dir) if f.endswith('.wav')]
    
    # Combine both datasets
    all_audio_files = fake_audio_files + real_audio_files
    
    # Load and preprocess the audio files
    features, labels = load_audio_files(all_audio_files)
    
    # Split data into training and testing sets
    train_features, test_features, train_labels, test_labels = split_data(features, labels)
    
    # Check if model exists
    model_path = 'audio_classifier.pkl'
    if os.path.exists(model_path):
        clf = load_model_from_pickle(model_path)
    else:
        # Perform classification with Random Forest
        clf = classify_audio(train_features, test_features, train_labels, test_labels)
    
    # Now, let's predict a new audio file input
    input_audio_file = "Dataset/Voice/REAL/linus-original.wav"
    predict_audio(clf, input_audio_file)

    return clf

# Run the program
if __name__ == "__main__":
    main()
