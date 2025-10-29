import joblib
import librosa
import numpy as np

# 🔁 Load the saved model
model = joblib.load('drone_logistic_model.pkl')

# 🔁 Define the feature extraction (must match training)
def extract_features(file_path, n_mfcc=13):
    y, sr = librosa.load(file_path, sr=None)
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    return np.mean(mfccs, axis=1)

# 🔁 Path to the test audio file (change this to your test file)
test_file_path = r'C:\Users\dnghi\OneDrive\Desktop\FOURTH YEAR\SECOND SEMESTER\Design_Project\Design_And_Detection_OF_UAV\Models\Logistic_Regresion_01\Audio_For_LR_Model\Test_audio\BACKGROUND_001.wav'

# 🔁 Extract features from test file
try:
    test_features = extract_features(test_file_path).reshape(1, -1)  # Reshape for sklearn
    prediction = model.predict(test_features)[0]

    # 🔁 Print result
    LABELS = {1: 'Drone', 0: 'Non-drone'}
    print("Prediction:", LABELS[prediction])
except Exception as e:
    print(f"Error during prediction: {e}")
