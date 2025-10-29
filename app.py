import streamlit as st
import numpy as np
import librosa
import joblib

# Set page title
st.title("Drone Sound Detection Web App")
st.write("Upload a `.wav` file and the model will classify it as Drone or Non-drone.")

# Load trained model
model = joblib.load("drone_logistic_model.pkl")

# Feature extraction function
def extract_features_from_bytes(audio_bytes, n_mfcc=13):
    y, sr = librosa.load(audio_bytes, sr=None)
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    return np.mean(mfccs, axis=1).reshape(1, -1)

# File uploader
uploaded_file = st.file_uploader("Upload a WAV audio file", type=["wav"])

if uploaded_file is not None:
    st.audio(uploaded_file, format="audio/wav")
    
    try:
        # Extract MFCCs
        features = extract_features_from_bytes(uploaded_file)
        
        # Predict
        prediction = model.predict(features)[0]
        probability = model.predict_proba(features)[0][prediction]

        # Show result
        if prediction == 1:
            st.success(f"Detected: **Drone** (Confidence: {probability:.2f})")
        else:
            st.info(f"Detected: **Non-drone** (Confidence: {probability:.2f})")
    except Exception as e:
        st.error(f"Error processing the audio file: {e}")