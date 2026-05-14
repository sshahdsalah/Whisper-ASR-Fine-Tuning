import streamlit as st
import torch
import librosa
import numpy as np
from transformers import WhisperProcessor, WhisperForConditionalGeneration
import os
import re
import io

st.set_page_config(
    page_title="Premium ASR - LibriSpeech",
    page_icon="🎙️",
    layout="wide"
)

st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    
    .main {
        background-color: #0e1117;
    }
    
    .stApp {
        background: radial-gradient(circle at top right, #1e1e2f, #0e1117);
    }
    
    .title-text {
        font-weight: 800;
        font-size: 3.5rem;
        background: -webkit-linear-gradient(#6c63ff, #3f37c9);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    
    .subtitle-text {
        color: #94a3b8;
        font-size: 1.2rem;
        margin-bottom: 2rem;
    }
    
    .stButton>button {
        background: linear-gradient(90deg, #6c63ff 0%, #3f37c9 100%);
        color: white;
        border: none;
        border-radius: 12px;
        padding: 0.6rem 2rem;
        font-weight: 600;
        box-shadow: 0 4px 15px rgba(108, 99, 255, 0.3);
        transition: all 0.3s ease;
    }
    
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(108, 99, 255, 0.4);
        color: white;
    }
    
    .result-container {
        background-color: rgba(255, 255, 255, 0.05);
        padding: 2rem;
        border-radius: 16px;
        border: 1px solid rgba(255, 255, 255, 0.1);
        margin-top: 2rem;
    }
    
    .transcription-text {
        font-size: 1.5rem;
        color: #f8fafc;
        line-height: 1.6;
    }
    
    .sidebar .sidebar-content {
        background-color: #1e1e2f;
    }
    </style>
""", unsafe_allow_html=True)

ABBREVIATION_MAP = {
    "mr.": "mister",
    "mrs.": "missus",
    "dr.": "doctor",
    "prof.": "professor",
    "st.": "saint",
    "jr.": "junior",
    "sr.": "senior",
    "vs.": "versus",
    "etc.": "et cetera",
}

def normalize_text_paper(text: str) -> str:
    text = text.lower().strip()
    for abbr, expansion in ABBREVIATION_MAP.items():
        text = text.replace(abbr, expansion)
    text = re.sub(r"[^\w\s']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

@st.cache_resource
def load_model():
    model_path = "./model"
    if not os.path.exists(model_path):
        st.error(f"Model folder not found at {model_path}. Please make sure it exists.")
        return None, None
    
    try:
        processor = WhisperProcessor.from_pretrained(model_path)
        model = WhisperForConditionalGeneration.from_pretrained(model_path)
        
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = model.to(device)
        
        return processor, model, device
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None, None, None


def main():
    st.markdown('<h1 class="title-text">Whisper ASR</h1>', unsafe_allow_html=True)
    st.markdown('<p class="subtitle-text">Transform your speech into text with high precision using the Whisper model trained on LibriSpeech.</p>', unsafe_allow_html=True)

    processor, model, device = load_model()
    
    if processor is None or model is None:
        return

    with st.sidebar:
        st.title("Settings")
        st.info("Model: openai/whisper-small (LibriSpeech Fine-tuned)")
        st.write("---")
        st.write("Preprocessing applied:")
        st.write("- 16kHz Resampling")
        st.write("- 30s Truncation (Max)")
        st.write("- Log-Mel Spectrogram")

    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("Upload Audio")
        uploaded_file = st.file_uploader("Choose an audio file", type=["wav", "mp3", "m4a", "flac"])
        if uploaded_file:
            st.audio(uploaded_file, format='audio/wav')

    with col2:
        st.subheader("Record Audio")
        try:
            recorded_audio = st.audio_input("Record your voice")
            if recorded_audio:
                st.audio(recorded_audio)
        except AttributeError:
            st.warning("Recording input is not available in this Streamlit version. Please use File Upload.")
            recorded_audio = None

    input_audio = uploaded_file or recorded_audio
    
    if input_audio:
        if st.button("Transcribe Audio"):
            with st.spinner("Processing speech..."):
                try:
                    audio_bytes = input_audio.read()
                    audio_array, sampling_rate = librosa.load(io.BytesIO(audio_bytes), sr=16000)

                    max_len = 16000 * 30
                    if len(audio_array) > max_len:
                        audio_array = audio_array[:max_len]

                    input_features = processor(audio_array, sampling_rate=16000, return_tensors="pt").input_features
                    input_features = input_features.to(device)

                    with torch.no_grad():
                        predicted_ids = model.generate(input_features)
                    
                    transcription = processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]

                    st.markdown('<div class="result-container">', unsafe_allow_html=True)
                    st.subheader("Transcription Results")
                    st.markdown(f'<p class="transcription-text">{transcription}</p>', unsafe_allow_html=True)
                    st.markdown('</div>', unsafe_allow_html=True)
                    
                    st.success("Successfully transcribed!")
                except Exception as e:
                    st.error(f"An error occurred during processing: {e}")

if __name__ == "__main__":
    main()
