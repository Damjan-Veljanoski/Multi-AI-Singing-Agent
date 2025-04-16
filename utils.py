import os
import numpy as np
import librosa
import scipy.io.wavfile as wav
import sounddevice as sd
import subprocess
import noisereduce as nr
import pandas as pd

# Setting max and min min F0 that can be recorded
MIN_FREQUENCY = 50
MAX_FREQUENCY = 1000

VOCAL_RANGES_HZ = {
    "Soprano": (librosa.note_to_hz("C4"), librosa.note_to_hz("A5")),
    "Mezzo-Soprano": (librosa.note_to_hz("A3"), librosa.note_to_hz("F#5")),
    "Alto": (librosa.note_to_hz("G3"), librosa.note_to_hz("E5")),
    "Tenor": (librosa.note_to_hz("C3"), librosa.note_to_hz("A4")),
    "Baritone": (librosa.note_to_hz("A2"), librosa.note_to_hz("F4")),
    "Bass": (librosa.note_to_hz("F2"), librosa.note_to_hz("E4"))
}

#This function is used to record audio file and save is as wav for processing
def record_audio(filename="voice_recording.wav", duration=5, samplerate=44100):
    print("Recording in progress")
    audio = sd.rec(int(duration * samplerate), samplerate=samplerate, channels=1, dtype=np.float32)
    sd.wait()
    wav.write(filename, samplerate, (audio * 32767).astype(np.int16))
    return filename

#This function is used for extracting min and max F0 using pyin
def extract_f0_librosa(audio_file, min_confidence=0.7):
    y, sr = librosa.load(audio_file, sr=None)
    hop_length = 512
    f0_values, voiced_flag, confidence = librosa.pyin(
        y,
        fmin=MIN_FREQUENCY,
        fmax=MAX_FREQUENCY,
        sr=sr,
        hop_length=hop_length
    )

    if f0_values is None:
        return None, None
#using only values that meet the conf threshold
    reliable_f0s = f0_values[(voiced_flag) & (confidence >= min_confidence)]

    if len(reliable_f0s) == 0:
        return None, None
#Calculating the 5th and 95th percentile to throw out potential outliers
    f0_min = np.percentile(reliable_f0s, 5)
    f0_max = np.percentile(reliable_f0s, 95)
#Converting to notes for better representation
    note_min = librosa.hz_to_note(f0_min)
    note_max = librosa.hz_to_note(f0_max)

    return note_min, note_max


def classify_vocal_type(note_min, note_max):
    if note_min is None or note_max is None:
        return None
#cnvrt back to hz for overlapping calc
    f0_min = librosa.note_to_hz(note_min)
    f0_max = librosa.note_to_hz(note_max)

    best_fit = None
    best_score = -1

#iteratting throu all the vocal types to find the best overlap
    for vocal_type, (low, high) in VOCAL_RANGES_HZ.items():
        #calc the  overlap and give it a score
        overlap_low = max(f0_min, low)
        overlap_high = min(f0_max, high)
        overlap = max(0, overlap_high - overlap_low)
        score = overlap / (f0_max - f0_min)
#saving the best so far
        if score > best_score:
            best_score = score
            best_fit = vocal_type
#a safe fallback if no overlap is found calc the center to center distance
    if best_score == 0:
        min_distance = float('inf')
        for vocal_type, (low, high) in VOCAL_RANGES_HZ.items():
            center_user = (f0_min + f0_max) / 2
            center_range = (low + high) / 2
            dist = abs(center_user - center_range)
            if dist < min_distance:
                min_distance = dist
                best_fit = vocal_type

    return best_fit

#here is the same hdemucs processing as done in the gtzan processing
def separate_vocals(input_audio, output_dir="vocals_output"):
    try:
        os.makedirs(output_dir, exist_ok=True)
        command = f"demucs -d cpu --two-stems=vocals -o {output_dir} {input_audio}"
        subprocess.run(command, shell=True, check=True)
        demucs_output_dir = os.path.join(output_dir, "htdemucs", os.path.splitext(os.path.basename(input_audio))[0])
        expected_vocals_path = os.path.join(demucs_output_dir, "vocals.wav")
        if os.path.exists(expected_vocals_path):
            return expected_vocals_path
    except Exception as e:
        print(f" Demucs Error: {e}")
    return None

#sam process as done in the gtzan preprocessing script
def extract_features(wav_file):
    try:
        y, sr = librosa.load(wav_file, sr=16000, mono=True)
        y_trimmed, _ = librosa.effects.trim(y, top_db=30)
        y_denoised = nr.reduce_noise(y=y_trimmed, sr=sr, stationary=True)
        mfccs = librosa.feature.mfcc(y=y_denoised, sr=sr, n_mfcc=13).mean(axis=1)
        spectral_contrast = librosa.feature.spectral_contrast(y=y_denoised, sr=sr).mean(axis=1)
        zcr = librosa.feature.zero_crossing_rate(y_denoised).mean()
        f0, _, _ = librosa.pyin(y_denoised, fmin=librosa.note_to_hz('C2'), fmax=librosa.note_to_hz('C7'))
        pitch_mean = np.nanmean(f0) if f0 is not None and not np.all(np.isnan(f0)) else 0
        return np.concatenate((mfccs, spectral_contrast, [zcr, pitch_mean]))
    except Exception as e:
        print(f" Error in the preprocessing {e}")
        return None

#function to use in the model and extracted features
def predict_genre(features, model, scaler, label_encoder):
    df_new = pd.DataFrame([features], columns=[f"Feature_{i}" for i in range(len(features))])
    X_new_scaled = scaler.transform(df_new.values)
    probabilities = model.predict_proba(X_new_scaled)[0]
    predicted_index = np.argmax(probabilities)
    return label_encoder.inverse_transform([predicted_index])[0]
