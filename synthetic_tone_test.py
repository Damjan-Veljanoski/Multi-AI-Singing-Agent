import numpy as np
import soundfile as sf
import librosa
import os
from utils import extract_f0_librosa, classify_vocal_type  # Replace if needed

#function for generating a sine wave at a given frequency
def generate_sine_wave(note, duration=4.0, sr=44100):
    freq = librosa.note_to_hz(note)
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    #computing the sign wave
    return 0.5 * np.sin(2 * np.pi * freq * t)
#thi funvtion is used to vombine to sine waves at different notes/frequencies to simulate a vocal range
def generate_range_audio(note_low, note_high, sr=44100):
    #generating the lower note
    audio_low = generate_sine_wave(note_low, sr=sr)
    #generating the higher note
    audio_high = generate_sine_wave(note_high, sr=sr)
    #adding silence to simulate scale singing between notes
    silence = np.zeros(int(sr * 0.5))
    return np.concatenate((audio_low, silence, audio_high))

# These are test pairs used for testing
test_pairs = {
    ("F2", "E4"): "Bass",
    ("A2", "F4"): "Baritone",
    ("C3", "A4"): "Tenor",
    ("G3", "E5"): "Alto",
    ("A3", "F#5"): "Mezzo-Soprano",
    ("C4", "A5"): "Soprano",
    ("E2", "D4"): "Baritone",
    ("G2", "A4"): "Tenor",
    ("B2", "C5"): "Alto",
    ("F3", "F5"): "Mezzo-Soprano",
    ("G3", "G5"): "Soprano"
}

def test_vocal_classification_dual_notes(output_dir="test_dual_notes"):
    os.makedirs(output_dir, exist_ok=True)

    for (note_min, note_max), expected_type in test_pairs.items():
        audio = generate_range_audio(note_min, note_max)
        file_path = os.path.join(output_dir, f"{note_min}_{note_max}.wav")
        sf.write(file_path, audio, 44100)

        # using the functions from utils for extracting the pitch and classifieng the vocal range
        detected_min, detected_max = extract_f0_librosa(file_path)
        detected_type = classify_vocal_type(detected_min, detected_max)

        print(f"Range: {note_min}–{note_max} → Expected: {expected_type} | "
              f"Detected: {detected_type} (min: {detected_min}, max: {detected_max})")

if __name__ == "__main__":
    test_vocal_classification_dual_notes()
