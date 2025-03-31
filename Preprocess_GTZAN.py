import os
import librosa
import numpy as np
import noisereduce as nr
import pandas as pd

# the root directory of all the data preprocessed by demucs
the_vocals_folder = "GTZAN_vocals_GPU/"

# storing the data in a csv file
output_file = "vocal_features.csv"

# Genres used in the projce
all_genres = ["blues", "country", "hiphop", "metal", "pop", "reggae","rock",]

# this function is used to locate all the files presnent and to preprocess them
#It is used later runs throught the whole GTZAN_vocals project
def find_only_vocal(parent_folder):
    htdemucs_path = os.path.join(parent_folder, "htdemucs")
    if os.path.exists(htdemucs_path):
        for subfolder in os.listdir(htdemucs_path):
            #Looking for the only vocals file
            vocal_only = os.path.join(htdemucs_path, subfolder, "vocals.wav")
            if os.path.exists(vocal_only):
                print(f" Found vocals: {vocal_only}")
                return vocal_only
    print(f" not found in: {parent_folder}")
    return None


def extract_features(wav_file):
    """
    This is the main function for the preprocessing the data including the singing part only.4
    It is using the librosa library which includes prebuilt functions for each of the featrues and
    preprocessing I need for this project. It is loading the file, trimming the silence and applying
    noise reduction. Then it extracts MFCCs, spectral features, pitch,chromas and zce. Preprocessing includes trimming
     """
    try:
        print(f"\nLoading audio file: {wav_file}")
        y, sr = librosa.load(wav_file, sr=16000, mono=True)
        y_trimmed, _ = librosa.effects.trim(y, top_db=30)
        y_denoised = nr.reduce_noise(y=y_trimmed, sr=sr, stationary=True)
        print(" Extracting features...")
        mfccs = librosa.feature.mfcc(y=y_denoised, sr=sr, n_mfcc=13).mean(axis=1)
        spectral_contrast = librosa.feature.spectral_contrast(y=y_denoised, sr=sr).mean(axis=1)
        zcr = librosa.feature.zero_crossing_rate(y_denoised).mean()
        rms = librosa.feature.rms(y=y_denoised).mean()
        centroid = librosa.feature.spectral_centroid(y=y_denoised, sr=sr).mean()
        bandwidth = librosa.feature.spectral_bandwidth(y=y_denoised, sr=sr).mean()
        rolloff = librosa.feature.spectral_rolloff(y=y_denoised, sr=sr).mean()
        chroma = librosa.feature.chroma_stft(y=y_denoised, sr=sr).mean(axis=1)

        f0, _, _ = librosa.pyin(
            y_denoised,
            fmin=librosa.note_to_hz('C2'),  # Lowest pitch to detect
            fmax=librosa.note_to_hz('C7')  # Highest pitch to detect
        )
        pitch_mean = 0 if f0 is None or np.all(np.isnan(f0)) else np.nanmean(f0)

        print(f"✅ Features extracted for: {wav_file}")

        feature_vector = np.concatenate((
            mfccs, spectral_contrast,
            [zcr, rms, centroid, bandwidth, rolloff, pitch_mean],
            chroma
        ))

        return feature_vector


    except Exception as e:

        print(f" Error processing {wav_file}: {e}")

        return None

#creating colums for the data file
columns = (
            ["Genre"] +
            [f"MFCC{i}" for i in range(13)] +
            [f"SpectralContrast{i}" for i in range(7)] +
            ["ZCR", "RMS", "SpectralCentroid", "SpectralBandwidth", "SpectralRolloff", "Pitch"] +
            [f"Chroma{i}" for i in range(12)]
    )

# List to hold feature data for all audio files
data = []

# Here main Loop through each genre folder
for genre in all_genres:
    genre_folder = os.path.join(the_vocals_folder, genre)
    #KEeping track of the process
    print(f"\nProcessing genre: {genre}")

    if os.path.isdir(genre_folder):
        # Loop through all subfolders to finnaly find the vocals singing file
        for subdir in os.listdir(genre_folder):
            subdir_path = os.path.join(genre_folder, subdir)
            if os.path.isdir(subdir_path):
                vocals_wav = find_only_vocal(subdir_path)
                if vocals_wav:
                    features = extract_features(vocals_wav)
                    if features is not None:
                        data.append([genre] + features.tolist())

# Saveing all the extracted data into a CSV file
print(f"\n Saving the extracted features to {output_file}")
df = pd.DataFrame(data, columns=columns)
df.to_csv(output_file, index=False)
print(f"Done saved {output_file}")
