# 🎤 Vocal-Based Song Recommendation System

An end-to-end machine learning application that analyzes a user's singing voice to estimate their **vocal type**, predict a **suitable music genre**, and provide personalized **song recommendations**.

The system combines audio signal processing, machine learning, source separation, generative AI, and Spotify integration in a Flask web application.

> Final Year Project — BSc Computer Science
> University of Birmingham Dubai, 2024–25

---

## 📌 Overview

Most music recommendation systems rely on listening history, user preferences, or characteristics of complete music tracks.

This project explores a different approach: **can songs be recommended based on the characteristics of the user's own singing voice?**

The system analyzes a recorded or uploaded vocal sample to:

1. Estimate the user's vocal range and classify their vocal type.
2. Analyze vocal characteristics and predict a suitable music genre.
3. Use an AI-powered conversational assistant to recommend songs based on the user's vocal abilities and preferences.
4. Retrieve the recommended song through Spotify.

The project focuses specifically on **vocal characteristics rather than full-spectrum music**, reducing the influence of instrumentation when determining genre suitability.

---

## ✨ Main Features

### 🎙️ Vocal Range Detection

Users can either:

* record their voice directly through the application, or
* upload an existing `.wav` or `.mp3` recording.

Pitch is estimated using `librosa.pyin`, an implementation of the probabilistic YIN pitch-detection algorithm.

Instead of relying directly on the minimum and maximum detected frequencies, the system uses the **5th and 95th percentiles** of valid F0 measurements to reduce the influence of noise, unstable notes, and pitch-detection outliers.

The resulting frequencies are converted to musical notes and compared against standard vocal ranges.

The supported vocal types are:

* Bass
* Baritone
* Tenor
* Alto
* Mezzo-Soprano
* Soprano

---

### 🎵 Vocal-Based Genre Classification

Unlike conventional music genre classifiers that analyze the complete song, this system attempts to determine genre suitability using **isolated vocal characteristics**.

The user's audio is first processed using **Demucs** to isolate the vocal component.

Audio features are then extracted using Librosa and passed through a trained Support Vector Machine classifier.

The final classifier predicts one of four genres:

* **Pop**
* **Hip-Hop**
* **Blues**
* **Reggae**

These genres were selected after experimentation with a larger set of genres. Country and Rock were removed from the final classifier because vocal-only classification produced substantial overlap with other classes.

---

## 🧠 Machine Learning Pipeline

```text
Audio Input
    │
    ▼
Vocal Separation
   Demucs
    │
    ▼
Audio Preprocessing
    │
    ├── Resampling
    ├── Silence trimming
    └── Noise reduction
    │
    ▼
Feature Extraction
    │
    ├── MFCCs
    ├── Spectral Contrast
    ├── Zero-Crossing Rate
    └── Fundamental Frequency (F0)
    │
    ▼
StandardScaler
    │
    ▼
SVM — RBF Kernel
    │
    ▼
Predicted Vocal-Compatible Genre
```

---

## 🔬 Audio Features

The classifier focuses on features relevant to the characteristics of the human voice.

### MFCCs

Mel-Frequency Cepstral Coefficients capture the spectral shape and timbral characteristics of the voice.

### Spectral Contrast

Measures differences between spectral peaks and valleys and provides information about harmonic and noise-like components of the signal.

### Zero-Crossing Rate

Measures how frequently the audio waveform crosses zero and provides information related to noisiness and vocal articulation.

### Fundamental Frequency (F0)

Represents vocal pitch and is used as part of the vocal analysis.

Features such as Chroma, RMS energy and spectral roll-off were investigated during development but were excluded from the final feature set after experimentation.

---

## 📊 Dataset

The genre-classification component was developed using the **GTZAN Genre Collection**.

Rather than training directly on the original full-spectrum tracks, the dataset was processed to extract vocal components using Demucs.

Non-singing samples were removed from the training data.

The final four-genre dataset contained:

| Genre     | Samples |
| --------- | ------: |
| Pop       |      98 |
| Hip-Hop   |      93 |
| Blues     |      82 |
| Reggae    |      78 |
| **Total** | **351** |

The data was divided using a **stratified 80/20 train-test split** to preserve the relative representation of each genre.

Feature values were standardized using `StandardScaler` before being passed to the classifier.

---

## 📈 Model Evaluation

Several configurations were evaluated during development.

The initial vocal-only classifier contained six genres:

```text
Pop
Hip-Hop
Blues
Reggae
Country
Rock
```

The initial six-class model achieved approximately **66% accuracy**.

After removing Country, accuracy increased to approximately **78%**, but Rock continued to show substantial overlap with other vocal classes.

The final four-class **RBF Support Vector Machine achieved 91% test accuracy**, with macro and weighted F1 scores of approximately **0.90**.

Reported class-level F1 scores were approximately:

| Genre   | F1 Score |
| ------- | -------: |
| Pop     |    ~0.96 |
| Blues   |    ~0.96 |
| Hip-Hop |    ~0.87 |
| Reggae  |    ~0.85 |

A **Random Forest** classifier was also trained and evaluated for comparison, but the SVM produced better overall performance on the final dataset.

> The reported results refer to the project's experimental test split and should be interpreted in the context of the relatively small vocal-only dataset.

---

## 🎼 Vocal Type Classification

Genre alone is not sufficient for determining whether a song is suitable for a singer.

The project therefore contains a separate vocal-range module.

For an input recording, the system estimates the fundamental frequency throughout the signal and calculates:

```text
Lower vocal boundary = 5th percentile of detected F0
Upper vocal boundary = 95th percentile of detected F0
```

Using percentiles instead of the absolute minimum and maximum helps reduce the influence of erroneous pitch peaks and unstable notes.

The detected range is compared against predefined ranges for:

```text
Bass
Baritone
Tenor
Alto
Mezzo-Soprano
Soprano
```

An overlap-based compatibility calculation is used to select the most appropriate vocal type. If no predefined range overlaps sufficiently, the system uses the closest range as a fallback.

The detected frequencies are converted to musical note names before being displayed to the user.

---

## 🤖 Gemini Recommendation Assistant

Genre and vocal type provide useful information, but song selection also depends on factors such as experience and personal preference.

The application therefore integrates **Google Gemini** as a conversational recommendation assistant.

The assistant is prompt-engineered to consider information such as:

* vocal type;
* suitable genre;
* singing experience;
* preferred artist;
* preferred language;
* song style;
* audition suitability.

For beginners, the assistant prioritizes achievable songs while still considering suitability for performance or auditions.

More experienced singers can request technically challenging recommendations.

Conversation history is maintained during the Flask session so recommendations can be refined through continued interaction.

---

## 🎧 Spotify Integration

The application integrates the **Spotify Web API** using Spotipy.

After receiving a recommendation, users can search using:

* song name;
* artist name.

The application retrieves the matching track and provides a direct link to Spotify.

---

## 🏗️ Application Architecture

```text
                         ┌──────────────────┐
                         │       User       │
                         └────────┬─────────┘
                                  │
                         Record / Upload Audio
                                  │
                 ┌────────────────┴────────────────┐
                 │                                 │
                 ▼                                 ▼
          Pitch Detection                   Demucs Separation
          librosa.pyin()                           │
                 │                                 ▼
                 ▼                          Feature Extraction
          Vocal Range                              │
                 │                                 ▼
                 ▼                         StandardScaler
          Vocal Type                               │
                 │                                 ▼
                 │                            SVM Classifier
                 │                                 │
                 │                                 ▼
                 │                         Predicted Genre
                 │                                 │
                 └───────────────┬─────────────────┘
                                 ▼
                         Gemini Assistant
                                 │
                                 ▼
                       Song Recommendation
                                 │
                                 ▼
                          Spotify Search
```

---

## 💻 Technology Stack

### Machine Learning

* Python
* Scikit-learn
* NumPy
* Pandas
* Joblib

### Audio Processing

* Librosa
* Demucs
* PyTorch
* SciPy
* Noisereduce
* SoundDevice
* SoundFile

### Backend

* Flask
* Python-dotenv

### Generative AI

* Google Gemini API

### Music Integration

* Spotify Web API
* Spotipy

### Frontend

* HTML
* JavaScript
* jQuery
* Tailwind CSS

---

## 📁 Repository Structure

```text
dxv272/
│
├── app.py
├── utils.py
│
├── Preprocess_GTZAN.py
├── extract_vocals.py
│
├── train_svm.py
├── train_RF.py
├── synthetic_tone_test.py
│
├── vocal_features.csv
│
├── model/
│   ├── svm_genre_classifier.pkl
│   ├── scaler.pkl
│   └── label_encoder.pkl
│
├── templates/
│   └── index.html
│
├── static/
│   └── main.js
│
├── requirements.txt
├── .gitignore
└── README.md
```

### Main Files

**`app.py`**
Flask application containing the API routes, Gemini integration, Spotify integration, model loading and application logic.

**`utils.py`**
Audio-processing utilities including recording, pitch extraction, vocal-type classification, vocal separation, feature extraction and genre prediction.

**`Preprocess_GTZAN.py`**
Processes the vocal dataset and extracts the features used for machine-learning experiments.

**`extract_vocals.py`**
Uses Demucs to extract vocal stems from the original music dataset.

**`train_svm.py`**
Trains and evaluates the final Support Vector Machine genre classifier.

**`train_RF.py`**
Random Forest experiment used for comparison with the SVM.

**`synthetic_tone_test.py`**
Generates synthetic note ranges and tests the vocal-range classification pipeline.

**`vocal_features.csv`**
Extracted audio features used for genre-classification experiments.

---

## 🚀 Installation

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
cd YOUR_REPOSITORY
```

### 2. Create a virtual environment

#### Windows

```bash
python -m venv .venv
.venv\Scripts\activate
```

#### Linux / macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

---

## 🔑 API Configuration

The application requires credentials for Google Gemini and Spotify.

Create a `.env` file in the root directory:

```env
GEMINI_API_KEY=your_gemini_api_key
SPOTIFY_CLIENT_ID=your_spotify_client_id
SPOTIFY_CLIENT_SECRET=your_spotify_client_secret
SECRET_KEY=your_flask_secret_key
```

The `.env` file is excluded from Git and **must never be committed to the repository**.

---

## ▶️ Running the Application

After installing the dependencies and configuring the API credentials:

```bash
python app.py
```

Open the local Flask address displayed in the terminal, typically:

```text
http://127.0.0.1:5000
```

The interface contains four primary components:

1. **Record or Upload & Classify Vocal Type**
2. **Find Suitable Genre**
3. **AI Song Recommendation Chatbot**
4. **Spotify Song Search**

---

## 🧪 Model Training

The SVM training pipeline is contained in:

```text
train_svm.py
```

It performs:

```text
Feature dataset
      ↓
Select final genres/features
      ↓
Label encoding
      ↓
Stratified train/test split
      ↓
StandardScaler
      ↓
RBF SVM training
      ↓
Evaluation
      ↓
Save model + scaler + label encoder
```

The trained components used by the application are stored in:

```text
model/
├── svm_genre_classifier.pkl
├── scaler.pkl
└── label_encoder.pkl
```

A separate `train_RF.py` script contains the Random Forest experiment used for model comparison.

---

## 🧪 Vocal Range Testing

The vocal-range module can also be evaluated using generated synthetic tones:

```bash
python synthetic_tone_test.py
```

The script creates pairs of sine waves corresponding to predefined musical notes and passes them through the same pitch-detection and vocal-type classification functions used by the application.

This provides a controlled method of checking whether known pitch ranges are mapped to the expected vocal categories.

---

## ⚠️ Limitations

This project is an academic research prototype rather than a production recommendation platform.

Current limitations include:

* The final genre classifier supports only four genres.
* The vocal-only training dataset is relatively small.
* GTZAN was originally designed for general genre classification rather than vocal-specific classification.
* Vocal characteristics can overlap considerably between genres.
* Background noise, short recordings and unstable pitch can reduce vocal-range detection accuracy.
* Vocal type is primarily determined from pitch range and does not capture every characteristic used by professional vocal coaches.
* Gemini recommendations depend on the quality and completeness of information supplied by the user.
* Demucs vocal separation can be computationally expensive when running without GPU acceleration.
* The current implementation is designed primarily for local execution rather than large-scale concurrent deployment.

---

## 🔮 Future Work

Potential improvements include:

* collecting a larger dedicated vocal-only dataset;
* supporting additional genres;
* evaluating deep-learning approaches for vocal genre classification;
* improving automatic assessment of vocal characteristics beyond pitch range;
* developing persistent user vocal profiles;
* automatically incorporating detected vocal type and genre into the recommendation conversation;
* analyzing the actual vocal range of candidate songs before recommendation;
* improving robustness to background noise and low-quality microphones;
* deploying the application as a hosted web or mobile service.

---

## 🎓 Academic Context

This project was developed as a **Final Year Project in Computer Science at the University of Birmingham Dubai during the 2024–25 academic year**.

It explores concepts across:

`Machine Learning` · `Music Information Retrieval` · `Digital Signal Processing` · `Audio Analysis` · `Recommendation Systems` · `Generative AI`

---

## 👤 Author

**Damjan Veljanoski**

BSc Computer Science
University of Birmingham Dubai
