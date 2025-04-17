from flask import Flask, render_template, request, jsonify, session
from dotenv import load_dotenv
load_dotenv()
import os
app = Flask(__name__)
app.secret_key = os.getenv("SECRET_KEY")

import google.generativeai as genai
import spotipy
from spotipy.oauth2 import SpotifyClientCredentials
import base64
import requests
import os
import subprocess
import traceback
import joblib
from utils import (
    record_audio,
    extract_f0_librosa,
    classify_vocal_type,
    separate_vocals,
    extract_features,
    predict_genre
)

app = Flask(__name__)
#default key for session storing
app.secret_key = "123"

# Initializing the Spotify api using the client id and secret
def initialize_spotify():
    client_id = os.getenv("SPOTIFY_CLIENT_ID")
    client_secret = os.getenv("SPOTIFY_CLIENT_SECRET")

    client_creds = f"{client_id}:{client_secret}"
    client_creds_b64 = base64.b64encode(client_creds.encode()).decode()
#using the credentials
    auth_response = requests.post(
        "https://accounts.spotify.com/api/token",
        data={"grant_type": "client_credentials"},
        headers={"Authorization": f"Basic {client_creds_b64}"}
    )

    if auth_response.status_code == 200:
        token = auth_response.json().get("access_token")
        return spotipy.Spotify(auth=token)
    raise Exception("Spotify API authentication failed")


sp = initialize_spotify()

#creating the call to get the link for the song using name of song and singer
@app.route("/search_song", methods=["POST"])
def search_song():
    data = request.get_json()
    song_name = data.get("song_name", "")
    artist_name = data.get("artist_name", "")

    query = f"track:{song_name}"
    if artist_name:
        query += f" artist:{artist_name}"

    results = sp.search(q=query, type="track", limit=1)
    tracks = results['tracks']['items']

    if tracks:
        song = tracks[0]
        return jsonify({
            "name": song["name"],
            "artist": ", ".join([artist["name"] for artist in song["artists"]]),
            "spotify_url": song["external_urls"]["spotify"]
        })

    return jsonify({"error": "Song not found"})


def chat_with_gemini(user_message):
    """
    Generate a chatbot response using Gemini AI with the Gemini api.
    A detailed prompt is used to guid Gemini on how to interact and what its role is.
The conversation is stored in the session so that each response is connected with the previous
    """
    gemini_api_key = os.getenv("GEMINI_API_KEY")
    if not gemini_api_key:
        return " Gemini key not found."

    genai.configure(api_key=gemini_api_key)
    model = genai.GenerativeModel(model_name='gemini-1.5-flash')

    if "conversation_history" not in session:
        session["conversation_history"] = []

    try:
        session["conversation_history"].append(f"User: {user_message}")

        detailed_prompt = (
            "You are an AI assistant specialized in helping users select songs that best match their vocal range, "
            "preferences, and skill level. Your main goal is to recommend songs that align with the user’s vocal range, "
            "technical ability, and genre preferences, ensuring an enjoyable and achievable singing experience.\n\n"

            "When the conversation will start, begin by identifying their vocal range (e.g., bass, baritone, tenor, alto, mezzo-soprano, soprano) "
            "and their level of experience (beginner, intermediate, or advanced). If the user is unsure of their vocal type, "
            "let him know to use thevocal range detection part of the app, or set the recommendation default to beginner-friendly song choices.\n\n"

            "Always try to tailor the recommendation based on their asking, but avoid genres like electronic dance music (EDM), "
            "as it is generally never used in auditions perdormances. As an alternative to Edm offer genres such as pop, rock, jazz, "
            ", which offer strong vocal performance opportunities. Consider asking for preffered language and any other preferences they might have.\n\n"

            "If the user is a beginner, suggest easy-to-sing, well-known songs that are comfortable in range and have simple melodies, however"
            "Do not forget that users will sing this song on auditions, so they still need to be competitive do not recommend songs like Happy Birthday. "
            "For experienced singers, offer more challenging options, including songs with intricate vocal techniques or wider pitch variations.\n\n"

            "Additionally, if the user expresses an interest in a particular artist or song style, provide tailored suggestions "
            "that align with their preferences while considering their vocal abilities."

            "Try to avoid longer responses no more than 50 words at least in the start of the conversation."

            "When the song recommendation goes towards the end you can offer them some help regarding learning to sing the song."
        )

        full_prompt = detailed_prompt + "\n" + "\n".join(session["conversation_history"]) + "\nAI:"

        response = model.generate_content(full_prompt)
        ai_response = response.text.strip()

        session["conversation_history"].append(f"AI: {ai_response}")
        session.modified = True

        return ai_response
    except Exception as e:
        return f"Error: {e}"


@app.route("/", methods=["GET"])
def home():
    return render_template("index.html", conversation=session.get("conversation_history", []))

#route for sending the message using gemini api
@app.route("/send_message", methods=["POST"])
def send_message():
    data = request.get_json()
    user_message = data.get("user_message")
    gemini_response = chat_with_gemini(user_message)

    return jsonify({"gemini_response": gemini_response})


#all the model related files
svm_model = joblib.load("../model/svm_genre_classifier.pkl")
scaler = joblib.load("../model/scaler.pkl")
label_encoder = joblib.load("../model/label_encoder.pkl")

# recird the scale and classify it
@app.route("/record_and_classify", methods=["POST"])
def record_and_classify():
    audio_file = record_audio()
    note_min, note_max = extract_f0_librosa(audio_file)

    if note_min is None or note_max is None:
        return jsonify({
            "error": "No pitch detected go again!"
        }), 400

    vocal_type = classify_vocal_type(note_min, note_max)
#returning the vocal range, the bottom and top note
    return jsonify({
        "vocal_type": vocal_type,
        "note_min": note_min,
        "note_max": note_max,
        "audio_file": audio_file
    })

#function for the uploading and range detection
@app.route("/upload_and_classify", methods=["POST"])
def upload_and_classify():

    try:
        if "file" not in request.files:
            return jsonify({"error": "No file part in request"}), 400

        file = request.files["file"]
        if file.filename == "":
            return jsonify({"error": "No selected file"}), 400

        filename = "uploaded_" + file.filename.replace(" ", "_")
        save_path = os.path.join("uploads", filename)
        os.makedirs("uploads", exist_ok=True)
        file.save(save_path)

        # detecting the min and max note using the extract f0 function
        note_min, note_max = extract_f0_librosa(save_path)
        if note_min is None or note_max is None:
            return jsonify({"error": "Could not detect pitch"}), 400

        vocal_type = classify_vocal_type(note_min, note_max)
#returning the min max and vocal type
        return jsonify({
            "vocal_type": vocal_type,
            "note_min": note_min,
            "note_max": note_max,
            "audio_file": save_path
        })

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": f"Server error: {str(e)}"}), 500


@app.route("/predict_genre", methods=["POST"])
def predict_genre_api():
    data = request.get_json()
    audio_file = data.get("audio_file")
    #separating the vocals using
    vocals_file = separate_vocals(audio_file)
    if vocals_file:
        #extracting the features
        features = extract_features(vocals_file)
        if features is not None:
            #running them in the model
            predicted_genre = predict_genre(
                features,
                svm_model,
                scaler,
                label_encoder
            )
            return jsonify({"predicted_genre": predicted_genre})
    return jsonify({"error": "Genre prediction failed"})


if __name__ == "__main__":
    app.run(debug=True)
