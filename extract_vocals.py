import os
import subprocess

# input and output directories o
original_data = "data/genres_original/"
preprocessed_data = "GTZAN_vocals_GPU/"

# creating the output directory
os.makedirs(preprocessed_data)

#looping through all the genres
for genre in os.listdir(original_data):
    genre_folder = os.path.join(original_data, genre)
    if not os.path.isdir(genre_folder):
        continue
#Printing the current genre to check the progress since it is taking long time
    print(f"\n Processing genre: {genre}")
    for filename in os.listdir(genre_folder):
        if filename.endswith(".wav"):
            song_path = os.path.join(genre_folder, filename)

            song_folder = os.path.join(preprocessed_data, genre, filename)
            os.makedirs(song_folder)

            # Setting the output directory where the files with vocals and no vocals be saved
            hdemucs_output_dir = os.path.join(song_folder, "htdemucs")
            os.makedirs(hdemucs_output_dir)

            create_song_folder = os.path.splitext(filename)[0]

            # command to build and run the demucs model hdemucs a better version of the stanard demucs using gpu for faster processing
            command = f"demucs --model=hdemucs_mmi --two-stems=vocals --device=cuda -o {hdemucs_output_dir} {song_path}"
            subprocess.run(command, shell=True)

            print(f"Extracted vocals from {filename} into {hdemucs_output_dir}/{create_song_folder}/")

