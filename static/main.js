$(document).ready(function () {
  let lastRecordedFile = "";
//vocal range section
  $("#recordButton").click(function () {
    $("#vocalResult").text("Recording in progress. Please sing your highest and lowest notes.");
    $.post("/record_and_classify", function (response) {
      lastRecordedFile = response.audio_file;
      if (response.error) {
        $("#vocalResult").html(response.error);
      } else {
        $("#vocalResult").html(
          " Vocal Type: <strong>" + response.vocal_type + "</strong><br>" +
          " Range: " + response.note_min + " – " + response.note_max
        );
      }
    });
  });
//predict the genre section
  $("#predictGenre").click(function () {
    if (!lastRecordedFile) {
      alert("Please record your voice first!");
      return;
    }

    $("#genreResult").text("Processing genre prediction");
    fetch("/predict_genre", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ "audio_file": lastRecordedFile })
    })
      .then(response => response.json())
      .then(data => {
        if (data.predicted_genre) {
          $("#genreResult").text("Predicted Genre: " + data.predicted_genre);
        } else {
          $("#genreResult").text("Error: " + data.error);
        }
      });
  });

  $("#uploadAndClassify").click(function () {
    const fileInput = $("#uploadInput");
    fileInput.val("");
    fileInput.click();
  });

  $("#uploadInput").on("change", function () {
    const fileInput = this;
    if (!fileInput.files.length) return;

    const formData = new FormData();
    formData.append("file", fileInput.files[0]);
    $("#uploadResult").text("Uploading...");

    fetch("/upload_and_classify", { method: "POST", body: formData })
      .then((res) => res.json())
      .then((data) => {
        if (data.error) {
          $("#uploadResult").text(data.error);
        } else {
          lastRecordedFile = data.audio_file;
          $("#uploadResult").html(
            `Vocal Type: <strong>${data.vocal_type}</strong><br>Range: ${data.note_min} – ${data.note_max}<br>`
          );
        }
      })
      .catch((err) => {
        $("#uploadResult").text(" Upload failed.");
        console.error("Upload error:", err);
      });
  });
//spotify section
  $("#searchSong").click(function () {
    let songName = $("#songName").val();
    let artistName = $("#artistName").val();

    if (!songName) {
      alert("Enter a song name!");
      return;
    }

    $("#spotifyResult").text("Searching Spotify...");
    fetch("/search_song", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ "song_name": songName, "artist_name": artistName })
    })
      .then(response => response.json())
      .then(data => {
        if (data.name) {
          $("#spotifyResult").html(
            "<strong>Song:</strong> " + data.name +
            "<br><strong>Artist:</strong> " + data.artist +
            "<br><a href='" + data.spotify_url + "' target='_blank'>Listen on Spotify</a>"
          );
        } else {
          $("#spotifyResult").text("Error: " + data.error);
        }
      });
  });
//section for the chatbot
  $("#sendMessage").click(function () {
    let userMessage = $("#userInput").val();
    if (!userMessage) {
      alert("Please enter a message!");
      return;
    }

    $("#chatbox").append("<p><strong>You:</strong> " + userMessage + "</p>");
    $("#userInput").val("");

    fetch("/send_message", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ "user_message": userMessage })
    })
      .then(response => response.json())
      .then(data => {
        $("#chatbox").append("<p><strong>SingBot:</strong> " + data.gemini_response + "</p>");
      });
  });
  $("#userInput").keypress(function (e) {
  if (e.which === 13) {
    e.preventDefault();
    $("#sendMessage").click();
  }
});
});
