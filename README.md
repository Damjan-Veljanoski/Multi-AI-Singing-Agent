## How to install Run the Project Locally

1. Clone the Repository
```bash

git clone https://git.cs.bham.ac.uk/projects-2024-25/dxv272
cd dxv272

```
### 2. Set Up a Virtual Environment

```bash
python -m venv .venv
.venv\Scripts\activate    # For Windows
pip install -r requirements.txt
```
### 3. Use the created `.env` File for API Keys

To run the app successfuly, you need to get api keys for spotify and gemini and plave them in the`.env` file in your root project directory to store your secret API keys and credentials.

### 5. How to Get API Keys

#### Spotify API
1. Visit [Spotify Developer Dashboard](https://developer.spotify.com/dashboard/)
2. Log in and create a new app
3. Copy your **Client ID** and **Client Secret**
4. Paste them into the `.env` file

#### Gemini API (Google AI)
1. Go to [Gemini API Console](https://makersuite.google.com/app/apikey)
2. Generate an API key
3. Copy and paste it into the `.env` file


