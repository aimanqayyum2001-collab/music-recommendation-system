
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import requests
import sqlite3
import hashlib
import secrets
from pathlib import Path

from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors

# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="AI Music Recommendation System",
    page_icon="🎵",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH =DATA_PATH = BASE_DIR / "cleaned_music_dataset (2).csv"
DB_PATH = BASE_DIR / "users.db"

FEATURES = [
    "danceability", "energy", "loudness",
    "speechiness", "acousticness", "instrumentalness",
    "liveness", "valence", "tempo"
]


# =====================================================
# 2. USER DATABASE AND PASSWORD SECURITY
# =====================================================

def get_connection():
    return sqlite3.connect(DB_PATH)


def create_user_table():
    with get_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                username TEXT PRIMARY KEY,
                salt TEXT NOT NULL,
                password_hash TEXT NOT NULL
            )
        """)


def hash_password(password, salt):
    return hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        bytes.fromhex(salt),
        200000
    ).hex()


def register_user(username, password):
    username = username.strip()

    if len(username) < 3:
        return False, "Username must contain at least 3 characters."

    if len(password) < 8:
        return False, "Password must contain at least 8 characters."

    salt = secrets.token_hex(16)
    password_hash = hash_password(password, salt)

    try:
        with get_connection() as conn:
            conn.execute(
                "INSERT INTO users (username, salt, password_hash) VALUES (?, ?, ?)",
                (username, salt, password_hash)
            )
        return True, "Account created successfully! Please login."

    except sqlite3.IntegrityError:
        return False, "This username already exists."


def verify_user(username, password):
    with get_connection() as conn:
        result = conn.execute(
            "SELECT salt, password_hash FROM users WHERE username = ?",
            (username.strip(),)
        ).fetchone()

    if result is None:
        return False

    salt, saved_hash = result
    entered_hash = hash_password(password, salt)

    return secrets.compare_digest(entered_hash, saved_hash)


create_user_table()


# =====================================================
# 3. SESSION STATE
# =====================================================

if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if "username" not in st.session_state:
    st.session_state.username = ""


# =====================================================
# 4. LOGIN AND SIGNUP PAGE
# =====================================================

def authentication_page():

    st.markdown(
        "<h1 style='text-align:center;'>🎵 AI Music Recommendation System</h1>",
        unsafe_allow_html=True
    )

    st.markdown(
        "<p style='text-align:center;'>Login or create an account to discover music!</p>",
        unsafe_allow_html=True
    )

    st.write("")

    left, center, right = st.columns([1, 1.5, 1])

    with center:
        tab_login, tab_signup = st.tabs(["🔐 Login", "📝 Sign Up"])

        with tab_login:
            st.subheader("Welcome Back!")

            with st.form("login_form"):
                username = st.text_input("Username")
                password = st.text_input(
                    "Password",
                    type="password"
                )

                login_button = st.form_submit_button(
                    "Login",
                    use_container_width=True
                )

            if login_button:
                if verify_user(username, password):
                    st.session_state.logged_in = True
                    st.session_state.username = username.strip()
                    st.rerun()
                else:
                    st.error("Incorrect username or password.")

        with tab_signup:
            st.subheader("Create Your Account")

            with st.form("signup_form"):
                new_username = st.text_input("Choose Username")
                new_password = st.text_input(
                    "Create Password",
                    type="password"
                )
                confirm_password = st.text_input(
                    "Confirm Password",
                    type="password"
                )

                signup_button = st.form_submit_button(
                    "Create Account",
                    use_container_width=True
                )

            if signup_button:
                if new_password != confirm_password:
                    st.error("Passwords do not match.")
                else:
                    success, message = register_user(
                        new_username,
                        new_password
                    )

                    if success:
                        st.success(message)
                    else:
                        st.error(message)


# =====================================================
# 5. LOAD AND CLEAN DATASET
# =====================================================

@st.cache_data
def load_data():

    df = pd.read_csv(DATA_PATH)

    df.columns = df.columns.str.strip()

    df = df.loc[
        :, ~df.columns.str.contains("^Unnamed", case=False)
    ]

    required_columns = [
        "track_name", "artists", "album_name",
        "track_genre"
    ] + FEATURES

    missing_columns = [
        col for col in required_columns if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            "Missing dataset columns: " + ", ".join(missing_columns)
        )

    df = df.dropna(subset=["track_name", "artists"]).copy()

    for col in FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df[FEATURES] = df[FEATURES].replace(
        [np.inf, -np.inf], np.nan
    )

    df[FEATURES] = df[FEATURES].fillna(
        df[FEATURES].median()
    )

    df = df.drop_duplicates(
        subset=["track_name", "artists"]
    ).reset_index(drop=True)

    return df


# =====================================================
# 6. ITUNES API: ALBUM ARTWORK AND SONG LINK
# =====================================================

@st.cache_data(show_spinner=False, ttl=3600)
def get_song_info(song, artist):

    try:
        response = requests.get(
            "https://itunes.apple.com/search",
            params={
                "term": f"{song} {artist}",
                "entity": "song",
                "limit": 1
            },
            timeout=8
        )

        response.raise_for_status()
        results = response.json().get("results", [])

        if results:
            item = results[0]

            return (
                item.get("artworkUrl100"),
                item.get("trackViewUrl")
            )

    except requests.RequestException:
        pass

    return None, None


# =====================================================
# 7. MUSIC RECOMMENDATION FUNCTION
# =====================================================

def recommend_songs(df, selected_index, mood):

    selected_song = df.loc[selected_index]
    candidates = df.drop(index=selected_index).copy()

    # Mood and genre filters
    if mood == "Happy Songs":
        candidates = candidates[
            candidates["valence"] >= 0.65
        ]

    elif mood == "Sad Songs":
        candidates = candidates[
            (candidates["valence"] <= 0.35) &
            (candidates["energy"] <= 0.55)
        ]

    elif mood == "Pop Songs":
        candidates = candidates[
            candidates["track_genre"].str.contains(
                "pop", case=False, na=False
            )
        ]

    elif mood == "Same Genre":
        candidates = candidates[
            candidates["track_genre"] ==
            selected_song["track_genre"]
        ]

    elif mood == "Automatic (Same Mood/Genre)":
        same_genre = candidates[
            candidates["track_genre"] ==
            selected_song["track_genre"]
        ]

        if len(same_genre) >= 5:
            candidates = same_genre

    if candidates.empty:
        return pd.DataFrame()

    # If fewer than five songs are available,
    # use all songs except the selected song.
    if len(candidates) < 5:
        candidates = df.drop(index=selected_index).copy()

    # Scale audio features
    scaler = StandardScaler()

    candidate_features = scaler.fit_transform(
        candidates[FEATURES]
    )

    selected_features = scaler.transform(
        selected_song[FEATURES].to_frame().T
    )

    # KNN with cosine distance
    knn = NearestNeighbors(
        n_neighbors=min(5, len(candidates)),
        metric="cosine",
        algorithm="brute"
    )

    knn.fit(candidate_features)

    distances, indices = knn.kneighbors(selected_features)

    recommendations = candidates.iloc[indices[0]].copy()

    recommendations["Similarity (%)"] = (
        (1 - distances[0]) * 100
    ).round(2)

    return recommendations


# =====================================================
# 8. MAIN MUSIC APPLICATION
# =====================================================

def music_application():

    try:
        df = load_data()
    except Exception as error:
        st.error(f"Dataset loading error: {error}")
        st.info(
            "Please keep cleaned_music_dataset.csv "
            "in the same folder as app.py."
        )
        return

    st.sidebar.title("🎵 Music System")

    st.sidebar.write(
        f"Welcome, **{st.session_state.username}**!"
    )

    page = st.sidebar.radio(
        "Navigation",
        ["Dashboard", "Music Recommendation"]
    )

    if st.sidebar.button("Logout", use_container_width=True):
        st.session_state.logged_in = False
        st.session_state.username = ""
        st.rerun()

    # -------------------------------------------------
    # DASHBOARD
    # -------------------------------------------------

    if page == "Dashboard":

        st.title("🎵 Music Recommendation System Dashboard")

        st.write(
            "Explore the music dataset and discover "
            "interesting music information."
        )

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Total Songs", f"{len(df):,}")
        col2.metric("Total Artists", df["artists"].nunique())
        col3.metric("Total Genres", df["track_genre"].nunique())

        if "popularity" in df.columns:
            avg_popularity = df["popularity"].mean()
            col4.metric(
                "Average Popularity",
                f"{avg_popularity:.2f}"
            )
        else:
            col4.metric("Audio Features", len(FEATURES))

        st.divider()

        st.subheader("🎼 Top Genres")

        genre_counts = (
            df["track_genre"]
            .value_counts()
            .head(10)
            .reset_index()
        )

        genre_counts.columns = ["Genre", "Songs"]

        fig1 = px.bar(
            genre_counts,
            x="Genre",
            y="Songs",
            title="Top 10 Genres"
        )

        st.plotly_chart(fig1, use_container_width=True)

        if "popularity" in df.columns:
            st.subheader("⭐ Top Popular Songs")

            top_songs = df.nlargest(10, "popularity")[
                ["track_name", "artists", "popularity"]
            ]

            st.dataframe(
                top_songs,
                use_container_width=True,
                hide_index=True
            )

        st.subheader("🎧 Audio Features Overview")

        feature_means = (
            df[FEATURES].mean()
            .reset_index()
        )

        feature_means.columns = ["Audio Feature", "Average Value"]

        fig2 = px.bar(
            feature_means,
            x="Audio Feature",
            y="Average Value",
            title="Average Audio Features"
        )

        st.plotly_chart(fig2, use_container_width=True)

        st.subheader("📋 Dataset Preview")

        st.dataframe(
            df.head(10),
            use_container_width=True
        )

    # -------------------------------------------------
    # MUSIC RECOMMENDATION
    # -------------------------------------------------

    elif page == "Music Recommendation":

        st.title("🎶 Music Recommendation")

        st.write(
            "Enter a song name and select a mood "
            "to find similar songs."
        )

        song_name = st.text_input(
            "🔍 Enter Song Name",
            placeholder="Example: Shape of You"
        )

        mood = st.selectbox(
            "Select Recommendation Type",
            [
                "Audio Features Only",
                "Happy Songs",
                "Sad Songs",
                "Pop Songs",
                "Same Genre",
                "Automatic (Same Mood/Genre)"
            ]
        )

        if st.button("Recommend Songs", type="primary"):

            if not song_name.strip():
                st.warning("Please enter a song name.")

            else:
                matches = df[
                    df["track_name"].str.contains(
                        song_name.strip(),
                        case=False,
                        na=False,
                        regex=False
                    )
                ]

                if matches.empty:
                    st.error("Song not found in dataset.")

                else:
                    selected_index = matches.index[0]
                    selected_song = df.loc[selected_index]

                    st.success(
                        f"Selected Song: {selected_song['track_name']} "
                        f"by {selected_song['artists']}"
                    )

                    st.write(
                        f"**Genre:** {selected_song['track_genre']}"
                    )

                    recommendations = recommend_songs(
                        df,
                        selected_index,
                        mood
                    )

                    if recommendations.empty:
                        st.warning(
                            "No recommendations found for this selection."
                        )

                    else:
                        st.subheader("🎵 Recommended Songs")

                        for number, (_, song) in enumerate(
                            recommendations.iterrows(), start=1
                        ):

                            artwork, song_link = get_song_info(
                                song["track_name"],
                                song["artists"]
                            )

                            image_col, info_col = st.columns(
                                [1, 4]
                            )

                            with image_col:
                                if artwork:
                                    st.image(
                                        artwork,
                                        use_container_width=True
                                    )
                                else:
                                    st.write("🎵")

                            with info_col:
                                st.markdown(
                                    f"**{number}. {song['track_name']}**"
                                )

                                st.write(
                                    f"Artist: {song['artists']}"
                                )

                                st.write(
                                    f"Genre: {song['track_genre']}"
                                )

                                st.write(
                                    f"Similarity: "
                                    f"{song['Similarity (%)']}%"
                                )

                                if song_link:
                                    st.markdown(
                                        f"[🎧 Listen to Song]({song_link})"
                                    )

                            st.divider()

                        st.caption(
                            "Similarity percentage is calculated "
                            "from cosine distance. It is not model accuracy."
                        )


# =====================================================
# 9. APPLICATION START
# =====================================================

if not st.session_state.logged_in:
    authentication_page()
else:
    music_application()
