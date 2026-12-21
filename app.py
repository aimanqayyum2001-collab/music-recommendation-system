
import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors

# -----------------------------
# 1. PAGE CONFIGURATION
# -----------------------------

st.set_page_config(
    page_title="Music Recommendation System",
    page_icon="🎵",
    layout="wide"
)

st.title("🎵 AI Based Music Recommendation System")
st.write(
    "Find 5 similar songs based on your favourite song and mood."
)

# -----------------------------
# 2. LOAD DATASET
# -----------------------------

@st.cache_data
def load_data():

    folder = Path(__file__).resolve().parent

    possible_files = [
        folder / "cleaned_music_dataset (2).csv",
        folder / "cleaned_music_dataset.csv"
    ]

    file_path = next(
        (p for p in possible_files if p.exists()),
        None
    )

    if file_path is None:
        raise FileNotFoundError(
            "Music dataset CSV file not found in repository."
        )

    data = pd.read_csv(file_path)

    data = data.dropna(
        subset=["track_name", "artists"]
    )

    data = data.drop_duplicates(
        subset=["track_name", "artists"]
    )

    data = data.reset_index(drop=True)

    return data


try:
    df = load_data()
except Exception as e:
    st.error(f"Dataset loading error: {e}")
    st.stop()

# -----------------------------
# 3. AUDIO FEATURES
# -----------------------------

features = [
    "danceability",
    "energy",
    "loudness",
    "speechiness",
    "acousticness",
    "instrumentalness",
    "liveness",
    "valence",
    "tempo"
]

missing = [f for f in features if f not in df.columns]

if missing:
    st.error(f"Missing audio features: {missing}")
    st.stop()

# -----------------------------
# 4. DATA PREPROCESSING
# -----------------------------

df[features] = df[features].apply(
    pd.to_numeric,
    errors="coerce"
)

df[features] = df[features].replace(
    [np.inf, -np.inf],
    np.nan
)

df[features] = df[features].fillna(
    df[features].median()
)

scaler = StandardScaler()

scaled_features = scaler.fit_transform(
    df[features]
)

# -----------------------------
# 5. KNN MODEL
# -----------------------------

knn = NearestNeighbors(
    n_neighbors=6,
    metric="cosine",
    algorithm="brute"
)

knn.fit(scaled_features)

# -----------------------------
# 6. RECOMMENDATION FUNCTION
# -----------------------------

def recommend_songs(song_name, mood):

    matches = df[
        df["track_name"].str.contains(
            song_name,
            case=False,
            na=False
        )
    ]

    if matches.empty:
        return None, "Song not found in dataset!"

    # Select first matching song
    song_index = matches.index[0]

    selected_song = df.loc[song_index]

    # Candidate songs
    candidates = df.drop(index=song_index)

    # Mood and genre filtering
    if mood == "Sad Songs":

        candidates = candidates[
            (candidates["valence"] <= 0.35) &
            (candidates["energy"] <= 0.55)
        ]

    elif mood == "Happy Songs":

        candidates = candidates[
            candidates["valence"] >= 0.65
        ]

    elif mood == "Pop Songs":

        candidates = candidates[
            candidates["track_genre"].str.contains(
                "pop",
                case=False,
                na=False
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

    # Audio Features Only means no mood/genre filter

    # If filtered songs are insufficient, use all songs
    if len(candidates) < 5:
        candidates = df.drop(index=song_index)

    candidate_indices = candidates.index.to_numpy()

    candidate_features = scaled_features[
        candidate_indices
    ]

    # KNN on candidate songs
    number_of_neighbors = min(5, len(candidates))

    local_knn = NearestNeighbors(
        n_neighbors=number_of_neighbors,
        metric="cosine",
        algorithm="brute"
    )

    local_knn.fit(candidate_features)

    query_features = scaled_features[
        [song_index]
    ]

    distances, indices = local_knn.kneighbors(
        query_features
    )

    recommended_indices = candidate_indices[
        indices[0]
    ]

    result = df.loc[
        recommended_indices
    ].copy()

    result["Similarity"] = (
        (1 - distances[0]) * 100
    ).round(2)

    return result, None


# -----------------------------
# 7. SIDEBAR NAVIGATION
# -----------------------------

st.sidebar.title("🎵 Music Menu")

menu = st.sidebar.radio(
    "Select Page",
    ["Dashboard", "Music Recommendation"]
)

# -----------------------------
# 8. DASHBOARD
# -----------------------------

if menu == "Dashboard":

    st.header("📊 Music Dataset Dashboard")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Songs",
        f"{len(df):,}"
    )

    col2.metric(
        "Total Artists",
        f"{df['artists'].nunique():,}"
    )

    col3.metric(
        "Total Genres",
        f"{df['track_genre'].nunique():,}"
    )

    st.subheader("Dataset Preview")

    st.dataframe(
        df.head(10),
        use_container_width=True
    )

    st.subheader("Top 10 Music Genres")

    genre_counts = (
        df["track_genre"]
        .value_counts()
        .head(10)
    )

    st.bar_chart(genre_counts)

    st.subheader("Audio Features")

    st.write(features)

# -----------------------------
# 9. MUSIC RECOMMENDATION
# -----------------------------

elif menu == "Music Recommendation":

    st.header("🎧 Find Your Favourite Music")

    st.write(
        "Enter a song name and select your preferred mood."
    )

    song_name = st.text_input(
        "Enter Song Name",
        placeholder="Example: Blue Eyes"
    )

    mood = st.selectbox(
        "Choose Your Music Mood",
        [
            "Automatic (Same Mood/Genre)",
            "Sad Songs",
            "Happy Songs",
            "Pop Songs",
            "Same Genre",
            "Audio Features Only"
        ]
    )

    if st.button("Recommend 5 Songs"):

        if song_name.strip() == "":
            st.warning("Please enter a song name.")

        else:

            recommendations, error = recommend_songs(
                song_name.strip(),
                mood
            )

            if error:
                st.error(error)

            else:

                st.success(
                    f"5 songs recommended for: {song_name}"
                )

                st.subheader("🎵 Recommended Songs")

                display_columns = [
                    "track_name",
                    "artists",
                    "track_genre",
                    "Similarity"
                ]

                st.dataframe(
                    recommendations[
                        display_columns
                    ].reset_index(drop=True),
                    use_container_width=True
                )

                st.caption(
                    "Recommendations are based on audio features "
                    "and your selected mood or genre."
                )

                average_similarity = recommendations[
                    "Similarity"
                ].mean()

                st.metric(
                    "Average Similarity Score",
                    f"{average_similarity:.2f}%"
                )

st.sidebar.divider()

st.sidebar.info(
    "AI Music Recommendation System\n\n"
    "Algorithm: K-Nearest Neighbors (KNN)\n\n"
    "Similarity: Cosine Distance"
)

