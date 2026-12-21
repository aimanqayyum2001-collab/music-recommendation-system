
import streamlit as st
import pandas as pd
import numpy as np
import requests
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
    "Discover 5 similar songs based on your favourite song and mood."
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
            "Dataset CSV file not found in GitHub repository."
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
# 3. SELECT AUDIO FEATURES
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

missing_features = [
    feature for feature in features
    if feature not in df.columns
]

if missing_features:
    st.error(f"Missing features: {missing_features}")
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
# 6. GET SONG IMAGE AND LINK
# -----------------------------

@st.cache_data(show_spinner=False)
def get_song_details(song_name, artist_name):

    try:

        response = requests.get(
            "https://itunes.apple.com/search",
            params={
                "term": f"{song_name} {artist_name}",
                "entity": "song",
                "limit": 10
            },
            timeout=10
        )

        response.raise_for_status()

        results = response.json().get("results", [])

        if not results:
            return None, None

        # Find closest song and artist match
        song_lower = song_name.strip().lower()
        artist_lower = artist_name.strip().lower()

        for item in results:

            api_song = item.get(
                "trackName", ""
            ).lower()

            api_artist = item.get(
                "artistName", ""
            ).lower()

            if (
                song_lower == api_song
                and artist_lower == api_artist
            ):

                image = item.get(
                    "artworkUrl100", ""
                )

                link = item.get(
                    "trackViewUrl", ""
                )

                # Get larger album artwork
                if image:
                    image = image.replace(
                        "100x100bb",
                        "600x600bb"
                    )

                return image, link

        # If exact match is unavailable,
        # use first search result
        item = results[0]

        image = item.get(
            "artworkUrl100", ""
        )

        link = item.get(
            "trackViewUrl", ""
        )

        if image:
            image = image.replace(
                "100x100bb",
                "600x600bb"
            )

        return image, link

    except Exception:
        return None, None


# -----------------------------
# 7. RECOMMENDATION FUNCTION
# -----------------------------

def recommend_songs(song_name, mood):

    matches = df[
        df["track_name"].str.contains(
            song_name,
            case=False,
            na=False,
            regex=False
        )
    ]

    if matches.empty:

        return None, "Song not found in dataset!"

    song_index = matches.index[0]

    selected_song = df.loc[song_index]

    candidates = df.drop(
        index=song_index
    )

    # Mood filtering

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

    # If fewer than 5 songs are found,
    # use all available songs
    if len(candidates) < 5:

        candidates = df.drop(
            index=song_index
        )

    candidate_indices = candidates.index.to_numpy()

    candidate_features = scaled_features[
        candidate_indices
    ]

    number_of_neighbors = min(
        5,
        len(candidate_indices)
    )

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

    recommendations = df.loc[
        recommended_indices
    ].copy()

    recommendations["Similarity"] = (
        (1 - distances[0]) * 100
    ).round(2)

    return recommendations, None


# -----------------------------
# 8. SIDEBAR MENU
# -----------------------------

st.sidebar.title("🎵 Music Menu")

menu = st.sidebar.radio(
    "Select Page",
    [
        "Dashboard",
        "Music Recommendation"
    ]
)


# -----------------------------
# 9. DASHBOARD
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

    st.subheader("Audio Features Used")

    st.write(features)


# -----------------------------
# 10. MUSIC RECOMMENDATION PAGE
# -----------------------------

elif menu == "Music Recommendation":

    st.header("🎧 Find Your Favourite Music")

    st.write(
        "Enter your favourite song and select your preferred mood."
    )

    song_name = st.text_input(
        "Enter Song Name",
        placeholder="Example: Blue Eyes"
    )

    mood = st.selectbox(
        "Choose Your Music Mood",
        [
            "Automatic (Same Mood/Genre)",
            "Happy Songs",
            "Sad Songs",
            "Pop Songs",
            "Same Genre",
            "Audio Features Only"
        ]
    )

    if st.button("🎵 Recommend 5 Songs"):

        if not song_name.strip():

            st.warning("Please enter a song name.")

        else:

            with st.spinner("Finding similar songs..."):

                recommendations, error = recommend_songs(
                    song_name.strip(),
                    mood
                )

            if error:

                st.error(error)

            else:

                st.success(
                    "5 similar songs recommended successfully!"
                )

                st.subheader("🎵 Your Recommended Songs")

                # Display each recommended song
                for index, row in recommendations.reset_index(
                    drop=True
                ).iterrows():

                    song = str(row["track_name"])
                    artist = str(row["artists"])

                    image, link = get_song_details(
                        song,
                        artist
                    )

                    st.divider()

                    col1, col2 = st.columns(
                        [1, 3]
                    )

                    with col1:

                        if image:

                            st.image(
                                image,
                                use_container_width=True
                            )

                        else:

                            st.write("🎵 Image unavailable")

                    with col2:

                        st.markdown(
                            f"### {index + 1}. {song}"
                        )

                        st.write(
                            f"🎤 Artist: {artist}"
                        )

                        st.write(
                            f"🎼 Genre: {row['track_genre']}"
                        )

                        st.write(
                            f"⭐ Similarity: {row['Similarity']}%"
                        )

                        if link:

                            st.markdown(
                                f"[▶ Listen to Song / Open Website]({link})"
                            )

                        else:

                            st.write(
                                "Song link is currently unavailable."
                            )

                # Average similarity
                average_similarity = recommendations[
                    "Similarity"
                ].mean()

                st.divider()

                st.metric(
                    "Average Similarity Score",
                    f"{average_similarity:.2f}%"
                )


# -----------------------------
# 11. SIDEBAR PROJECT DETAILS
# -----------------------------

st.sidebar.divider()

st.sidebar.info(
    "AI Music Recommendation System\n\n"
    "Algorithm: K-Nearest Neighbors (KNN)\n\n"
    "Similarity: Cosine Distance\n\n"
    "Recommendations: 5 Songs"
)

