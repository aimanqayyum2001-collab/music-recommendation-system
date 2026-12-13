
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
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

# -----------------------------
# 2. LOAD DATASET
# -----------------------------


@st.cache_data
def load_data():
    BASE_DIR = Path(__file__).resolve().parent

    df = pd.read_csv(BASE_DIR / "cleaned_music_dataset (2).csv")

    df = df.loc[:, ~df.columns.str.contains("^Unnamed")]
    df = df.dropna(subset=["track_name", "artists"])
    df = df.drop_duplicates(subset=["track_name", "artists"])

    return df.reset_index(drop=True)


df = load_data()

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

# Check required columns
missing_features = [
    col for col in features if col not in df.columns
]

if missing_features:
    st.error(f"Missing columns: {missing_features}")
    st.stop()

# -----------------------------
# 4. TRAIN KNN MODEL
# -----------------------------

@st.cache_resource
def train_model(data):
    X = data[features].copy()

    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(X.median())

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = NearestNeighbors(
        n_neighbors=6,
        metric="cosine",
        algorithm="brute"
    )

    model.fit(X_scaled)

    return scaler, model, X_scaled

scaler, model, X_scaled = train_model(df)

# -----------------------------
# 5. SIDEBAR NAVIGATION
# -----------------------------

st.sidebar.title("🎵 Music System")

page = st.sidebar.radio(
    "Select Section",
    ["Dashboard", "Music Recommendation"]
)

# -----------------------------
# 6. DASHBOARD PAGE
# -----------------------------

if page == "Dashboard":

    st.title("🎵 Music Recommendation Dashboard")

    st.write(
        "Explore music dataset, artists, genres "
        "and audio features."
    )

    # KPI calculations
    total_songs = len(df)
    total_artists = df["artists"].nunique()
    total_genres = df["track_genre"].nunique()
    avg_popularity = df["popularity"].mean()

    # Display KPI cards
    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Songs", f"{total_songs:,}")
    c2.metric("Total Artists", f"{total_artists:,}")
    c3.metric("Total Genres", f"{total_genres:,}")
    c4.metric("Average Popularity", f"{avg_popularity:.2f}")

    st.divider()

    # Top popular songs
    st.subheader("⭐ Top 10 Popular Songs")

    top_songs = df.nlargest(10, "popularity")

    fig1 = px.bar(
        top_songs,
        x="track_name",
        y="popularity",
        color="popularity",
        title="Top 10 Songs by Popularity"
    )

    fig1.update_layout(xaxis_tickangle=-45)

    st.plotly_chart(fig1, use_container_width=True)

    # Genre chart
    st.subheader("🎼 Songs by Genre")

    genre_data = (
        df["track_genre"]
        .value_counts()
        .head(12)
        .reset_index()
    )

    genre_data.columns = ["Genre", "Number of Songs"]

    fig2 = px.bar(
        genre_data,
        x="Genre",
        y="Number of Songs",
        title="Top 12 Music Genres"
    )

    st.plotly_chart(fig2, use_container_width=True)

    # Popularity distribution
    st.subheader("📊 Popularity Distribution")

    fig3 = px.histogram(
        df,
        x="popularity",
        nbins=30,
        title="Distribution of Song Popularity"
    )

    st.plotly_chart(fig3, use_container_width=True)

    # Audio features
    st.subheader("🎧 Average Audio Features")

    audio_features = [
        "danceability",
        "energy",
        "speechiness",
        "acousticness",
        "instrumentalness",
        "liveness",
        "valence"
    ]

    avg_features = (
        df[audio_features]
        .mean()
        .reset_index()
    )

    avg_features.columns = ["Audio Feature", "Average Value"]

    fig4 = px.bar(
        avg_features,
        x="Audio Feature",
        y="Average Value",
        title="Average Music Audio Features"
    )

    st.plotly_chart(fig4, use_container_width=True)

    # Danceability vs Energy
    st.subheader("💃 Danceability vs Energy")

    sample_data = df.sample(
        min(1500, len(df)),
        random_state=42
    )

    fig5 = px.scatter(
        sample_data,
        x="danceability",
        y="energy",
        color="track_genre",
        title="Danceability and Energy Relationship"
    )

    st.plotly_chart(fig5, use_container_width=True)

    # Correlation heatmap
    st.subheader("🔥 Audio Features Correlation")

    corr = df[features].corr()

    fig6 = px.imshow(
        corr,
        text_auto=".2f",
        aspect="auto",
        title="Audio Features Correlation Heatmap"
    )

    st.plotly_chart(fig6, use_container_width=True)

    # Dataset preview
    st.subheader("📁 Dataset Preview")

    st.dataframe(df.head(10), use_container_width=True)


# -----------------------------
# 7. MUSIC RECOMMENDATION PAGE
# -----------------------------

elif page == "Music Recommendation":

    st.title("🎵 Music Recommendation System")

    st.write(
        "Enter your favourite song to find "
        "5 similar songs using KNN."
    )

    song_name = st.text_input("Enter Song Name")

    if st.button("Recommend Songs"):

        if song_name.strip() == "":
            st.warning("Please enter a song name.")

        else:

            matches = df[
                df["track_name"].str.strip().str.lower()
                == song_name.strip().lower()
            ]

            if matches.empty:

                st.error(
                    "Song not found in dataset! "
                    "Please enter an available song name."
                )

            else:

                song_index = matches.index[0]

                distances, indices = model.kneighbors(
                    X_scaled[song_index].reshape(1, -1),
                    n_neighbors=min(6, len(df))
                )

                results = []

                for distance, idx in zip(
                    distances[0],
                    indices[0]
                ):

                    if idx == song_index:
                        continue

                    similarity = max(0, (1 - distance) * 100)

                    results.append({
                        "Song Name": df.iloc[idx]["track_name"],
                        "Artist": df.iloc[idx]["artists"],
                        "Genre": df.iloc[idx]["track_genre"],
                        "Similarity (%)": round(similarity, 2)
                    })

                    if len(results) == 5:
                        break

                st.subheader("🎧 Recommended Songs")

                if results:
                    st.success("Recommendations generated successfully!")

                    result_df = pd.DataFrame(results)

                    st.dataframe(
                        result_df,
                        use_container_width=True,
                        hide_index=True
                    )
                else:
                    st.warning("No similar songs available.")



