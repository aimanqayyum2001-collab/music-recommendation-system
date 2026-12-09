
import streamlit as st
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors

st.title("🎵 Music Recommendation System")
st.write("Enter a song name to find 5 similar songs.")

@st.cache_data
def load_data():
    return pd.read_csv("cleaned_music_dataset (1).csv")

df = load_data()

features = [
    'danceability', 'energy', 'loudness',
    'speechiness', 'acousticness',
    'instrumentalness', 'liveness',
    'valence', 'tempo'
]

scaler = StandardScaler()
X = scaler.fit_transform(df[features])

model = NearestNeighbors(
    n_neighbors=6, metric='cosine'
)
model.fit(X)

song = st.text_input("Enter Song Name")

if st.button("Recommend Songs"):
    matches = df[
        df['track_name'].str.contains(
            song, case=False, na=False
        )
    ]

    if len(matches) == 0:
        st.error("Song not found!")
    else:
        index = matches.index[0]
        distances, indices = model.kneighbors(
            X[[df.index.get_loc(index)]]
        )

        result = df.iloc[indices[0][1:6]]

        st.subheader("Recommended Songs")
        st.dataframe(
            result[['track_name', 'artists']]
        )
