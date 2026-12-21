

# -----------------------------
# 7. MUSIC RECOMMENDATION PAGE
# -----------------------------

elif page == "Music Recommendation":

    st.title("🎵 Music Recommendation System")

    st.write(
        "Search a song and get 5 recommendations "
        "based on mood, genre and audio features."
    )

    song_name = st.text_input("Enter Song Name")

    recommendation_type = st.selectbox(
        "Choose Recommendation Type",
        [
            "Automatic (Same Mood/Genre)",
            "Sad Songs",
            "Happy Songs",
            "Pop Songs",
            "Same Genre",
            "Similar Audio Features Only"
        ]
    )

    if st.button("Recommend Songs"):

        if song_name.strip() == "":
            st.warning("Please enter a song name.")

        else:

            matches = df[
                df["track_name"].astype(str).str.strip().str.lower()
                == song_name.strip().lower()
            ]

            if matches.empty:

                st.error(
                    "Song not found in dataset! "
                    "Please enter an available song name."
                )

            else:

                song_index = matches.index[0]
                song = df.iloc[song_index]

                # All songs except searched song
                candidates = df.drop(index=song_index)

                selected_type = recommendation_type

                # Automatic mood/genre detection
                if selected_type == "Automatic (Same Mood/Genre)":

                    if "pop" in str(song["track_genre"]).lower():
                        selected_type = "Pop Songs"

                    elif (
                        song["valence"] <= 0.35
                        and song["energy"] <= 0.55
                    ):
                        selected_type = "Sad Songs"

                    elif song["valence"] >= 0.65:
                        selected_type = "Happy Songs"

                    else:
                        selected_type = "Same Genre"

                # Sad songs filtering
                if selected_type == "Sad Songs":

                    candidates = candidates[
                        (candidates["valence"] <= 0.35)
                        & (candidates["energy"] <= 0.55)
                    ]

                # Happy songs filtering
                elif selected_type == "Happy Songs":

                    candidates = candidates[
                        candidates["valence"] >= 0.65
                    ]

                # Pop genre filtering
                elif selected_type == "Pop Songs":

                    candidates = candidates[
                        candidates["track_genre"].astype(str).str.contains(
                            "pop", case=False, na=False
                        )
                    ]

                # Same genre filtering
                elif selected_type == "Same Genre":

                    candidates = candidates[
                        candidates["track_genre"].astype(str).str.lower()
                        == str(song["track_genre"]).lower()
                    ]

                # Similar audio features only:
                # No extra filtering is applied.

                if candidates.empty:

                    st.warning(
                        "No songs found for this category. "
                        "Try another recommendation type."
                    )

                else:

                    candidate_indices = candidates.index.to_list()

                    number_of_songs = min(5, len(candidate_indices))

                    # Apply KNN to filtered songs
                    filtered_model = NearestNeighbors(
                        n_neighbors=number_of_songs,
                        metric="cosine",
                        algorithm="brute"
                    )

                    filtered_model.fit(
                        X_scaled[candidate_indices]
                    )

                    distances, indices = filtered_model.kneighbors(
                        X_scaled[song_index].reshape(1, -1)
                    )

                    results = []

                    for distance, position in zip(
                        distances[0], indices[0]
                    ):

                        actual_index = candidate_indices[position]

                        similarity = max(
                            0, (1 - distance) * 100
                        )

                        results.append({
                            "Song Name": df.iloc[actual_index]["track_name"],
                            "Artist": df.iloc[actual_index]["artists"],
                            "Genre": df.iloc[actual_index]["track_genre"],
                            "Similarity (%)": round(similarity, 2)
                        })

                    st.subheader("🎧 Recommended Songs")

                    st.info(
                        f"Recommendation category: {selected_type}"
                    )

                    if len(results) < 5:
                        st.warning(
                            f"Only {len(results)} matching songs "
                            "were available in this category."
                        )

                    st.success("Recommendations generated successfully!")

                    result_df = pd.DataFrame(results)

                    st.dataframe(
                        result_df,
                        use_container_width=True,
                        hide_index=True
                    )



