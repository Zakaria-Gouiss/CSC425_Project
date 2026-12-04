# inital ML model (KNN) to find musically similar songs to initial 3
# gridsearch to find best parameters for KNN model
# plotting the results of the KNN model to visualize the neighbors of the starting songs
from sklearn.neighbors import NearestNeighbors
import matplotlib.pyplot as plt
from sklearn.model_selection import GridSearchCV
try:
    from .data_loader import load_dataset
    from .preprocessing import clean_data, select_features, scale_features
except ImportError:
    from data_loader import load_dataset
    from preprocessing import clean_data, select_features, scale_features
import pandas as pd
import os
import numpy as np
import joblib # we will use this to export our model

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

audio_features = [
    "danceability",
    "energy",
    "loudness",
    "speechiness",
    "acousticness",
    "instrumentalness",
    "liveness",
    "valence",
    "tempo",
]

def genre_match_score(estimator, X, y):
    # k+1 because the closest neighbor is the song itself, which we skip
    _, indices = estimator.kneighbors(X, n_neighbors=11)
    neighbor_genres = y[indices[:, 1:]]
    return (neighbor_genres == y[:, None]).mean()


def build_candidate_model(
    cleaned_tracks: pd.DataFrame,
    scaled_features: pd.DataFrame,
    random_state: int = 42,
) -> tuple[NearestNeighbors, pd.DataFrame, dict]:
    """Tune and fit the KNN model, and select the three starting songs."""
    starting_songs = cleaned_tracks.sample(n=3, random_state=random_state)
    genres = cleaned_tracks["track_genre"]
    tuning_sample = scaled_features.sample(
        n=min(5000, len(scaled_features)),
        random_state=random_state,
    )
    tuning_genres = genres.loc[tuning_sample.index].to_numpy()

    grid_search = GridSearchCV(
        estimator=NearestNeighbors(n_neighbors=10),
        param_grid={"metric": ["euclidean", "manhattan", "cosine", "chebyshev"]},
        scoring=genre_match_score,
        cv=[(np.arange(len(tuning_sample)), np.arange(len(tuning_sample)))],
    )
    grid_search.fit(tuning_sample, tuning_genres)

    optimized_knn = NearestNeighbors(n_neighbors=10, **grid_search.best_params_)
    optimized_knn.fit(scaled_features)

    model_dir = PROJECT_ROOT / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(optimized_knn, model_dir / "optimized_knn.pkl")

    tuning_summary = {
        "baseline": NearestNeighbors().get_params(),
        "best": grid_search.best_params_,
        "score": grid_search.best_score_,
    }
    return optimized_knn, starting_songs, tuning_summary


def find_similar_songs(
    model,
    starting_songs: pd.DataFrame,
    cleaned_tracks: pd.DataFrame,
    scaled_features: pd.DataFrame,
    n_candidates: int = 15
) -> pd.DataFrame:

    distances_by_index = {}

    # Exclude all three starting songs from the candidate pool.
    seed_indices = {
        cleaned_tracks.index.get_loc(song_index)
        for song_index in starting_songs.index
    }

    for _, song in starting_songs.iterrows():
        song_index = cleaned_tracks.index.get_loc(song.name)

        distances, indices = model.kneighbors(
            scaled_features.iloc[[song_index]],
            n_neighbors=min(n_candidates + 1, len(cleaned_tracks))
        )

        for idx, distance in zip(indices[0], distances[0]):
            if idx in seed_indices:
                continue

            # If a song is close to multiple seeds, keep its
            # shortest distance to any starting song.
            if (
                idx not in distances_by_index
                or distance < distances_by_index[idx]
            ):
                distances_by_index[idx] = distance

    # Sort candidates from closest to farthest.
    sorted_indices = sorted(
        distances_by_index,
        key=lambda idx: distances_by_index[idx]
    )

    candidates = cleaned_tracks.iloc[sorted_indices].copy()
    candidates["knn_distance"] = [
        distances_by_index[idx] for idx in sorted_indices
    ]

    return candidates

def plot_nearest_neighbors(
    starting_song: pd.Series,
    cleaned_tracks: pd.DataFrame,
    optimized_neighbors: pd.DataFrame
):
    plt.figure(figsize=(14, 9))

    plt.scatter(
        cleaned_tracks["danceability"],
        cleaned_tracks["energy"],
        label="Full catalog",
        alpha=0.08,
        s=8
    )

    plt.scatter(
        optimized_neighbors["danceability"],
        optimized_neighbors["energy"],
        label="Optimized KNN",
        marker="^",
        s=110
    )

    plt.scatter(
        starting_song["danceability"],
        starting_song["energy"],
        label="Starting song",
        marker="*",
        s=350
    )

    for _, song in optimized_neighbors.iterrows():
        plt.annotate(
            song["track_name"],
            (song["danceability"], song["energy"]),
            fontsize=7
        )

    plt.xlabel("Danceability")
    plt.ylabel("Energy")
    plt.title(f"Nearest Neighbors of {starting_song['track_name']}")
    plt.xlim(-0.05, 1.05)
    plt.ylim(-0.05, 1.05)
    plt.legend()
    plt.tight_layout()
    plt.show()




