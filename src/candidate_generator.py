# inital ML model (KNN) to find musically similar songs to initial 3
# gridsearch to find best parameters for KNN model
# plotting the results of the KNN model to visualize the neighbors of the starting songs
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.metrics import pairwise_distances
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import NearestNeighbors

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def genre_match_score(estimator, X, y):
    # k+1 because the closest neighbor is the song itself, which we skip
    _, indices = estimator.kneighbors(X, n_neighbors=11)
    neighbor_genres = y[indices[:, 1:]]
    return (neighbor_genres == y[:, None]).mean()


def build_candidate_model(
    cleaned_tracks: pd.DataFrame,
    scaled_features: pd.DataFrame,
    random_state: int | None = 42,
    starting_song_ids: list[str] | None = None,
) -> tuple[NearestNeighbors, pd.DataFrame, dict]:
    """Tune and fit the KNN model, and select the three starting songs."""
    if starting_song_ids is None:
        starting_songs = cleaned_tracks.sample(n=3, random_state=random_state)
    else:
        if len(starting_song_ids) != 3:
            raise ValueError("Exactly three starting track IDs are required.")
        if len(set(starting_song_ids)) != 3:
            raise ValueError("Starting track IDs must be unique.")

        selected_indices = []
        for track_id in starting_song_ids:
            matches = cleaned_tracks.index[
                cleaned_tracks["track_id"] == track_id
            ].tolist()
            if not matches:
                raise ValueError(f"Starting track ID was not found: {track_id}")
            if len(matches) > 1:
                raise ValueError(
                    f"Starting track ID {track_id!r} matches multiple rows."
                )
            selected_indices.append(matches[0])
        starting_songs = cleaned_tracks.loc[selected_indices]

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
    n_candidates: int = 15,
) -> pd.DataFrame:

    candidate_indices = set()
    seed_positions = []

    seed_indices = {
        cleaned_tracks.index.get_loc(song_index) for song_index in starting_songs.index
    }

    for _, song in starting_songs.iterrows():
        song_index = cleaned_tracks.index.get_loc(song.name)
        seed_positions.append(song_index)

        _, indices = model.kneighbors(
            scaled_features.iloc[[song_index]],
            n_neighbors=min(n_candidates + 1, len(cleaned_tracks)),
        )
        candidate_indices.update(idx for idx in indices[0] if idx not in seed_indices)

    sorted_indices = np.asarray(sorted(candidate_indices), dtype=int)
    if len(sorted_indices) == 0:
        return cleaned_tracks.iloc[[]].assign(knn_distance=pd.Series(dtype=float))

    seed_distances = pairwise_distances(
        scaled_features.iloc[seed_positions],
        scaled_features.iloc[sorted_indices],
        metric=model.metric,
        **(model.metric_params or {}),
    )
    recent_distance = seed_distances[-1]
    context_distance = (
        seed_distances[:-1].min(axis=0) if len(seed_distances) > 1 else recent_distance
    )
    combined_distances = 0.75 * recent_distance + 0.25 * context_distance
    order = np.argsort(combined_distances)
    sorted_indices = sorted_indices[order]
    sorted_distances = combined_distances[order]

    candidates = cleaned_tracks.iloc[sorted_indices].copy()
    candidates["knn_distance"] = sorted_distances

    return candidates


def plot_nearest_neighbors(
    starting_song: pd.Series,
    cleaned_tracks: pd.DataFrame,
    optimized_neighbors: pd.DataFrame,
):
    plt.figure(figsize=(14, 9))

    plt.scatter(
        cleaned_tracks["danceability"],
        cleaned_tracks["energy"],
        label="Full catalog",
        alpha=0.08,
        s=8,
    )

    plt.scatter(
        optimized_neighbors["danceability"],
        optimized_neighbors["energy"],
        label="Optimized KNN",
        marker="^",
        s=110,
    )

    plt.scatter(
        starting_song["danceability"],
        starting_song["energy"],
        label="Starting song",
        marker="*",
        s=350,
    )

    for _, song in optimized_neighbors.iterrows():
        plt.annotate(
            song["track_name"], (song["danceability"], song["energy"]), fontsize=7
        )

    plt.xlabel("Danceability")
    plt.ylabel("Energy")
    plt.title(f"Nearest Neighbors of {starting_song['track_name']}")
    plt.xlim(-0.05, 1.05)
    plt.ylim(-0.05, 1.05)
    plt.legend()
    plt.tight_layout()
    plt.show()
