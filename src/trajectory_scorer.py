import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

try:
    from .trajectories import (
        FEATURES,
        FEATURE_RANGES,
        N_SONGS,
        get_trajectory,
        TRAJECTORIES,
        trajectory_targets,
    )
    from .transition_scorer import N_STARTING_SONGS, PLAYLIST_LENGTH
except ImportError:
    from trajectories import (
        FEATURES,
        FEATURE_RANGES,
        N_SONGS,
        get_trajectory,
        TRAJECTORIES,
        trajectory_targets,
    )
    from transition_scorer import N_STARTING_SONGS, PLAYLIST_LENGTH


def score_trajectory(
    candidates: pd.DataFrame,
    trajectory: dict,
    starting_songs: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, float]:
    lows = np.array([FEATURE_RANGES[f][0] for f in FEATURES])
    spans = np.array([FEATURE_RANGES[f][1] - FEATURE_RANGES[f][0] for f in FEATURES])

    if starting_songs is None:
        targets = trajectory_targets(trajectory, n_positions=N_SONGS)
    else:
        targets = trajectory_targets(
            trajectory,
            n_positions=PLAYLIST_LENGTH,
            starting_songs=starting_songs,
        )[N_STARTING_SONGS:]

    # Targets and candidate features are normalized to their feature ranges.
    targets_norm = (targets - lows) / spans

    # songs: shape (n_candidates, n_features), normalized the same way
    songs_norm = (candidates[FEATURES].to_numpy(dtype=float) - lows) / spans

    # cost[i, j] = mean absolute error between target position i and candidate j
    cost = np.abs(targets_norm[:, None, :] - songs_norm[None, :, :]).mean(axis=2)

    rows, cols = linear_sum_assignment(cost)  # one unique candidate per position

    playlist = candidates.iloc[cols].copy()
    playlist["trajectory_position"] = rows
    playlist["trajectory_error"] = cost[rows, cols]
    playlist = playlist.sort_values("trajectory_position").reset_index(drop=True)

    score = float(np.clip(1 - playlist["trajectory_error"].mean(), 0, 1))
    return playlist, score


def evaluate_all_trajectories(
    candidates: pd.DataFrame,
    starting_songs: pd.DataFrame | None = None,
) -> list[tuple[str, float, pd.DataFrame]]:
    if len(candidates) < N_SONGS:
        raise ValueError(
            f"Need at least {N_SONGS} unique candidates, got {len(candidates)}."
        )

    results = []
    for name, trajectory in TRAJECTORIES.items():
        playlist, score = score_trajectory(
            candidates,
            trajectory,
            starting_songs=starting_songs,
        )
        results.append((name, score, playlist))

    # Sort highest score first
    results.sort(key=lambda x: x[1], reverse=True)
    return results


def top_trajectories(
    trajectory_results: list[tuple[str, float, pd.DataFrame]],
    candidates: pd.DataFrame,
    n: int = 3,
    starting_songs: pd.DataFrame | None = None,
) -> list[tuple[str, float, pd.DataFrame]]:
    # Re-score using only the songs assigned under each top trajectory
    top = trajectory_results[:n]
    refined = []
    for name, score, playlist in top:
        trajectory = get_trajectory(name)
        rescored_playlist, rescored_score = score_trajectory(
            candidates,
            trajectory,
            starting_songs=starting_songs,
        )
        refined.append((name, rescored_score, rescored_playlist))
    return refined
