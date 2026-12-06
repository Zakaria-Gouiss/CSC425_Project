import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

try:
    from .genre_scorer import genre_compatibility
    from .trajectories import (
        FEATURES,
        FEATURE_RANGES,
        get_trajectory,
        trajectory_targets,
    )
except ImportError:
    from genre_scorer import genre_compatibility
    from trajectories import (
        FEATURES,
        FEATURE_RANGES,
        get_trajectory,
        trajectory_targets,
    )

# Playlist configuration
PLAYLIST_LENGTH = 20
N_STARTING_SONGS = 3
N_ADDITIONAL_SONGS = PLAYLIST_LENGTH - N_STARTING_SONGS
N_PLAYLISTS = 5
# Number of randomized candidate pools to evaluate per trajectory.
VARIANTS_PER_TRAJECTORY = 100
# Weighted playlist scoring algorithm
WEIGHTS = {
    "trajectory": 0.35,
    "genre": 0.25,
    "transition": 0.40,
}
# Audio features used to measure transition smoothness.
TRANSITION_FEATURES = [
    "energy",
    "danceability",
    "valence",
    "loudness",
    "speechiness",
    "acousticness",
    "instrumentalness",
    "liveness",
]

FEATURE_TRANSITION_SCALES = {
    "energy": 1.0,
    "danceability": 1.0,
    "valence": 1.0,
    "loudness": 20.0,
    "speechiness": 1.0,
    "acousticness": 1.0,
    "instrumentalness": 1.0,
    "liveness": 1.0,
}
TEMPO_TRANSITION_SCALE = 24.0
WEAKEST_TRANSITION_WEIGHT = 0.30
KEY_CIRCLE_POSITION = {key: (key * 7) % 12 for key in range(12)}


def _find_column(df: pd.DataFrame, names: list[str]) -> str:
    """Find a column using possible column names."""
    for name in names:
        if name in df.columns:
            return name
    raise ValueError(f"Could not find any of these columns: {names}")


def _track_identity(df: pd.DataFrame) -> pd.Series:
    """Create a track identifier for deduplication."""

    name_col = _find_column(df, ["track_name", "name"])

    artist_col = _find_column(df, ["artists", "artist"])

    return (
        df[name_col].fillna("").astype(str).str.lower().str.strip()
        + " - "
        + df[artist_col].fillna("").astype(str).str.lower().str.strip()
    )


def _trajectory_targets(
    trajectory: dict,
    n_positions: int = PLAYLIST_LENGTH,
    starting_songs: pd.DataFrame | None = None,
) -> np.ndarray:
    return trajectory_targets(
        trajectory,
        n_positions=n_positions,
        starting_songs=starting_songs,
    )


def _normalize_features(values: np.ndarray) -> np.ndarray:
    lows = np.array([FEATURE_RANGES[feature][0] for feature in FEATURES])
    spans = np.array(
        [
            FEATURE_RANGES[feature][1] - FEATURE_RANGES[feature][0]
            for feature in FEATURES
        ]
    )
    spans = np.where(spans == 0, 1, spans)
    return np.clip((values - lows) / spans, 0, 1)


def _numeric_value(song: pd.Series, feature: str) -> float | None:
    if feature not in song.index:
        return None
    value = pd.to_numeric(pd.Series([song[feature]]), errors="coerce").iloc[0]
    if pd.isna(value):
        return None
    return float(value)


def _tempo_similarity(song_a: pd.Series, song_b: pd.Series) -> float:
    tempo_a = _numeric_value(song_a, "tempo")
    tempo_b = _numeric_value(song_b, "tempo")
    if tempo_a is None or tempo_b is None or tempo_a <= 0 or tempo_b <= 0:
        return 0.5

    beat_matched_difference = min(
        abs(tempo_a - tempo_b),
        abs(2 * tempo_a - tempo_b),
        abs(tempo_a - 2 * tempo_b),
    )
    return float(np.exp(-beat_matched_difference / TEMPO_TRANSITION_SCALE))


def _harmonic_similarity(song_a: pd.Series, song_b: pd.Series) -> float:
    key_a = _numeric_value(song_a, "key")
    key_b = _numeric_value(song_b, "key")
    if key_a is None or key_b is None:
        return 0.5

    key_a = int(key_a)
    key_b = int(key_b)
    if key_a not in KEY_CIRCLE_POSITION or key_b not in KEY_CIRCLE_POSITION:
        return 0.5

    position_a = KEY_CIRCLE_POSITION[key_a]
    position_b = KEY_CIRCLE_POSITION[key_b]
    distance = abs(position_a - position_b)
    distance = min(distance, 12 - distance)
    score = float(np.exp(-distance / 2.5))

    mode_a = _numeric_value(song_a, "mode")
    mode_b = _numeric_value(song_b, "mode")
    if mode_a is not None and mode_b is not None and mode_a != mode_b:
        semitone_distance = (key_a - key_b) % 12
        score *= 0.9 if semitone_distance in (3, 9) else 0.65
    return score


def _feature_transition_score(
    song_a: pd.Series,
    song_b: pd.Series,
) -> float:
    """Estimate audio and harmonic continuity between adjacent songs."""

    differences = []
    for feature in TRANSITION_FEATURES:
        value_a = _numeric_value(song_a, feature)
        value_b = _numeric_value(song_b, feature)
        if value_a is None or value_b is None:
            continue
        differences.append(
            min(
                abs(value_a - value_b) / FEATURE_TRANSITION_SCALES[feature],
                1.0,
            )
        )

    audio_score = float(np.exp(-3 * np.mean(differences))) if differences else 0.5
    tempo_score = _tempo_similarity(song_a, song_b)
    harmonic_score = _harmonic_similarity(song_a, song_b)
    return 0.35 * tempo_score + 0.40 * audio_score + 0.25 * harmonic_score


def _transition_score_matrices(
    starting_song: pd.Series,
    candidates: pd.DataFrame,
    genre_col: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Precompute pairwise genre and transition scores for playlist search."""
    tracks = pd.concat(
        [starting_song.to_frame().T, candidates],
        ignore_index=True,
    )
    count = len(tracks)

    audio_distance_sum = np.zeros((count, count), dtype=float)
    audio_feature_count = np.zeros((count, count), dtype=float)
    for feature in TRANSITION_FEATURES:
        values = pd.to_numeric(tracks[feature], errors="coerce").to_numpy(dtype=float)
        valid = np.isfinite(values)
        pair_valid = valid[:, None] & valid[None, :]
        differences = np.abs(values[:, None] - values[None, :])
        audio_distance_sum += np.where(
            pair_valid,
            np.minimum(differences / FEATURE_TRANSITION_SCALES[feature], 1.0),
            0.0,
        )
        audio_feature_count += pair_valid

    mean_audio_distance = np.divide(
        audio_distance_sum,
        audio_feature_count,
        out=np.zeros_like(audio_distance_sum),
        where=audio_feature_count > 0,
    )
    audio_scores = np.where(
        audio_feature_count > 0,
        np.exp(-3 * mean_audio_distance),
        0.5,
    )

    tempos = pd.to_numeric(tracks["tempo"], errors="coerce").to_numpy(dtype=float)
    valid_tempos = np.isfinite(tempos) & (tempos > 0)
    tempo_direct = np.abs(tempos[:, None] - tempos[None, :])
    tempo_half_double = np.minimum(
        np.abs(2 * tempos[:, None] - tempos[None, :]),
        np.abs(tempos[:, None] - 2 * tempos[None, :]),
    )
    tempo_differences = np.minimum(tempo_direct, tempo_half_double)
    valid_tempo_pairs = valid_tempos[:, None] & valid_tempos[None, :]
    tempo_scores = np.where(
        valid_tempo_pairs,
        np.exp(-tempo_differences / TEMPO_TRANSITION_SCALE),
        0.5,
    )

    keys = pd.to_numeric(tracks["key"], errors="coerce").to_numpy(dtype=float)
    valid_keys = np.isfinite(keys) & (keys >= 0) & (keys < 12)
    integer_keys = np.where(valid_keys, np.rint(keys), 0).astype(int)
    circle_positions = (integer_keys * 7) % 12
    key_distance = np.abs(circle_positions[:, None] - circle_positions[None, :])
    key_distance = np.minimum(key_distance, 12 - key_distance)
    harmonic_scores = np.exp(-key_distance / 2.5)
    valid_key_pairs = valid_keys[:, None] & valid_keys[None, :]
    harmonic_scores = np.where(valid_key_pairs, harmonic_scores, 0.5)

    modes = pd.to_numeric(tracks["mode"], errors="coerce").to_numpy(dtype=float)
    valid_modes = np.isfinite(modes)
    different_modes = (
        valid_key_pairs
        & valid_modes[:, None]
        & valid_modes[None, :]
        & (modes[:, None] != modes[None, :])
    )
    semitone_distance = (integer_keys[:, None] - integer_keys[None, :]) % 12
    mode_penalty = np.where(np.isin(semitone_distance, [3, 9]), 0.9, 0.65)
    harmonic_scores = np.where(
        different_modes,
        harmonic_scores * mode_penalty,
        harmonic_scores,
    )

    transition_scores = (
        0.35 * tempo_scores + 0.40 * audio_scores + 0.25 * harmonic_scores
    )

    genres = tracks[genre_col].tolist()
    genre_scores = np.eye(count, dtype=float)
    for left in range(count):
        for right in range(left + 1, count):
            score = genre_compatibility(genres[left], genres[right])
            genre_scores[left, right] = score
            genre_scores[right, left] = score

    return genre_scores, transition_scores


def _order_scores(
    order: np.ndarray,
    position_costs: np.ndarray,
    base_trajectory_score: float,
    genre_scores: np.ndarray,
    transition_scores: np.ndarray,
) -> dict[str, float]:
    nodes = np.concatenate(([0], order + 1))
    left_nodes = nodes[:-1]
    right_nodes = nodes[1:]
    genre_fit = float(np.mean(genre_scores[left_nodes, right_nodes]))
    transition_fit = _transition_fit(transition_scores[left_nodes, right_nodes])
    trajectory_fit = float(
        np.clip(
            1 - position_costs[np.arange(N_ADDITIONAL_SONGS), order].mean(),
            0,
            1,
        )
    )
    trajectory_score = 0.5 * base_trajectory_score + 0.5 * trajectory_fit
    score = (
        WEIGHTS["trajectory"] * trajectory_score
        + WEIGHTS["genre"] * genre_fit
        + WEIGHTS["transition"] * transition_fit
    )
    return {
        "trajectory_fit": trajectory_fit,
        "T": trajectory_score,
        "G": genre_fit,
        "R": transition_fit,
        "score": float(score),
    }


def _transition_fit(scores: np.ndarray | list[float]) -> float:
    """Reward strong average continuity while penalizing the weakest seam."""
    values = np.asarray(scores, dtype=float)
    if values.size == 0:
        return 0.5
    return float(
        (1 - WEAKEST_TRANSITION_WEIGHT) * values.mean()
        + WEAKEST_TRANSITION_WEIGHT * values.min()
    )


def _improve_order(
    initial_order: np.ndarray,
    position_costs: np.ndarray,
    base_trajectory_score: float,
    genre_scores: np.ndarray,
    transition_scores: np.ndarray,
) -> tuple[np.ndarray, dict[str, float]]:
    """Use pair swaps to improve fit and adjacent-track compatibility."""
    order = initial_order.copy()
    scores = _order_scores(
        order,
        position_costs,
        base_trajectory_score,
        genre_scores,
        transition_scores,
    )

    for _ in range(6):
        best_order = order
        best_scores = scores
        for left in range(len(order) - 1):
            for right in range(left + 1, len(order)):
                proposal = order.copy()
                proposal[left], proposal[right] = proposal[right], proposal[left]
                proposal_scores = _order_scores(
                    proposal,
                    position_costs,
                    base_trajectory_score,
                    genre_scores,
                    transition_scores,
                )
                if proposal_scores["score"] > best_scores["score"] + 1e-12:
                    best_order = proposal
                    best_scores = proposal_scores

        if best_order is order:
            break
        order = best_order
        scores = best_scores

    return order, scores


def score_transition(
    song_a: pd.Series,
    song_b: pd.Series,
    genre_col: str,
) -> dict[str, float]:
    """Score genre compatibility and audio-feature continuity for adjacent songs."""
    return {
        "genre": genre_compatibility(song_a[genre_col], song_b[genre_col]),
        "transition": _feature_transition_score(song_a, song_b),
    }


def score_playlist(
    playlist: pd.DataFrame,
    base_trajectory_score: float,
    trajectory_fit: float,
    genre_col: str,
) -> dict[str, float]:
    """
    Calculate trajectory fit, genre compatibility, transition smoothness,
    and the final weighted playlist score.

    T combines the original trajectory score with the fit of the
    selected 17 songs to the interpolated trajectory.
    """
    genre_scores = []
    transition_scores = []

    for i in range(N_STARTING_SONGS - 1, len(playlist) - 1):
        scores = score_transition(
            playlist.iloc[i],
            playlist.iloc[i + 1],
            genre_col,
        )

        genre_scores.append(scores["genre"])
        transition_scores.append(scores["transition"])

    G = float(np.mean(genre_scores)) if genre_scores else 0.5
    R = _transition_fit(transition_scores)

    # Include the existing trajectory score as prior information.
    T = 0.5 * base_trajectory_score + 0.5 * trajectory_fit

    final_score = (
        WEIGHTS["trajectory"] * T + WEIGHTS["genre"] * G + WEIGHTS["transition"] * R
    )

    return {
        "T": T,
        "G": G,
        "R": R,
        "score": float(final_score),
    }


def _build_playlist(
    candidate_pool: pd.DataFrame,
    starting_songs: pd.DataFrame,
    trajectory: dict,
    base_trajectory_score: float,
    rng: np.random.Generator,
    genre_scores: np.ndarray,
    transition_scores: np.ndarray,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Generate one 20-song playlist for a given trajectory."""
    starts = starting_songs.iloc[:N_STARTING_SONGS].copy()

    sample_indices = rng.choice(
        len(candidate_pool),
        size=N_ADDITIONAL_SONGS,
        replace=False,
    )
    sampled = candidate_pool.iloc[sample_indices].copy()

    targets = _trajectory_targets(trajectory, starting_songs=starting_songs)
    targets_norm = _normalize_features(targets)
    songs_norm = _normalize_features(candidate_pool[FEATURES].to_numpy(dtype=float))
    position_targets = targets_norm[N_STARTING_SONGS:, :]

    all_position_costs = np.abs(
        position_targets[:, None, :] - songs_norm[None, :, :]
    ).mean(axis=2)
    position_costs = all_position_costs[:, sample_indices]
    rows, columns = linear_sum_assignment(position_costs)
    initial_order = np.empty(N_ADDITIONAL_SONGS, dtype=int)
    initial_order[rows] = columns

    # Refine the trajectory-based order to reduce friction between neighbors.
    sample_nodes = np.concatenate(([0], sample_indices + 1))
    sample_genre_scores = genre_scores[np.ix_(sample_nodes, sample_nodes)]
    sample_transition_scores = transition_scores[np.ix_(sample_nodes, sample_nodes)]
    order, order_scores = _improve_order(
        initial_order,
        position_costs,
        base_trajectory_score,
        sample_genre_scores,
        sample_transition_scores,
    )
    selected = sampled.iloc[order].copy()
    selected["trajectory_position"] = np.arange(
        N_STARTING_SONGS,
        PLAYLIST_LENGTH,
    )
    selected["trajectory_error"] = position_costs[
        np.arange(N_ADDITIONAL_SONGS),
        order,
    ]

    starts["trajectory_position"] = np.arange(N_STARTING_SONGS)
    starts["trajectory_error"] = np.nan
    playlist = pd.concat(
        [starts, selected],
        ignore_index=True,
    )

    scores = score_playlist(
        playlist,
        base_trajectory_score,
        order_scores["trajectory_fit"],
        _find_column(playlist, ["track_genre", "genre"]),
    )

    return playlist, scores


def generate_top_playlists(
    trajectory_results: list[tuple[str, float, pd.DataFrame]],
    candidates: pd.DataFrame,
    starting_songs: pd.DataFrame,
    n_playlists: int = N_PLAYLISTS,
    variants_per_trajectory: int = VARIANTS_PER_TRAJECTORY,
    random_state: int = 42,
) -> list[dict]:
    """
    Generate and rank complete 20-song playlists from the top
    three trajectory results.

    Returns a list of dictionaries containing:
        trajectory, trajectory_score, playlist, T, G, R, score
    """

    if len(starting_songs) < N_STARTING_SONGS:
        raise ValueError("Exactly three starting songs are required.")
    if len(trajectory_results) < 3:
        raise ValueError("At least three trajectory results are required.")
    genre_col = _find_column(candidates, ["track_genre", "genre"])

    start_ids = set(_track_identity(starting_songs.iloc[:N_STARTING_SONGS]))
    candidate_pool = candidates.copy()
    candidate_pool["_track_id"] = _track_identity(candidate_pool)
    candidate_pool = candidate_pool[~candidate_pool["_track_id"].isin(start_ids)]
    candidate_pool = (
        candidate_pool.drop_duplicates("_track_id")
        .drop(columns="_track_id")
        .reset_index(drop=True)
    )
    if len(candidate_pool) < N_ADDITIONAL_SONGS:
        raise ValueError(
            f"Need at least {N_ADDITIONAL_SONGS} unique additional songs after "
            f"removing starting tracks; got {len(candidate_pool)}."
        )

    genre_scores, transition_scores = _transition_score_matrices(
        starting_songs.iloc[N_STARTING_SONGS - 1],
        candidate_pool,
        genre_col,
    )
    rng = np.random.default_rng(random_state)
    all_playlists = []
    seen_playlists = set()

    # Only use the top three trajectories.
    for name, base_score, _ in trajectory_results[:3]:
        trajectory = get_trajectory(name)
        for _ in range(variants_per_trajectory):
            playlist, scores = _build_playlist(
                candidate_pool=candidate_pool,
                starting_songs=starting_songs,
                trajectory=trajectory,
                base_trajectory_score=base_score,
                rng=rng,
                genre_scores=genre_scores,
                transition_scores=transition_scores,
            )

            # Identify playlists by their ordered track sequence.
            playlist_id = tuple(_track_identity(playlist))
            if playlist_id in seen_playlists:
                continue
            seen_playlists.add(playlist_id)
            all_playlists.append(
                {
                    "trajectory": name,
                    "trajectory_score": float(base_score),
                    "playlist": playlist,
                    **scores,
                }
            )

    all_playlists.sort(
        key=lambda result: result["score"],
        reverse=True,
    )

    return all_playlists[:n_playlists]
