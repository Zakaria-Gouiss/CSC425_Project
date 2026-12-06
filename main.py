import argparse
import sys
import time

from src.analysis import analyze_scaling
from src.candidate_generator import build_candidate_model, find_similar_songs
from src.data_loader import load_dataset
from src.genetic_optimizer import optimize_playlists
from src.preprocessing import clean_data, scale_features, select_features
from src.trajectory_scorer import evaluate_all_trajectories
from src.transition_scorer import (
    N_PLAYLISTS,
    VARIANTS_PER_TRAJECTORY,
    generate_top_playlists,
    score_transition,
)


def main(
    starting_song_ids: list[str] | None = None,
    random_state: int | None = None,
) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    start_time = time.perf_counter()

    # 1. Load
    tracks = load_dataset()
    print("Dataset shape:", tracks.shape)

    # 2. Analyze
    cleaned_tracks = clean_data(tracks)
    features = select_features(cleaned_tracks)
    scaled_features = scale_features(features)
    analyze_scaling(features, scaled_features, show_plot=False)

    # 3. Preprocess
    print("\nPreprocessing:")
    print("Original rows:", len(tracks))
    print("Cleaned rows:", len(cleaned_tracks))
    print("Selected feature shape:", features.shape)

    # 4. Candidate generation
    optimized_knn, starting_songs, tuning = build_candidate_model(
        cleaned_tracks,
        scaled_features,
        random_state=random_state,
        starting_song_ids=starting_song_ids,
    )
    print("\nStarting songs:")
    print(starting_songs[["track_name", "artists"]].to_string(index=False))
    print("\nKNN tuning:")
    print("Baseline parameters:", tuning["baseline"])
    print("Best parameters:", tuning["best"])
    print("Best grid-search score:", f"{tuning['score']:.4f}")

    candidates = find_similar_songs(
        optimized_knn,
        starting_songs,
        cleaned_tracks,
        scaled_features,
        n_candidates=100,
    )
    candidates = candidates.drop_duplicates(
        subset=["track_name", "artists"]
    ).reset_index(drop=True)
    print(f"\nUnique candidates: {len(candidates)}")

    # 5. Trajectory scoring
    trajectory_results = evaluate_all_trajectories(
        candidates,
        starting_songs=starting_songs,
    )
    print("\nTrajectory rankings:")
    for name, score, _ in trajectory_results:
        print(f"  {name}: {score:.3f}")

    # 6. Transition scoring and playlist generation
    initial_playlists = generate_top_playlists(
        trajectory_results=trajectory_results,
        candidates=candidates,
        starting_songs=starting_songs,
        n_playlists=N_PLAYLISTS,
        variants_per_trajectory=VARIANTS_PER_TRAJECTORY,
        random_state=random_state,
    )
    print(f"\nInitial competing playlists: {len(initial_playlists)}")
    for i, result in enumerate(initial_playlists, start=1):
        print(f"  {i}. {result['trajectory']} | " f"score={result['score']:.4f}")

    # 7. Genetic optimization
    print("\nEvolving playlists...")
    winner = optimize_playlists(
        initial_playlists=initial_playlists,
        candidates=candidates,
        starting_songs=starting_songs,
        generations=40,
        mutation_rate=0.08,
        random_state=random_state,
    )

    initial_best = max(initial_playlists, key=lambda item: item["score"])
    print("\n" + "=" * 72)
    print("OPTIMIZED PLAYLIST")
    print("=" * 72)
    print(f"Best initial score: {initial_best['score']:.4f}")
    print(f"Winning score:      {winner['score']:.4f}")
    print(f"Score change:       {winner['score'] - initial_best['score']:+.4f}")
    print(f"Trajectory:         {winner['trajectory']}")
    print(f"T={winner['T']:.3f} | G={winner['G']:.3f} | " f"R={winner['R']:.3f}")
    print("\nWinning playlist:")
    print(
        winner["playlist"][["track_name", "artists", "track_genre"]].to_string(
            index=False
        )
    )
    print("\nLowest-scoring transitions after the starting songs:")
    playlist = winner["playlist"].reset_index(drop=True)
    transitions = [
        (
            score_transition(
                playlist.iloc[index],
                playlist.iloc[index + 1],
                "track_genre",
            )["transition"],
            playlist.iloc[index]["track_name"],
            playlist.iloc[index + 1]["track_name"],
        )
        for index in range(2, len(playlist) - 1)
    ]
    for score, first_track, next_track in sorted(transitions)[:5]:
        print(f"  {score:.3f} | {first_track} -> {next_track}")
    print("Transition values are metadata-based estimates, not audio analysis.")
    print(f"\nTotal runtime: {time.perf_counter() - start_time:.2f} seconds")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate a playlist from three recent Spotify tracks."
    )
    parser.add_argument(
        "--track-ids",
        nargs=3,
        metavar=("TRACK_ID_1", "TRACK_ID_2", "TRACK_ID_3"),
        help="Starting Spotify track IDs, in listening order. "
        "If omitted, three tracks are selected randomly.",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        help="Set a random seed for repeatable test runs.",
    )
    args = parser.parse_args()
    main(
        starting_song_ids=args.track_ids,
        random_state=args.random_state,
    )
