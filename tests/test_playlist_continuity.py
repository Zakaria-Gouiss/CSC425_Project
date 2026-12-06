import unittest

import numpy as np
import pandas as pd

from src.genetic_optimizer import optimize_playlists
from src.trajectories import FEATURES, TRAJECTORIES, trajectory_targets
from src.trajectory_scorer import evaluate_all_trajectories
from src.transition_scorer import (
    N_STARTING_SONGS,
    PLAYLIST_LENGTH,
    _transition_score_matrices,
    _transition_fit,
    generate_top_playlists,
    score_playlist,
    score_transition,
)


def make_track(index: int, **overrides) -> dict:
    track = {
        "track_id": f"track-{index}",
        "track_name": f"Track {index}",
        "artists": f"Artist {index}",
        "track_genre": "pop",
        "danceability": 0.45 + (index % 5) * 0.08,
        "energy": 0.40 + (index % 7) * 0.07,
        "loudness": -18 + (index % 6) * 2.5,
        "speechiness": 0.03 + (index % 4) * 0.02,
        "acousticness": 0.2 + (index % 6) * 0.1,
        "instrumentalness": 0.05 + (index % 3) * 0.1,
        "liveness": 0.1 + (index % 4) * 0.05,
        "valence": 0.3 + (index % 5) * 0.1,
        "tempo": 90 + (index % 6) * 5,
        "key": index % 12,
        "mode": index % 2,
    }
    track.update(overrides)
    return track


class PlaylistContinuityTests(unittest.TestCase):
    def setUp(self):
        self.starting_songs = pd.DataFrame(
            [
                make_track(0),
                make_track(1),
                make_track(
                    2,
                    danceability=0.92,
                    energy=0.93,
                    loudness=-4.0,
                    tempo=128.0,
                    key=0,
                    mode=1,
                ),
            ]
        )

    def test_trajectory_anchor_starts_at_last_seed_and_blends_into_curve(self):
        targets = trajectory_targets(
            TRAJECTORIES["steady"],
            n_positions=PLAYLIST_LENGTH,
            starting_songs=self.starting_songs,
        )
        anchor = self.starting_songs.iloc[-1][FEATURES].to_numpy(dtype=float)

        np.testing.assert_allclose(targets[N_STARTING_SONGS - 1], anchor)
        self.assertLess(
            np.linalg.norm(targets[N_STARTING_SONGS] - anchor),
            np.linalg.norm(targets[-1] - anchor),
        )

    def test_transition_score_rewards_beat_matched_and_harmonically_close_tracks(self):
        reference = pd.Series(make_track(0, tempo=100.0, key=0, mode=1))
        compatible = pd.Series(make_track(1, tempo=200.0, key=7, mode=1))
        incompatible = pd.Series(make_track(2, tempo=145.0, key=6, mode=0))

        compatible_score = score_transition(
            reference,
            compatible,
            "track_genre",
        )["transition"]
        incompatible_score = score_transition(
            reference,
            incompatible,
            "track_genre",
        )["transition"]

        self.assertGreater(compatible_score, incompatible_score)

    def test_precomputed_transition_scores_match_public_scorer(self):
        seed = self.starting_songs.iloc[-1]
        candidates = pd.DataFrame([make_track(3), make_track(4)])

        genre_scores, transition_scores = _transition_score_matrices(
            seed,
            candidates,
            "track_genre",
        )
        expected = score_transition(seed, candidates.iloc[0], "track_genre")

        self.assertAlmostEqual(genre_scores[0, 1], expected["genre"])
        self.assertAlmostEqual(transition_scores[0, 1], expected["transition"])

    def test_playlist_transition_fit_penalizes_a_single_weak_seam(self):
        strong_even_transitions = _transition_fit([0.75, 0.75, 0.75])
        one_weak_transition = _transition_fit([0.9, 0.9, 0.1])

        self.assertLess(one_weak_transition, strong_even_transitions)

    def test_playlist_scoring_ignores_fixed_transitions_before_last_seed(self):
        playlist = pd.DataFrame([make_track(index) for index in range(PLAYLIST_LENGTH)])
        altered_prefix = playlist.copy()
        altered_prefix.loc[0, ["tempo", "key", "mode", "track_genre"]] = [
            220,
            11,
            0,
            "metal",
        ]
        altered_prefix.loc[1, ["tempo", "key", "mode", "track_genre"]] = [
            60,
            3,
            1,
            "classical",
        ]

        original_score = score_playlist(playlist, 0.8, 0.8, "track_genre")
        altered_score = score_playlist(
            altered_prefix,
            0.8,
            0.8,
            "track_genre",
        )

        self.assertEqual(original_score, altered_score)

    def test_generated_playlist_keeps_seeds_and_has_unique_following_tracks(self):
        candidates = pd.DataFrame([make_track(index) for index in range(3, 25)])
        trajectory_results = evaluate_all_trajectories(
            candidates,
            starting_songs=self.starting_songs,
        )

        results = generate_top_playlists(
            trajectory_results=trajectory_results,
            candidates=candidates,
            starting_songs=self.starting_songs,
            n_playlists=2,
            variants_per_trajectory=2,
            random_state=5,
        )

        winner = optimize_playlists(
            initial_playlists=results,
            candidates=candidates,
            starting_songs=self.starting_songs,
            generations=1,
            random_state=5,
        )
        playlist = winner["playlist"]
        self.assertEqual(len(playlist), PLAYLIST_LENGTH)
        self.assertEqual(
            playlist.iloc[:N_STARTING_SONGS]["track_id"].tolist(),
            self.starting_songs["track_id"].tolist(),
        )
        self.assertEqual(playlist["track_id"].nunique(), PLAYLIST_LENGTH)


if __name__ == "__main__":
    unittest.main()
