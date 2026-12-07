# The AI DJ: Context-Aware Music Recommendation and Playlist Optimization

## Team Members: 
- Zak Gouiss
  
## Overview

AI DJ is a music recommendation system that predicts what song should play next based on a listener's recent listening history.

Rather than simply finding songs similar to the current track, the system will analyze the **last three songs** and their musical progression to recommend a song that fits the overall sequence.

## AI Approach

The system will use:

* **KNN** to generate musically similar candidate songs
* **Trajectory analysis** to identify changes in energy, tempo, valence, and other features
* **Transition scoring** to favor smooth audio-feature changes, beat-matched tempos, compatible keys, and related genres
* **Genetic algorithms** as a potential advanced approach for optimizing complete playlists

The generated trajectory is anchored to the third starting song. Playlist ordering
then balances that trajectory with transition compatibility between each neighboring
pair, beginning with the third starting song and the first recommendation. These
scores use catalog metadata; the project does not analyze audio waveforms, mix tracks,
or guarantee that every transition will sound seamless.

## Dataset

The project uses a Spotify tracks dataset containing approximately **110,000+ songs**.

Important features include:

* Energy
* Danceability
* Valence
* Tempo
* Loudness
* Acousticness
* Instrumentalness
* Key/Mode
* Genre

Preprocessing and feature scaling will be performed before recommendation.

## Input → Output

**Input:** The last three songs played by a listener.

**AI Task:** Context-aware music recommendation.

**Output:** A music playlist (starting with first 3 songs) that generate great recommended next songs to listen, with transitions.


## How to run:

Run `python main.py --track-ids ID1 ID2 ID3` to provide the three seed track IDs
in listening order (the IDs are in `data/dataset.csv`). Omitting `--track-ids`
selects three random tracks for testing. Add `--random-state 42` to make a run
reproducible.

Simplest way to run: in a terminal, run ```python main.py```

## Technologies (make sure that these are installed to execute the program!)

* Python 3.10 + (Having a version 3.10 or higher is a MUST!)
* Jupyter Notebook
* pandas
* NumPy
* scikit-learn
* Matplotlib


