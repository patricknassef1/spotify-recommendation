# Spotify Music Recommender

A content-based song recommender built with exploratory data analysis and k-Nearest Neighbors, using a dataset of ~114K Spotify tracks and their audio features.

## Project Overview

This project explores a Spotify tracks dataset and builds a recommendation system that suggests similar songs based on **audio characteristics** (danceability, energy, valence, acousticness, etc.) rather than popularity or genre alone.

## Files

| File | Description |
|---|---|
| `spotify_lab.ipynb` | Main Jupyter notebook — EDA, feature engineering, and the KNN recommender |
| `dataset.csv` | Raw dataset of Spotify tracks (place in the same folder as the notebook) |

## Setup

1. Clone or download this repo.
2. Install dependencies:
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn
   ```
3. Make sure `dataset.csv` is in the same folder as `spotify_lab.ipynb`.
4. Open the notebook and run all cells top to bottom:
   ```bash
   jupyter notebook spotify_lab.ipynb
   ```

## What's Inside

- **EDA** — distribution plots of audio features, popularity, a correlation analysis against popularity, and genre-level breakdowns (track count, average popularity, popularity spread).
- **Feature Engineering** — genre cardinality reduction (top 20 genres + "other" bucket), one-hot encoding, and log-transforming skewed features (`acousticness`, `instrumentalness`) before scaling.
- **KNN Recommender** — a `recommend_songs(song_name, n_recommendations=5)` function that finds the most sonically similar tracks to a given song using cosine distance over scaled audio features.

## Example Usage

```python
recommend_songs("Ghost - Acoustic")
```
Returns the 5 most similar tracks by audio profile, along with their artist, genre, and popularity.

## Key Findings

- Popularity shows only weak correlation with any single audio feature — it's driven more by external factors (marketing, artist reach) than by how a song sounds.
- Several audio features (`acousticness`, `instrumentalness`, `speechiness`) are heavily right-skewed and benefit from a log-transform before scaling.
- Genre frequency in the dataset doesn't track genre popularity — genre is useful as a similarity signal, not a popularity predictor.

## License

For educational use.
