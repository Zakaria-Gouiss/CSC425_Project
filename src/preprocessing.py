#cleaning and preprocessing the data, including feature selection and scaling
import pandas as pd
from sklearn.preprocessing import StandardScaler

audio_features = [ #the features we want to keep, so I will drop any other features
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
def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna(subset=audio_features) #dropping rows with missing values in the audio features columns
    df = df.drop_duplicates(subset=["track_id", "track_name", "artists"]) #dropping duplicates based on track_id, track_name, and artists
    df = df.reset_index(drop=True)
    return df

def select_features(df: pd.DataFrame) -> pd.DataFrame:
    features = df[audio_features]
    return features

def scale_features(features: pd.DataFrame) -> pd.DataFrame: #simple scaling function
    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(features)
    return pd.DataFrame(scaled_features, columns=features.columns)
    