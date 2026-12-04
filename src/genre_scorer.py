import pandas as pd


GENRE_FAMILIES = {
    "electronic": {
        "ambient",
        "idm",
        "breakbeat",
        "chicago-house",
        "deep-house",
        "detroit-techno",
        "drum-and-bass",
        "club",
        "garage",
        "hardstyle",
        "minimal-techno",
        "electronic",
        "j-dance",
        "progressive-house",
        "trance",
        "edm",
        "electro",
        "techno",
        "dubstep",
        "house",
        "trip-hop",
        "dub",
    },
    "pop": {
        "cantopop",
        "k-pop",
        "j-idol",
        "j-pop",
        "power-pop",
        "synth-pop",
        "indie-pop",
        "pop",
        "mandopop",
        "pop-film",
        "anime",
    },
    "rock_alternative": {
        "alt-rock",
        "alternative",
        "grunge",
        "goth",
        "emo",
        "garage",
        "indie",
        "psych-rock",
        "rock",
        "rock-n-roll",
        "hard-rock",
        "punk-rock",
        "punk",
        "ska",
        "british",
    },
    "metal": {
        "heavy-metal",
        "black-metal",
        "death-metal",
        "grindcore",
        "metalcore",
        "metal",
        "hardcore",
        "industrial",
    },
    "hip_hop_rnb": {
        "hip-hop",
        "r-n-b",
        "soul",
        "funk",
        "groove",
    },
    "blues_jazz": {
        "blues",
        "jazz",
    },
    "country_folk": {
        "country",
        "bluegrass",
        "honky-tonk",
        "folk",
        "rockabilly",
        "singer-songwriter",
        "acoustic",
    },
    "latin": {
        "latin",
        "latino",
        "reggaeton",
        "salsa",
        "tango",
        "dancehall",
    },
    "brazilian": {
        "brazil",
        "forro",
        "pagode",
        "sertanejo",
        "mpb",
        "samba",
    },
    "reggae": {
        "reggae",
        "dub",
        "dancehall",
        "ska",
    },
    "classical": {
        "classical",
        "opera",
        "piano",
        "new-age",
    },
    "world_regional": {
        "afrobeat",
        "iranian",
        "malay",
        "spanish",
        "french",
        "swedish",
        "turkish",
        "indian",
        "german",
        "world-music",
    },
    "soundtrack_stage": {
        "disney",
        "show-tunes",
    },
    "mood_context": {
        "study",
        "sleep",
        "chill",
        "happy",
        "sad",
        "romance",
        "party",
        "kids",
        "children",
        "comedy",
    },
}


def genre_tokens(value) -> set[str]:
    """Convert a genre value into normalized genre labels."""
    if isinstance(value, (list, tuple, set)):
        values = value
    else:
        if pd.isna(value):
            return set()
        values = str(value).replace(";", ",").split(",")

    return {
        str(item).strip().lower()
        for item in values
        if str(item).strip()
    }


def genre_family(genre: str) -> str | None:
    """Return the broad family assigned to a genre label."""
    genre = str(genre).strip().lower()

    for family, genres in GENRE_FAMILIES.items():
        if genre in genres:
            return family

    return None


def genre_compatibility(song_a, song_b) -> float:
    """Score compatibility between two songs' genre labels."""
    genres_a = genre_tokens(song_a)
    genres_b = genre_tokens(song_b)

    if not genres_a or not genres_b:
        return 0.5

    pair_scores = []

    for genre_a in genres_a:
        for genre_b in genres_b:
            if genre_a == genre_b:
                pair_scores.append(1.0)
                continue

            family_a = genre_family(genre_a)
            family_b = genre_family(genre_b)

            if family_a is not None and family_a == family_b:
                pair_scores.append(0.8)
            elif family_a is not None and family_b is not None:
                pair_scores.append(0.2)
            else:
                pair_scores.append(0.5)

    return float(sum(pair_scores) / len(pair_scores))
