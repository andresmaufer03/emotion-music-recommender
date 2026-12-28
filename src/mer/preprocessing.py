"""Transformaciones para emparejar features y anotaciones."""

import pandas as pd

from mer import config
from mer.data import load_averaged_dynamic, load_features, song_ids


def aligned_features(song_id: int, offset_seconds: float) -> pd.DataFrame:
    """Features expresadas en el tiempo del audio distribuido (el que se anotó).

    En la edición 2013 las features se calcularon sobre la canción original y
    el fragmento de 45 s empieza `offset_seconds` después. Restar ese
    desplazamiento deja las features en la misma escala temporal que las
    anotaciones; los frames fuera del fragmento quedan con tiempo negativo o
    superior a su duración y se descartan.
    """
    features = load_features(song_id)
    features.index = (features.index - offset_seconds).round(1)
    return features[features.index >= 0]


def frame_table() -> pd.DataFrame:
    """Tabla de entrenamiento de los fragmentos (ediciones 2013 y 2014).

    Una fila por canción e instante anotado: song_id, time_s, las 260 features
    alineadas con el audio que se anotó y la valencia y el arousal promediados
    que trae DEAM. Las canciones completas de 2015 se excluyen porque se
    reservan como prueba externa. El resultado se guarda en data/interim.
    """
    cache_path = config.INTERIM_DIR / "train_frames_clips.parquet"
    if cache_path.exists():
        return pd.read_parquet(cache_path)
    offsets = pd.read_csv(config.INTERIM_DIR / "feature_offsets.csv",
                          index_col="song_id")["offset_seconds"]
    targets = {dim: load_averaged_dynamic(dim) for dim in config.DIMENSIONS}
    frames = []
    for song_id in song_ids():
        if config.subset_of(song_id) == "2015":
            continue
        y = pd.DataFrame({dim: targets[dim].loc[song_id] for dim in config.DIMENSIONS}).dropna()
        features = aligned_features(song_id, offsets.get(song_id, 0.0))
        song = pd.concat([features, y], axis=1, join="inner").copy()
        frames.append(song.assign(song_id=song_id))
    df = pd.concat(frames).rename_axis("time_s").reset_index()
    df.to_parquet(cache_path, index=False)
    return df


def external_frame_table() -> pd.DataFrame:
    """Tabla de prueba externa: las canciones completas de 2015.

    Mismas columnas que `frame_table`. En 2015 las features se calcularon
    sobre el mismo audio que se anotó, así que no hace falta desplazarlas.
    """
    cache_path = config.INTERIM_DIR / "test_frames_2015.parquet"
    if cache_path.exists():
        return pd.read_parquet(cache_path)
    targets = {dim: load_averaged_dynamic(dim) for dim in config.DIMENSIONS}
    frames = []
    for song_id in song_ids():
        if config.subset_of(song_id) != "2015":
            continue
        y = pd.DataFrame({dim: targets[dim].loc[song_id] for dim in config.DIMENSIONS}).dropna()
        song = pd.concat([load_features(song_id), y], axis=1, join="inner").copy()
        frames.append(song.assign(song_id=song_id))
    df = pd.concat(frames).rename_axis("time_s").reset_index()
    df.to_parquet(cache_path, index=False)
    return df
