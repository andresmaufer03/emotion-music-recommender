"""Carga de DEAM en formatos tabulares homogéneos.

DEAM distribuye cada tipo de anotación con nombres de columna y estructuras
distintas según la edición. Este módulo los unifica en tablas "largas" con
columnas en minúscula y una fila por observación.
"""

from functools import cache

import pandas as pd

from mer import config

_TIME_PREFIX, _TIME_SUFFIX = "sample_", "ms"


def _time_columns_to_seconds(columns: pd.Index) -> pd.Series:
    """Convierte encabezados como 'sample_15000ms' en segundos (15.0)."""
    return columns.str.removeprefix(_TIME_PREFIX).str.removesuffix(_TIME_SUFFIX).astype(int) / 1000


def song_ids() -> list[int]:
    """Identificadores de todas las canciones con features disponibles."""
    return sorted(int(p.stem) for p in config.FEATURES_DIR.glob("*.csv"))


def load_features(song_id: int) -> pd.DataFrame:
    """Features openSMILE de una canción, indexadas por tiempo en segundos."""
    df = pd.read_csv(config.FEATURES_DIR / f"{song_id}.csv", sep=";")
    return df.rename(columns={"frameTime": "time_s"}).set_index("time_s")


def load_averaged_dynamic(dimension: str) -> pd.DataFrame:
    """Serie dinámica promediada entre anotadores: filas = canciones, columnas = segundos."""
    path = config.AVERAGED_DIR / "dynamic (per second annotations)" / f"{dimension}.csv"
    df = pd.read_csv(path, index_col="song_id")
    df.columns = _time_columns_to_seconds(df.columns)
    return df


def load_averaged_static() -> pd.DataFrame:
    """Valencia y arousal estáticos promediados (escala 1 a 9), una fila por canción."""
    folder = config.AVERAGED_DIR / "song_level"
    frames = [
        pd.read_csv(path, skipinitialspace=True)
        for path in sorted(folder.glob("static_annotations_averaged_songs_*.csv"))
    ]
    columns = ["song_id", "valence_mean", "valence_std", "arousal_mean", "arousal_std"]
    df = pd.concat([f.rename(columns=str.strip)[columns] for f in frames], ignore_index=True)
    return df.set_index("song_id").sort_index()


def load_rater_static() -> pd.DataFrame:
    """Anotaciones estáticas por anotador (escala 1 a 9): song_id, worker_id, valence, arousal."""
    folder = config.RATER_DIR / "song_level"
    clips = pd.read_csv(folder / "static_annotations_songs_1_2000.csv", skipinitialspace=True)
    clips = clips.rename(columns={"workerID": "worker_id", "SongId": "song_id",
                                  "Valence": "valence", "Arousal": "arousal"})
    # En 2015 la columna equivalente al valor estático es el promedio reportado.
    full = pd.read_csv(folder / "static_annotations_songs_2000_2058.csv", skipinitialspace=True)
    full = full.rename(columns={"SongId": "song_id", "WorkerId": "worker_id",
                                "Valence_Average": "valence", "Arousal_Average": "arousal"})
    columns = ["song_id", "worker_id", "valence", "arousal"]
    return pd.concat([clips[columns], full[columns]], ignore_index=True)


def _read_rater_dynamic_file(dimension: str, song_id: int) -> pd.DataFrame:
    path = config.RATER_DIR / "dynamic (per second annotations)" / dimension / f"{song_id}.csv"
    wide = pd.read_csv(path)
    worker_ids = wide.pop("WorkerId") if "WorkerId" in wide else pd.Series(pd.NA, index=wide.index)
    wide.columns = _time_columns_to_seconds(wide.columns)
    wide.index.name, wide.columns.name = "rater", "time_s"
    long = wide.stack().rename("value").reset_index()
    long["worker_id"] = worker_ids.astype("string").to_numpy()[long["rater"]]
    long["song_id"] = song_id
    return long


@cache
def load_rater_dynamic() -> pd.DataFrame:
    """Anotaciones dinámicas por anotador, en formato largo.

    Columnas: dimension, song_id, rater, worker_id, time_s, value.
    `rater` es la posición de la fila dentro del archivo de la canción y solo
    identifica al anotador dentro de esa canción. `worker_id` es nulo en la
    edición 2013. El resultado se guarda en data/interim para no releer los
    3604 archivos en cada sesión.
    """
    cache_path = config.INTERIM_DIR / "rater_dynamic.parquet"
    if cache_path.exists():
        return pd.read_parquet(cache_path)
    frames = [
        _read_rater_dynamic_file(dimension, song_id).assign(dimension=dimension)
        for dimension in config.DIMENSIONS
        for song_id in song_ids()
    ]
    df = pd.concat(frames, ignore_index=True)
    df = df[["dimension", "song_id", "rater", "worker_id", "time_s", "value"]]
    df["dimension"] = df["dimension"].astype("category")
    config.INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache_path, index=False)
    return df
