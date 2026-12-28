"""Recomendador por similaridad de trayectoria emocional y sus medidas de evaluación."""

import numpy as np
import pandas as pd
from tslearn.metrics import cdist_dtw


def trajectories(df: pd.DataFrame, valence_col: str, arousal_col: str) -> dict[int, np.ndarray]:
    """Curva emocional de cada canción como matriz (instantes x 2: valencia, arousal)."""
    return {song: part.sort_values("time_s")[[valence_col, arousal_col]].to_numpy()
            for song, part in df.groupby("song_id")}


def distance_matrix(curves: dict[int, np.ndarray], metric: str = "dtw",
                    normalize: bool = False) -> pd.DataFrame:
    """Distancia entre todas las parejas de canciones.

    dtw:       Dynamic Time Warping multivariado (valencia y arousal juntos), que
               alinea los instantes antes de comparar y tolera desfases en el tiempo.
    euclidean: comparación punto a punto, instante con instante, sobre la
               duración común más corta. Es la alternativa simple a DTW.
    normalize: centra y escala cada curva por separado, de modo que solo
               cuente la forma y no el nivel.
    """
    ids = list(curves)
    series = [curves[i] for i in ids]
    if normalize:
        series = [(s - s.mean(axis=0)) / (s.std(axis=0) + 1e-6) for s in series]
    if metric == "dtw":
        d = cdist_dtw(series, n_jobs=-1)
    elif metric == "euclidean":
        n = min(len(s) for s in series)
        flat = np.stack([s[:n].ravel() for s in series])
        d = np.sqrt(((flat[:, None, :] - flat[None, :, :]) ** 2).sum(axis=2))
    else:
        raise ValueError(metric)
    return pd.DataFrame(d, index=ids, columns=ids)


def recommend(distances: pd.DataFrame, seed: int, k: int = 10) -> list[int]:
    """Las k canciones más cercanas a la semilla, sin incluirla."""
    return distances.loc[seed].drop(seed).nsmallest(k).index.tolist()


def evaluate(system: pd.DataFrame, truth: pd.DataFrame, k: int = 10) -> pd.DataFrame:
    """Compara las recomendaciones del sistema con las que daría la verdad, por semilla.

    coincidencia:    fracción de las k recomendadas que también están entre las
                     k más cercanas según la verdad.
    posicion_real:   lugar medio de las recomendadas en el ordenamiento real de
                     cercanía a la semilla, como fracción del catálogo
                     (0 es lo más cercano y 0.5 es lo que daría el azar).
    """
    rows = []
    for seed in system.index:
        recs = recommend(system, seed, k)
        real_rank = truth.loc[seed].drop(seed).rank(pct=True)
        rows.append({"semilla": seed,
                     "coincidencia": len(set(recs) & set(recommend(truth, seed, k))) / k,
                     "posicion_real": float(real_rank.loc[recs].mean())})
    return pd.DataFrame(rows).set_index("semilla")
