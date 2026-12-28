"""Selección de features con los filtros del notebook 02."""

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_regression

from mer import config


def select_features(df: pd.DataFrame, features: list[str], seed: int = 0) -> list[str]:
    """Aplica los filtros de varianza, redundancia y relevancia del notebook 02.

    Se llama solo con la partición de entrenamiento, para que las canciones de
    prueba no influyan en qué features se eligen.
    """
    X = df[features]
    dominant = X.apply(lambda s: s.value_counts(normalize=True).iloc[0])
    kept = [c for c in features if dominant[c] <= 0.95]

    rho = pd.DataFrame({dim: X[kept].corrwith(df[dim], method="spearman")
                        for dim in config.DIMENSIONS})
    songs = df.groupby("song_id")[[*kept, *config.DIMENSIONS]].mean()
    rho_song = pd.DataFrame({dim: songs[kept].corrwith(songs[dim], method="spearman")
                             for dim in config.DIMENSIONS})
    strength = rho.abs().max(axis=1)

    corr = X[kept].corr().abs()
    pairs = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1)).stack()
    for (a, b), _ in pairs[pairs > 0.95].sort_values(ascending=False).items():
        if a in kept and b in kept:
            kept.remove(a if strength[a] < strength[b] else b)

    sample = df.sample(min(len(df), 20_000), random_state=seed)
    mi = pd.DataFrame({dim: mutual_info_regression(sample[kept], sample[dim], random_state=seed)
                       for dim in config.DIMENSIONS}, index=kept)
    weak = ((rho.loc[kept].abs() < 0.05).all(axis=1) & (rho_song.loc[kept].abs() < 0.05).all(axis=1)
            & (mi < mi.median()).all(axis=1))
    return [c for c in kept if not weak[c]]
