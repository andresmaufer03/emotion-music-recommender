"""Partición, modelos y métricas para predecir valencia y arousal por instante."""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from mer import config

QUADRANTS = {(True, True): "Q1", (False, True): "Q2", (False, False): "Q3", (True, False): "Q4"}


def quadrant(static: pd.DataFrame) -> pd.Series:
    """Cuadrante de cada canción según su calificación estática (centro 5)."""
    center = config.STATIC_SCALE_CENTER
    keys = zip(static["valence_mean"] > center, static["arousal_mean"] > center)
    return pd.Series([QUADRANTS[k] for k in keys], index=static.index, name="quadrant")


def split_songs(song_ids, strata: pd.Series, test_size: float = 0.2, seed: int = 0):
    """Separa canciones (no instantes) en entrenamiento y prueba, estratificando por cuadrante.

    Se separa por canción porque los instantes de una misma canción se parecen
    mucho entre sí; si quedaran repartidos, el modelo se evaluaría sobre
    canciones que ya vio.
    """
    song_ids = np.asarray(sorted(song_ids))
    train, test = train_test_split(song_ids, test_size=test_size, random_state=seed,
                                   stratify=strata.loc[song_ids])
    return set(train), set(test)


def make_model(kind: str):
    """Regresor de un instante a partir de sus features.

    ridge:    regresión lineal con penalización L2; línea base interpretable.
    boosting: árboles de decisión en secuencia (gradient boosting), que captan
              relaciones no lineales e interacciones entre features.
    """
    if kind == "ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=10.0))
    if kind == "boosting":
        return HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                             min_samples_leaf=40, l2_regularization=1.0,
                                             early_stopping=True, validation_fraction=0.1,
                                             random_state=0)
    raise ValueError(kind)


def scores(y_true, y_pred) -> dict:
    """RMSE (error típico en la escala de menos 1 a 1), R2 y correlación de Pearson."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    residual = y_true - y_pred
    return {"RMSE": float(np.sqrt(np.mean(residual**2))),
            "R2": float(1 - np.sum(residual**2) / np.sum((y_true - y_true.mean()) ** 2)),
            "r": float(np.corrcoef(y_true, y_pred)[0, 1])}
