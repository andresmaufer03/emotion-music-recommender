"""Medidas de acuerdo entre anotadores sobre anotaciones dinámicas."""

from collections.abc import Sequence

import numpy as np
import pandas as pd

_KEYS = ["dimension", "song_id"]
_RATER_KEYS = [*_KEYS, "rater"]


def krippendorff_alpha_interval(df: pd.DataFrame, unit_cols: Sequence[str],
                                value_col: str = "value") -> float:
    """Alfa de Krippendorff con métrica de intervalo, en forma cerrada.

    Cada combinación de `unit_cols` es una unidad (por ejemplo, un instante de
    una canción) y cada fila un valor asignado por algún anotador. El alfa solo
    usa los valores agrupados por unidad, por lo que no necesita conocer la
    identidad del anotador. Las unidades con un único valor no son pareables y
    se descartan. alfa = 1 - Do / De, donde Do es el desacuerdo observado dentro
    de las unidades y De el esperado entre todos los valores (Krippendorff, 2011).
    """
    sizes = df.groupby(list(unit_cols))[value_col].transform("count")
    values = df.loc[sizes > 1, [*unit_cols, value_col]]
    values = values.assign(squared=values[value_col] ** 2)
    per_unit = values.groupby(list(unit_cols)).agg(
        m=(value_col, "count"), total=(value_col, "sum"), squares=("squared", "sum"))
    # Suma de (vi - vj)^2 sobre pares ordenados i != j = 2 (m sum v^2 - (sum v)^2).
    pair_sum = 2 * (per_unit["m"] * per_unit["squares"] - per_unit["total"] ** 2)
    n = per_unit["m"].sum()
    observed = (pair_sum / (per_unit["m"] - 1)).sum() / n
    expected = 2 * (n * values["squared"].sum() - values[value_col].sum() ** 2) / (n * (n - 1))
    return float(1 - observed / expected)


def dispersion_per_song(rater_dynamic: pd.DataFrame) -> pd.DataFrame:
    """Desviación estándar entre anotadores, promediada en el tiempo, por canción."""
    by_instant = rater_dynamic.groupby([*_KEYS, "time_s"], observed=True)["value"].std()
    return by_instant.groupby(level=_KEYS, observed=True).mean().rename("dispersion").reset_index()


def rater_vs_consensus(rater_dynamic: pd.DataFrame) -> pd.DataFrame:
    """Compara cada anotación con el consenso de los demás anotadores de la canción.

    El consenso se calcula dejando fuera al propio anotador (leave one out),
    para que su curva no se compare consigo misma. Por cada anotación devuelve:
      bias:      diferencia media frente al consenso (tiende a puntuar alto o bajo)
      movement:  desviación estándar de la propia curva (cuánto mueve el control)
      shape_r:   correlación de Pearson con el consenso (sigue o no la misma forma)
      is_flat:   la curva no cambia nunca (el anotador no movió el control)
    """
    df = rater_dynamic.copy()
    by_instant = df.groupby([*_KEYS, "time_s"], observed=True)["value"]
    total, count = by_instant.transform("sum"), by_instant.transform("count")
    df["consensus"] = (total - df["value"]) / (count - 1)
    df = df[count > 1]

    grouped = df.groupby(_RATER_KEYS, observed=True)
    own_c = df["value"] - grouped["value"].transform("mean")
    ref_c = df["consensus"] - grouped["consensus"].transform("mean")
    df = df.assign(cross=own_c * ref_c, own_sq=own_c**2, ref_sq=ref_c**2)

    summary = df.groupby(_RATER_KEYS, observed=True).agg(
        worker_id=("worker_id", "first"),
        n=("value", "size"),
        own_mean=("value", "mean"),
        ref_mean=("consensus", "mean"),
        cross=("cross", "sum"),
        own_sq=("own_sq", "sum"),
        ref_sq=("ref_sq", "sum"),
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        summary["bias"] = summary["own_mean"] - summary["ref_mean"]
        summary["movement"] = np.sqrt(summary["own_sq"] / (summary["n"] - 1))
        summary["shape_r"] = summary["cross"] / np.sqrt(summary["own_sq"] * summary["ref_sq"])
    summary["is_flat"] = summary["own_sq"] == 0
    summary = summary.replace([np.inf, -np.inf], np.nan)
    return summary[["worker_id", "bias", "movement", "shape_r", "is_flat"]].reset_index()


def split_half_reliability(df: pd.DataFrame, metric: str, person_col: str = "worker_id",
                           n_iter: int = 200, seed: int = 0) -> float:
    """Confiabilidad entre mitades de un rasgo por persona (Spearman Brown).

    Reparte al azar las anotaciones de cada persona en dos mitades, promedia el
    rasgo en cada una y correlaciona ambas mitades entre personas. Un valor
    cercano a 1 indica que el rasgo es propio de la persona y no del azar.
    """
    rng = np.random.default_rng(seed)
    estimates = []
    for _ in range(n_iter):
        halves = (df.assign(half=rng.random(len(df)) < 0.5)
                    .groupby([person_col, "half"])[metric].mean().unstack().dropna())
        r = halves[False].corr(halves[True])
        estimates.append(2 * r / (1 + r))
    return float(np.mean(estimates))


def variance_explained(df: pd.DataFrame, metric: str, group_col: str = "worker_id") -> float:
    """Proporción de la varianza de `metric` explicada por el grupo (eta cuadrado)."""
    values = df[[group_col, metric]].dropna()
    grand_mean = values[metric].mean()
    group_stats = values.groupby(group_col)[metric].agg(["count", "mean"])
    between = (group_stats["count"] * (group_stats["mean"] - grand_mean) ** 2).sum()
    total = ((values[metric] - grand_mean) ** 2).sum()
    return float(between / total)
