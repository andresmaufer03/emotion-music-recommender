"""Perfilado de oyentes: rasgos por persona, agrupamiento y curvas por grupo."""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

# Rasgos estables por persona según el notebook 01, sección 6.
TRAITS = ["bias_valence", "bias_arousal", "movement_valence", "movement_arousal"]


def listener_traits(annotations: pd.DataFrame, min_songs: int = 10) -> pd.DataFrame:
    """Sesgo y movimiento medios de cada persona en valencia y arousal.

    `annotations` es la salida de `agreement.rater_vs_consensus` con WorkerId.
    Solo entran las personas con al menos `min_songs` canciones, para que el
    promedio de cada rasgo sea confiable. Devuelve una fila por persona con
    los cuatro rasgos de TRAITS y el número de canciones que anotó.
    """
    songs = annotations.groupby("worker_id")["song_id"].nunique()
    eligible = annotations[annotations["worker_id"].isin(songs[songs >= min_songs].index)]
    traits = eligible.pivot_table(index="worker_id", columns="dimension", observed=True,
                                  values=["bias", "movement"], aggfunc="mean")
    traits.columns = [f"{trait}_{dim}" for trait, dim in traits.columns]
    return traits[TRAITS].assign(n_songs=songs)


class ListenerGrouping:
    """K-means sobre los rasgos estandarizados de cada persona.

    Se estandariza porque el sesgo y el movimiento tienen escalas distintas y,
    sin hacerlo, el rasgo de mayor varianza decidiría solo los grupos. Los
    grupos se numeran de menor a mayor sesgo medio para que la numeración no
    dependa del azar del algoritmo.
    """

    def __init__(self, n_groups: int, seed: int = 0):
        self.n_groups, self.seed = n_groups, seed

    def fit(self, traits: pd.DataFrame) -> "ListenerGrouping":
        self.scaler_ = StandardScaler().fit(traits[TRAITS])
        z = self.scaler_.transform(traits[TRAITS])
        self.kmeans_ = KMeans(self.n_groups, n_init=50, random_state=self.seed).fit(z)
        mean_bias = pd.Series(self.kmeans_.cluster_centers_[:, :2].mean(axis=1))
        self.order_ = mean_bias.rank(method="first").astype(int).to_numpy()
        self.silhouette_ = float(silhouette_score(z, self.kmeans_.labels_))
        return self

    def predict(self, traits: pd.DataFrame) -> pd.Series:
        """Grupo (1 a n) del centro más cercano para cada persona."""
        labels = self.kmeans_.predict(self.scaler_.transform(traits[TRAITS]))
        return pd.Series(self.order_[labels], index=traits.index, name="group")


def group_curves(rater_dynamic: pd.DataFrame, groups: pd.Series) -> pd.DataFrame:
    """Curva promedio de cada grupo de oyentes en cada canción.

    Para cada canción, instante y grupo promedia las curvas de los miembros
    del grupo que anotaron esa canción. Es la Y de los modelos por grupo, del
    mismo modo que la curva promedio de DEAM es la Y del modelo general.
    Columnas: song_id, time_s, group, valence, arousal, n_raters.
    """
    df = rater_dynamic[rater_dynamic["worker_id"].isin(groups.index)]
    df = df.assign(group=df["worker_id"].map(groups))
    keys = ["song_id", "time_s", "group"]
    curves = df.pivot_table(index=keys, columns="dimension", values="value",
                            aggfunc="mean", observed=True)
    raters = df.groupby(["song_id", "group"])["worker_id"].nunique().rename("n_raters")
    curves = curves.reset_index().merge(raters.reset_index(), on=["song_id", "group"])
    curves.columns.name = None
    return curves[[*keys, "valence", "arousal", "n_raters"]]


def choose_k_table(traits: pd.DataFrame, ks=range(2, 7)) -> pd.DataFrame:
    """Silueta e inercia de k-means para cada número de grupos candidato."""
    rows = []
    for k in ks:
        model = ListenerGrouping(k).fit(traits)
        sizes = np.bincount(model.kmeans_.labels_)
        rows.append({"grupos": k, "silueta": model.silhouette_,
                     "inercia": model.kmeans_.inertia_,
                     "personas_grupo_mas_pequeno": int(sizes.min())})
    return pd.DataFrame(rows).set_index("grupos")
