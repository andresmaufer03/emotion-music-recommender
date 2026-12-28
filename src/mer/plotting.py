"""Estilo visual común para las figuras del informe."""

import matplotlib as mpl
import matplotlib.pyplot as plt

from mer import config

# Paleta categórica validada (orden fijo, nunca cíclico). Las tres primeras
# posiciones son seguras para daltonismo incluso en dispersión.
CATEGORICAL = ("#2a78d6", "#eb6834", "#1baf7a")
SUBSET_COLORS = dict(zip(("2013", "2014", "2015"), CATEGORICAL))
SEQUENTIAL = "#2a78d6"
DIMENSION_LABELS = {"valence": "Valencia", "arousal": "Energía"}
TEXT_PRIMARY, TEXT_SECONDARY, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def apply_style() -> None:
    mpl.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.edgecolor": TEXT_SECONDARY,
        "axes.labelcolor": TEXT_PRIMARY,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "xtick.color": TEXT_SECONDARY,
        "ytick.color": TEXT_SECONDARY,
        "legend.frameon": False,
        "lines.linewidth": 2,
    })


def save_figure(fig: plt.Figure, name: str) -> None:
    """Guarda la figura en reports/figures con el nombre dado (sin extensión)."""
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURES_DIR / f"{name}.png")
