"""Rutas y constantes del proyecto."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw" / "deam"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"

AUDIO_DIR = RAW_DIR / "audio"
FEATURES_DIR = RAW_DIR / "features"
ANNOTATIONS_DIR = RAW_DIR / "annotations"
AVERAGED_DIR = ANNOTATIONS_DIR / "annotations averaged per song"
RATER_DIR = ANNOTATIONS_DIR / "annotations per each rater"

FIGURES_DIR = ROOT / "reports" / "figures"
TABLES_DIR = ROOT / "reports" / "tables"

# Resolución temporal común a features y anotaciones dinámicas.
FRAME_SECONDS = 0.5
# DEAM descarta los primeros 15 s de anotación (tiempo de orientación del anotador).
ANNOTATION_START_SECONDS = 15.0

DIMENSIONS = ("valence", "arousal")

# Rangos de song_id de cada edición de MediaEval incluida en DEAM.
SUBSETS = {
    "2013": range(1, 1001),     # fragmentos de 45 s, sin WorkerId en las dinámicas
    "2014": range(1001, 2001),  # fragmentos de 45 s, con WorkerId
    "2015": range(2001, 2059),  # canciones completas, con WorkerId
}

# Centro de la escala estática (1 a 9) para definir cuadrantes.
STATIC_SCALE_CENTER = 5.0


def subset_of(song_id: int) -> str:
    """Devuelve la edición de DEAM a la que pertenece una canción."""
    for name, ids in SUBSETS.items():
        if song_id in ids:
            return name
    raise ValueError(f"song_id fuera de rango: {song_id}")
