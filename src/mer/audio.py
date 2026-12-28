"""Verificación de la correspondencia temporal entre audio y features."""

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
import soundfile as sf

from mer import config
from mer.data import load_features, song_ids

_ENERGY_FEATURE = "pcm_RMSenergy_sma_amean"


def frame_rms(song_id: int) -> np.ndarray:
    """Energía RMS del mp3 en ventanas no solapadas de 0.5 s."""
    signal, sample_rate = sf.read(config.AUDIO_DIR / f"{song_id}.mp3", always_2d=True)
    mono = signal.mean(axis=1)
    hop = int(sample_rate * config.FRAME_SECONDS)
    n_frames = len(mono) // hop
    windows = mono[: n_frames * hop].reshape(n_frames, hop)
    return np.sqrt((windows**2).mean(axis=1))


@dataclass(frozen=True)
class Alignment:
    song_id: int
    audio_seconds: float
    features_seconds: float
    offset_seconds: float  # posición del inicio del mp3 dentro de las features
    correlation: float     # correlación de energía en el mejor desplazamiento
    margin: float          # diferencia con el mejor desplazamiento no vecino


def estimate_offset(song_id: int) -> Alignment:
    """Encuentra en qué punto de las features empieza el audio distribuido.

    Desliza la curva de energía del mp3 sobre la energía RMS calculada por
    openSMILE y elige el desplazamiento con mayor correlación de Pearson. El
    margen frente al siguiente mejor pico (excluyendo los vecinos inmediatos)
    indica qué tan inequívoca es la alineación.
    """
    audio = frame_rms(song_id)
    energy = load_features(song_id)[_ENERGY_FEATURE].to_numpy()
    # Se recortan los bordes para tolerar diferencias de uno o dos frames.
    length = min(len(audio), len(energy)) - 2
    reference = audio[:length]
    scores = np.array([
        np.corrcoef(reference, energy[start:start + length])[0, 1]
        for start in range(len(energy) - length + 1)
    ])
    best = int(np.nanargmax(scores))
    others = np.delete(scores, range(max(best - 2, 0), min(best + 3, len(scores))))
    runner_up = np.nanmax(others) if others.size else np.nan
    return Alignment(
        song_id=song_id,
        audio_seconds=len(audio) * config.FRAME_SECONDS,
        features_seconds=len(energy) * config.FRAME_SECONDS,
        offset_seconds=best * config.FRAME_SECONDS,
        correlation=float(scores[best]),
        margin=float(scores[best] - runner_up),
    )


def estimate_all_offsets() -> pd.DataFrame:
    """Alineación de todas las canciones, guardada en data/interim (tarda unos minutos)."""
    cache_path = config.INTERIM_DIR / "feature_offsets.csv"
    if cache_path.exists():
        return pd.read_csv(cache_path)
    df = pd.DataFrame([asdict(estimate_offset(song_id)) for song_id in song_ids()])
    config.INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache_path, index=False)
    return df
