# Emotion-based music recommender

Machine learning models that predict how a song feels, every half second, from its audio, and recommend songs with a similar emotional path. Master's thesis in Data Science, Universidad Icesi (2026), by Andrés Mauricio Fernández Daza. Advisor: Yesid Ospitia Medina.

The notebooks and code comments are in Spanish. [Versión en español](#versión-en-español) below.

## The idea

People feel the same song differently, but models are usually trained on the average of all listeners. This project first groups listeners by how they rate music, and then takes those groups into account when predicting emotion and recommending songs.

![Listener groups by bias and movement](reports/figures/08_grupos_oyentes.png)

## Results

| Question | Result |
|---|---|
| Can audio predict emotion? | R² of 0.62 for energy and 0.39 for valence on 2014 clips the model had not seen (gradient boosting) |
| Does it help to know the listener's group? | Error against each group's own curve drops 25% to 42% in two of the three groups. Almost all of the gain comes from adjusting the level |
| What about a new person? | After rating 10 songs, error drops 8% in valence and 10% in energy |
| Are the recommendations any good? | 58% of the suggested songs share the emotional quadrant of the reference song, against 31% at random |

![Error by listener group and model](reports/figures/09_comparacion_grupos.png)

*Error against each group's own curve (lower is better): general model, general model shifted by the group's bias, and a model trained for the group.*

**Limits.** On the 58 full-length songs from 2015 performance falls: R² is 0.22 for energy and negative for valence, and 36% of recommendations share the quadrant, against 25% at random.

## How it works

1. **Data:** [DEAM](https://cvml.unige.ch/databases/DEAM/), 1,802 songs with valence and energy (arousal) rated over time by several people, and 260 openSMILE audio features.
2. **Features:** 260 reduced to 160 by variance, redundancy and relevance.
3. **Listener groups:** k-means on how high each person rates and how much their ratings move.
4. **Models:** Ridge and gradient boosting, one general model and one per group.
5. **Recommender:** Dynamic Time Warping between the predicted emotional curves.

**Stack:** Python, pandas, scikit-learn, tslearn, SciPy, matplotlib, pytest.

---

# Versión en español

El proyecto predice la valencia y el arousal de una canción a partir de sus
características de audio, teniendo en cuenta la subjetividad del etiquetado
mediante el perfilado de grupos de oyentes, y recomienda canciones según la
similaridad de su trayectoria emocional. Se desarrolla sobre el dataset DEAM
siguiendo la metodología CRISP-DM.

## Estructura

```
├── data
│   ├── raw/deam          Datos originales de DEAM, nunca se modifican
│   │   ├── audio         1802 mp3
│   │   ├── features      260 features openSMILE por canción, cada 0.5 s
│   │   └── annotations   Valencia y arousal, promediadas y por anotador
│   ├── interim           Resultados intermedios reutilizables (cachés, desplazamientos)
│   └── processed         Conjuntos finales listos para modelar
├── notebooks             Análisis numerados en orden de ejecución
├── reports/figures       Figuras principales (el resto se genera al correr los notebooks)
├── src/mer               Código reutilizable del proyecto
│   ├── config.py         Rutas y constantes
│   ├── data.py           Carga de DEAM en tablas homogéneas
│   ├── audio.py          Verificación de la alineación entre audio y features
│   ├── preprocessing.py  Transformaciones para emparejar features y anotaciones
│   ├── agreement.py      Medidas de acuerdo y estabilidad entre anotadores
│   ├── features.py       Selección de features
│   ├── profiles.py       Perfilado de grupos de oyentes
│   ├── modeling.py       Entrenamiento y evaluación de los modelos
│   ├── recommender.py    Recomendador por trayectoria emocional
│   └── plotting.py       Estilo común de las figuras
└── tests                 Pruebas automáticas del código en src
```

Los notebooks solo contienen análisis; toda función que se usa más de una vez
vive en `src/mer`.

## Instalación

Requiere Python 3.11 o superior.

```bash
python -m venv .venv
.venv\Scripts\activate            # en Windows
pip install -e ".[notebooks,dev]"
```

## Uso

```bash
jupyter lab notebooks/            # abrir los análisis
pytest                            # ejecutar las pruebas
```

La primera ejecución de `01_eda_anotaciones.ipynb` genera en `data/interim`
la caché de anotaciones por anotador y la tabla de desplazamientos entre audio
y features (unos 10 minutos); las siguientes ejecuciones la reutilizan.

## Notebooks

| Notebook | Pregunta que responde |
|---|---|
| `01_eda_anotaciones` | Viabilidad del dataset, alineación de features, distribución emocional, subjetividad y estabilidad de los anotadores |
| `02_seleccion_features` | Qué features de openSMILE se descartan por varianza, redundancia y relevancia, y cuáles entran a los modelos |
| `03_perfiles_oyentes` | Cuántos grupos de oyentes hay y en qué se diferencian |
| `04_modelos` | Qué tan bien se predicen la valencia y el arousal, en general y por grupo |
| `05_arranque_en_frio` | Cómo personalizar la predicción para una persona nueva |
| `06_recomendador` | Qué tan buenas son las recomendaciones frente al azar y a las curvas reales |
| `07_validacion_agrupamiento` | Si los resultados se mantienen al cambiar la distancia o el agrupamiento |

## Datos

Los datos no están en el repositorio. Se descargan de la página de
[DEAM](https://cvml.unige.ch/databases/DEAM/) y se ubican en `data/raw/deam`,
en las carpetas `audio`, `features` y `annotations`.
