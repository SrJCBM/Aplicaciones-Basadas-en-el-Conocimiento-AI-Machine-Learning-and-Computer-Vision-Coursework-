# 2P - Estadistica y aprendizaje automatico

Practicas del segundo parcial con estadistica descriptiva, modelos de
regresion, clasificacion, clustering y redes neuronales.

## Archivos principales

- `EstadisticaBasica.R`: medidas descriptivas, pruebas de normalidad y rachas.
- `Knn01.R`: clasificacion KNN con el dataset Iris.
- `KmeansIris.R`: clustering K-means y visualizacion con PCA.
- `irisNNok.R`: red neuronal para clasificar especies de Iris.
- `reglinealmult.R`: regresion lineal multiple con `state.x77`.
- `reglogbinaria.R`: regresion logistica binaria con datos Titanic.
- `RNpitagExcelOk.R`: red neuronal para aproximar hipotenusa desde Excel.
- `RNvino.R`: red neuronal para clasificar vinos.
- `limpiar_starwarsOK.R`: limpieza de datos con `tidyverse`.
- `PERCEPT.CPP`: perceptron en C++.
- `convuluciones.py`: ejemplo de convoluciones/kernel en Python.

## Requisitos

En R instala los paquetes que correspondan al script:

```r
install.packages(c(
  "caret", "cluster", "dplyr", "factoextra", "fastDummies",
  "GGally", "ggplot2", "kknn", "modeest", "moments",
  "neuralnet", "psych", "readxl", "tidyverse", "tseries"
))
```

En Python:

```bash
pip install numpy opencv-python matplotlib
```

## Datos externos

Algunos scripts usan rutas locales como `C:/Mario/RCodigos/...`. Para ejecutar
en otro equipo, cambia esas rutas por rutas relativas o coloca los archivos de
datos en una carpeta `datos/`.

## Ejecucion

```r
source("Knn01.R")
source("KmeansIris.R")
```

```bash
python convuluciones.py
g++ PERCEPT.CPP -o percept
./percept
```
