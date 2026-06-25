# 3P - Procesamiento de imagenes y deep learning

Practicas del tercer parcial sobre OpenCV, filtros de imagen, deteccion de
rostros, convoluciones y redes neuronales convolucionales.

## Archivos base

- `imgBases.py`: operaciones basicas con OpenCV.
- `imgbordes.py`: deteccion de bordes, centroides y mascaras.
- `imgFiltroGauss.py`: suavizado con filtro gaussiano.
- `imgfiltros.py`: comparacion de filtros.
- `imghistograma.py`: histograma en escala de grises.
- `imghistogrcolor.py`: histogramas por canal de color.
- `imgsegmentacion.py`: segmentacion basica de imagenes.
- `proc_imag2_nitidez.py`: filtros para mejorar nitidez.
- `proc_imag3_contornos.py`: deteccion de contornos.
- `detecfaces.py`: deteccion facial con Haar Cascade.
- `convuluciones.py`: demostracion de convoluciones.
- `tensorflow8.py`: CNN didactica para gatos y perros.

## Subcarpetas

- `Actividad 22_06/`: clasificacion de marcas de carros con CNN,
  MobileNetV2, EfficientNet y ensembles.
- `Deber 22_06/`: practica de ruido, filtrado y realce por Laplace.

## Requisitos generales

```bash
pip install opencv-python numpy matplotlib tensorflow
```

Algunos scripts usan rutas absolutas como `C:/codpython/...`. Para ejecutarlos
en otro equipo, actualiza la ruta de la imagen o coloca las imagenes junto al
script y usa rutas relativas.

## Ejecucion

```bash
python imgBases.py
python imghistograma.py
python detecfaces.py
```

Los scripts de deep learning pueden tardar mucho mas y requieren revisar el
README de su carpeta.
