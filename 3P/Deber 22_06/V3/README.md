# V3 · Procesamiento de imágenes

## 1. Ejecución

Desde la raíz del repositorio, entra en la carpeta de la práctica:

```bash
cd "3P/Deber 22_06"
```

Instala las dependencias con Python 3.12. En los ejemplos, usa `py -3.12` en Windows o `python3.12` en Linux y macOS.

```bash
py -3.12 -m pip install -r V3/requirements.txt
```

Ejecuta el primer script para convertir la imagen a blanco y negro y agregar ruido:

```bash
py -3.12 V3/01_bn_y_ruido.py imagenes/anakin.jpg
```

Este script pregunta que tipo de ruido aplicar:

```text
1. Sal y pimienta
2. Gaussiano
```

Genera:

```text
V3/salidas/anakin_bn.png
V3/salidas/anakin_bnr.png
V3/salidas/anakin_comparacion_ruido.png
```

Ejecuta el segundo script usando la imagen con ruido:

```bash
py -3.12 V3/02_sin_ruido_y_laplace.py V3/salidas/anakin_bnr.png
```

Genera:

```text
V3/salidas/anakin_sin_ruido.png
V3/salidas/anakin_laplace.png
V3/salidas/anakin_comparacion.png
```

Si no quieres que se abra la ventana de comparacion, agrega `--no-show` al final del comando.

## 2. Funcionamiento de los algoritmos

Los scripts trabajan con filtros digitales en el dominio espacial. Esto significa que las operaciones se hacen directamente sobre los pixeles de la imagen y, en muchos casos, el nuevo valor de un pixel depende de los valores de sus vecinos. Esta idea aparece en los filtros de suavizado, reduccion de ruido y realce de bordes.

En `01_bn_y_ruido.py`, la imagen se lee con OpenCV mediante `cv2.imread`. Si esta a color, se convierte a escala de grises con:

```python
cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)
```

Esto transforma cada pixel a un nivel de intensidad entre `0` y `255`. En esta escala, `0` representa negro, `255` representa blanco y los valores intermedios representan distintos tonos de gris. Trabajar en escala de grises simplifica el procesamiento porque el algoritmo ya no necesita operar sobre tres canales de color.

Luego el primer script agrega ruido. En teoria, el ruido es informacion no deseada que contamina la imagen y puede representarse como:

```text
g(x,y) = f(x,y) + r(x,y)
```

`f(x,y)` es la imagen original, `r(x,y)` es el ruido y `g(x,y)` es la imagen contaminada. En el script esto se implementa de dos formas:

- Ruido sal y pimienta: la funcion `agregar_ruido_sal_pimienta` selecciona pixeles aleatorios y los cambia a `0` o `255`. Por eso aparecen puntos negros y blancos aislados. Este ruido corresponde al ruido impulsivo mencionado en la teoria.
- Ruido gaussiano: la funcion `agregar_ruido_gaussiano` suma valores aleatorios con distribucion normal a la intensidad de los pixeles. A diferencia del sal y pimienta, afecta la imagen de manera mas continua.

El primer script guarda tres resultados: la imagen en grises, la imagen en grises con ruido y una comparacion visual. La comparacion permite ver la progresion: entrada a color, escala de grises y grises con ruido.

En `02_sin_ruido_y_laplace.py`, la entrada ya es una imagen en escala de grises con ruido. Primero se aplica:

```python
cv2.medianBlur(imagen_con_ruido, kernel)
```

Este es un filtro de mediana. Segun la teoria, pertenece a los filtros espaciales no lineales de orden estadistico. Su funcionamiento consiste en tomar una ventana de vecinos alrededor de cada pixel, ordenar sus intensidades y reemplazar el pixel central por el valor que queda en la mitad. No calcula un promedio: selecciona la mediana.

La mediana es especialmente util contra el ruido sal y pimienta porque esos puntos negros o blancos suelen ser valores extremos. Al ordenar los vecinos, esos extremos quedan al inicio o al final, mientras que la mediana conserva un valor mas representativo del entorno. Por eso el script usa este filtro antes de aplicar el realce.

Despues del filtrado se aplica el operador de Laplace. En teoria, los filtros de realce buscan aumentar los cambios bruscos de intensidad, que normalmente corresponden a bordes o detalles. El Laplaciano es un operador de segunda derivada y es isotropico, es decir, responde a cambios sin depender de una direccion especifica.

En el script se usa este kernel:

```text
[ 1,  1,  1,
  1, -8,  1,
  1,  1,  1]
```

El centro tiene peso negativo y los vecinos tienen peso positivo. Si una zona es casi constante, la respuesta tiende a ser baja. Si hay un cambio brusco entre un pixel y sus vecinos, la respuesta aumenta y aparece un borde o detalle.

La teoria tambien indica que el Laplaciano es sensible al ruido. Por eso el flujo del segundo script no aplica Laplace directamente sobre la imagen ruidosa: primero reduce el ruido con mediana y luego realza los detalles. Esa relacion es importante porque, si se aplica Laplace antes de limpiar, tambien se realzan los puntos de ruido.

Para mejorar la nitidez se combina la imagen filtrada con la respuesta laplaciana mediante:

```text
imagen_mejorada = imagen - w * laplace
```

`w` es el peso del realce. En el script corresponde a `--laplace-weight`. Un valor mayor aumenta el efecto del Laplaciano, pero tambien puede producir bordes demasiado marcados. Al final, los valores se limitan al rango valido de una imagen de 8 bits, entre `0` y `255`, porque una imagen en escala de grises no puede guardar intensidades fuera de ese intervalo.

El segundo script guarda la imagen filtrada, la imagen con realce por Laplace y una comparacion final. Asi se puede observar el proceso completo: imagen ruidosa, resultado filtrado y realce por bordes.
