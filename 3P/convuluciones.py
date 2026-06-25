# -*- coding: utf-8 -*-
"""Ejemplo minimo de convolucion para introducir redes convolucionales.

Usa TensorFlow/NumPy para aplicar filtros y observar como los kernels resaltan
patrones locales antes de construir una CNN completa.
"""

import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

# 1. Creamos una "imagen" pequena de 5x5 en escala de grises.
# Cada numero representa la intensidad de un pixel:
# valores bajos = oscuro, valores altos = claro.
image = np.array([
    [10, 10, 10, 10, 10],
    [10, 50, 50, 50, 10],
    [10, 50, 100, 50, 10],
    [10, 50, 50, 50, 10],
    [10, 10, 10, 10, 10]
], dtype=np.float32)

# 2. TensorFlow no recibe una matriz 2D directamente para Conv2D.
# Necesita el formato: (cantidad_imagenes, alto, ancho, canales).
# En este caso:
# - 1 imagen
# - 5 filas
# - 5 columnas
# - 1 canal porque es escala de grises
image = image.reshape((1, 5, 5, 1))

# 3. Creamos una capa de convolucion.
# No colocamos activacion aqui porque queremos ver primero la convolucion pura.
conv_layer = tf.keras.layers.Conv2D(
    filters=1,
    kernel_size=(3, 3),
    strides=(1, 1),
    padding='valid',
    use_bias=False
)

# 4. Definimos manualmente el kernel/filtro de 3x3.
# Este es el filtro que se desliza sobre la imagen para detectar un patron.
#

kernel = np.array([
    [[0],  [1],  [2]],
    [[-1], [0],  [1]],
    [[-2], [-1], [0]]
], dtype=np.float32)

# 5. TensorFlow espera el kernel con formato:
# (alto_kernel, ancho_kernel, canales_entrada, filtros_salida).
# Por eso pasamos de 3x3 a 3x3x1x1.
kernel = kernel.reshape((3, 3, 1, 1))

# 6. Cargamos el kernel manual en la capa y aplicamos la convolucion.
# Como la imagen es 5x5 y el kernel es 3x3 con padding='valid',
# la salida queda de 3x3.
conv_layer.build((1, 5, 5, 1))
conv_layer.set_weights([kernel])
conv_output = conv_layer(image)

# 7. Aplicamos ReLU despues de la convolucion.
# ReLU convierte los valores negativos en 0 y deja iguales los positivos.
# Formula: ReLU(x) = max(0, x).
relu_output = tf.nn.relu(conv_output)

# 8. Aplicamos Max Pooling sobre la salida con ReLU.
# Max Pooling toma el valor mas grande dentro de una ventana.
# Aqui usamos ventanas de 2x2 y salto de 2.
# Para este caso, la matriz 3x3 queda reducida a 1x1 con padding='valid'.
pool_layer = tf.keras.layers.MaxPooling2D(
    pool_size=(2, 2),
    strides=(2, 2),
    padding='valid'
)
pool_output = pool_layer(relu_output)

# 9. Convertimos los tensores a matrices NumPy para imprimir y graficar.
conv_output = conv_output.numpy().reshape((3, 3))
relu_output = relu_output.numpy().reshape((3, 3))
pool_output = pool_output.numpy().reshape((1, 1))
kernel_2d = kernel.reshape((3, 3))

# Imprimir las matrices resultantes en la consola
print("Kernel usado:")
print(kernel_2d)

print("\nDiagonal principal del kernel:")
print(np.diag(kernel_2d))

print("\nMatriz resultante despues de Convolucion:")
print(conv_output)

print("\nMatriz resultante despues de Convolucion + ReLU:")
print(relu_output)

print("\nMatriz resultante despues de Max Pooling:")
print(pool_output)

# 10. Graficamos las cuatro etapas:
# imagen original, convolucion, convolucion + ReLU y max pooling.
plt.figure(figsize=(12, 3))

plt.subplot(1, 4, 1)
plt.title("Original")
plt.imshow(image.reshape(5, 5), cmap='gray')
plt.axis('off')

plt.subplot(1, 4, 2)
plt.title("Convolucion")
plt.imshow(conv_output, cmap='gray')
plt.axis('off')

plt.subplot(1, 4, 3)
plt.title("Convolucion + ReLU")
plt.imshow(relu_output, cmap='gray')
plt.axis('off')

plt.subplot(1, 4, 4)
plt.title("Max Pooling")
plt.imshow(pool_output, cmap='gray', vmin=0, vmax=max(1, relu_output.max()))
plt.text(
    0,
    0,
    f"{pool_output[0, 0]:.0f}",
    ha='center',
    va='center',
    color='red',
    fontsize=14,
    fontweight='bold'
)
plt.axis('off')

plt.tight_layout()
plt.show()
