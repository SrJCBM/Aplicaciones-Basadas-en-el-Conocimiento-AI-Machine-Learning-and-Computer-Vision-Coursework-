# -*- coding: utf-8 -*-
"""Aplica kernels de convolucion para visualizar efectos sobre una imagen.

Cambiar el kernel permite observar suavizado, realce o deteccion de bordes.
Mantener los kernels pequenos ayuda a entender cada operacion manualmente.
"""

"""
Created on Wed Jun 10 06:52:51 2026

@author: Usuario
"""

import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

# crear una imagen simple en escala de grises de 5×5 usando NumPy
image = np.array([
    [10, 10, 10, 10, 10],
    [10, 50, 50, 50, 10],
    [10, 50,100, 50, 10],
    [10, 50, 50, 50, 10],
    [10, 10, 10, 10, 10]
], dtype=np.float32)

# redimensionamos la imagen
image = image.reshape((1, 5, 5, 1))

# Crear una capa de convolución
# Crea una capa de convolución 2D usando Tensorflow. Aquí:
# filters=1 : Produce un mapa de características de salida.
# kernel_size=(3,3) : Utiliza un filtro de 3×3
# strides=(1,1) : Mueve el filtro un píxel a la vez.
# padding='valid' : Sin relleno (el tamaño de la salida se reduce)
conv_layer = tf.keras.layers.Conv2D(
    filters=1,
    kernel_size=(3,3),
    strides=(1,1),
    padding='valid',
    use_bias=False
)

# Establecer manualmente los pesos del kernel
kernel = np.array([
    [[1], [0], [-1]],
    [[1], [0], [-1]],
    [[1], [0], [-1]]
], dtype=np.float32)


kernel = kernel.reshape((3,3,1,1))

# Aplicar la convolución
conv_layer.build((1,5,5,1))
conv_layer.set_weights([kernel])

output = conv_layer(image)

output = output.numpy().reshape((3,3))

print(output)

plt.subplot(1,2,1)
plt.title("Original")
plt.imshow(image.reshape(5,5), cmap='gray')

plt.subplot(1,2,2)
plt.title("After Convolution")
plt.imshow(output, cmap='gray')

plt.show()
