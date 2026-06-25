# -*- coding: utf-8 -*-
"""Detecta rostros en una imagen usando Haar Cascade de OpenCV.

Entrada: ruta de imagen definida en el script.
Salida: ventana con rectangulos sobre los rostros detectados.
"""

"""
Created on Tue Aug  8 17:39:41 2023
Detecci[on de rostros]
@author: Usuario
"""

import cv2
faceClassif = cv2.CascadeClassifier('C:/material_python/proc_imag/haarcascade_frontalface_default.xml')
image = cv2.imread('C:/material_python/proc_imag/oficina.png')
#faceClassif = cv2.CascadeClassifier('C:/material_python/proc_imag/cars.xml')
#image = cv2.imread('C:/material_python/proc_imag/autos1.jfif')
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
faces = faceClassif.detectMultiScale(gray,
  scaleFactor=1.1,
  minNeighbors=5,
  minSize=(30,30),
  maxSize=(200,200))
for (x,y,w,h) in faces:
  cv2.rectangle(image,(x,y),(x+w,y+h),(0,255,0),2)
cv2.imshow('image',image)
cv2.waitKey(0)
cv2.destroyAllWindows()
