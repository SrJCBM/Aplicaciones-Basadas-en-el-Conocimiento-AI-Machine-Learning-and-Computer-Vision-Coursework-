# Clasificacion KNN con el dataset Iris.
# Se separa entrenamiento/prueba, se ajusta k con train.kknn y se mide
# precision mediante matrices de confusion.

#K-NN: K vecinos cercanos
data <-iris
head(data)

#Mediante un muestreo aleatorio, separamos el conjunto de 
#entrenamiento y el cojunto de prueba. Supongamos 100 
#observaciones de entrenamiento y 50 de prueba.
set.seed(2020)
muestra       <- sample(1:150, 100)
entrenamiento <- data[muestra,]
prueba        <- data[-muestra,]
dim(entrenamiento)[1]
dim(prueba)[1]

#Construimos el modelo ajustado con los datos de entrenamiento. 
#Para este ejemplo utilizaremos la libreria kknn. En esta paquetería 
#se usa la función `train.kknn, a la cual se le debe indicar 
#el valor máximo de k que el modelo puede usar y él determina 
#el valor óptimo.
library(kknn)
modelo <- train.kknn(Species ~ ., data = entrenamiento, kmax = 15)
modelo

#El mejor K coincide en este caso con kmax
#Notemos que encuentra como valor óptimo k=9 vecinos. Podemos 
#correr el modelo con los datos de entrenamiento para revisar 
#el margen de error.

entre <- predict(modelo, entrenamiento[,-5]) #5 es col predictora
tt  <- table(entrenamiento[,5],entre)
tt

#Podemos observar en la tabla, en las filas la clasificación real y 
#en las columnas la predicción. La presición del modelo respecto 
#a las observaciones de entrenamiento sería:
precision <- (sum(diag(tt)))/sum(tt)
precision

#Ahora, veamos que tan buena es la predicción para el conjunto de prueba.
pred    <- predict(modelo, prueba[,-5])
tabla   <- table(prueba[,5],pred)
tabla
preci   <- (sum(diag(tabla)))/sum(tabla)
preci


