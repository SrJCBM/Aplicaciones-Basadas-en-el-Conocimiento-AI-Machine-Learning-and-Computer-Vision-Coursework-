# Red neuronal para clasificar tipos de vino.
# Entrada esperada: wine.data con variables quimicas del dataset Wine.
# Incluye normalizacion, dummy coding, entrenamiento y evaluacion.

#I Cargamos el archivo de datos y vemos info basica
vino <- read.table("C:/Mario/RCodigos/wine.data", sep = ",", header = FALSE)
summary(vino)
names(vino)

#II Cambiamos/ponemos nombres a atributos
names (vino) = c("Type", "Alcohol", "Malic_acid", "Ash", 
                 "Alcalinity_of_ash", "Magnesium", "Total_phenols",
                 "Flavanoids","Nonflavanoid_phenols","Proanthocyanins",
                 "Color_intensity","Hue","OD280/OD315_diluted_wines","Proline")
names(vino)
summary(vino)

#II Podemos visualizar gráficamente la relación existente entre cada 
#una de las variables y si dicha relación podría ayudarnos a 
#clasificar el tipo de vino.
pairs(vino[2:14], col=vino$Type)

#A la vista de los resultados, puede resultar interesante hacer un 
#zoom específico sobre alguna de estas relacciones para visualizar con 
#más detalle el agrupamiento que se produce
library(ggplot2)
qplot(Alcohol, Flavanoids, data=vino, color=factor(Type), 
      geom=c("point","smooth"), main = "Flavanoids and Alcohol in Wine")

qplot(Magnesium, Proline, data=vino, color=factor(Type), 
      geom=c("point","smooth"), main = "Proline and Magnesium in Wine")
#En ambos gráficos puede observarse una interesante dependencia de las 
#variables usadas que podrían determinar el tipo de vino. Del mismo modo 
#también sería posible a través de estos análisis previos eliminar 
#alguna variable si consideramos que la misma no colabora positivamente 
#a realizar la clasificación.

#IV Normalización
#Durante el proceso de normalizado tenemos que abordar dos tareas diferentes:
#1. Codificar las variables de categoría. En nuestro caso la que 
#refleja el tipo de vino como 1, 2 ó 3.
#2. Estandarizar las variables numéricas. En nuestro caso son los 
#resultados análiticos cuantitativos que se recogen en el resto 
#de las variables.

#Normalizacion de categorias
#Para abordar esta tarea haremos dummy coding con la ayuda del 
#paquete R fastDummies y crearemos un nuevo dataframe.
library(fastDummies)
vino_dm <- dummy_cols(vino, select_columns = 'Type')
str(vino_dm)

#Normalización de Variables Numéricas
#Para la normalización de los valores de la variables definiremos 
#la siguiente función:
normaliza <- function(x) {return ((x-min(x))/(max(x)-min(x)))}

#Ahora aplicaremos la función creada normaliza a cada una de las columnas
vino_norm <- as.data.frame(lapply(vino_dm, normaliza))
summary(vino_norm)

#V Establecemos conjuntos de entrenamiento y prueba
set.seed(3141592) #necesario si se quiere reproducir de nuevo el mismo 
#código y obtener los mimsos resultados
index <- sample(nrow(vino_norm), round(0.75*nrow(vino_norm)))
train <- vino_norm[index,] # crea train a partir del indice de la muestra
test <- vino_norm[-index,] # crea test a partir del resto de la muestra
#head(train)

#VI Entrenar a nuestra red neuronal. Vamos a probar con la siguiente 
#topología de diseño:
#13 neuronas en la capa de entrada (una por cada una de las variables).
#3 neuronas en la capa de salida (una por cada uno de los tipos de vino).
#2 capas ocultas de 5 neuronas cada una.
# Además repetiremos el entrenamiento 5 veces con objeto de quedarnos 
#con la versión qu obtenga una menor error.
set.seed(3141592)
library(neuralnet)
ann_model <- neuralnet(Type_1+Type_2+Type_3~Alcohol
                       + Malic_acid+Ash + Alcalinity_of_ash + Magnesium
                       + Total_phenols + Flavanoids + Nonflavanoid_phenols
                       + Proanthocyanins + Color_intensity + Hue
                       + OD280.OD315_diluted_wines + Proline, 
                       data=train, 
                       hidden=c(5,5), 
                       lifesign = "minimal", 
                       linear.output = FALSE, 
                       rep =10)
plot(ann_model, rep="best")

#VII Aplicamos el modelo a conjunto test
#A continuación vamos a determinar la validez del modelo 
#aplicándolo al grupo de datos test y echando un vistazo a los 
#resultados de la predicción.
ann_pred <- neuralnet::compute(ann_model,test[,2:14])
head(ann_pred$net.result)

#Redondeemos los resultados para tener un resultado claro en 
#el clasificador
ann_pred_round <- as.data.frame(round(ann_pred$net.result))
head(ann_pred_round, 10)

#VIII Evaluación del modelo
#Ahora necesitamos comparar la predicción de la clasificación con la 
#clasificación real del conjunto test. Haremos la correspondiente 
#tabla de contingencia con la ayuda del paquete R gmodels. 
#Primero vamos a convertir en un vector la predicción:
predic<-max.col(ann_pred_round)
head(predic, 100)
#Seguidamente hacemos lo mismo con la clasificación correcta de test
test_res <- max.col(test[,15:17])

head(test_res, 100)
library(gmodels)
CrossTable(x=test_res, y=predic,dnn = c("Real","Pred"))

#Tambien podemos evaluar la red neuronal recurririendo al 
#paquete R caret que nos genera igualmente una matriz de 
#confusión además de otros indicadores más avanzados sobre 
#la bondad del modelo.
library(caret)
confusionMatrix(table(test_res, predic))

#Puedo calcular porcentaje de aciertos de forma aletrnativa
mc <- table(test_res,predic, dnn = c("Real","Prediccion"))
aciertos <- sum(diag(mc))/nrow(test)*100
aciertos
