# Regresion logistica binaria con datos Titanic.
# Entrena un GLM binomial para estimar probabilidad de supervivencia y aplica
# un umbral de decision para convertir probabilidades en clases.

#REGRESION LOGISTICA BINARIA
#Otro modelo de predicción de aprendizaje supervisado es el de 
#regresión logística. Se trata de un tipo de análisis de regresión 
#utilizado para predecir el resultado de una variable categórica 
#(aquella que puede adoptar un número limitado de categorías) en 
#función de las variables predictoras. Este modelo se enmarca dentro 
#de los modelos denominados de predicción lineal generalizados o glm 
#como son conocidos por sus siglas en inglés. Con el adjetivo binario 
#nos referimos a las predicciones sobre variables binarias o dicotómicas 
#que simplemente tratan de decir si algo es 1 o 0, SI o NO.

# echamos un vistazo a los datos
library(e1071)
#Cargamos los datos del Titanic
data("Titanic")
head(Titanic)
Titanic_df=as.data.frame(Titanic)
table(Titanic_df$Survived)

# creamos una partición para crear un conjunto de test y otro de entrenamiento
library(caret)
set.seed(125)
# creamos un vector de particion sobre la variable Survived
# el tamaño de muestra será de 75%
trainIndex=createDataPartition(Titanic_df$Survived, p=0.70)$Resample1
# definimos los dos conjuntos de muestra
d_titanic_train=Titanic_df[trainIndex, ] # conjunto entrenamiento
d_titanic_test= Titanic_df[-trainIndex, ] # conjunto de test

#Una vez tenemos los conjuntos de test y de aprendizaje creamos el 
#modelo, usando la misma simbología que en el caso de los modelos 
#de naive_bayes. La peculiaridad de glm() es que tenemos que 
#identificar un umbral de probabilidad a partir del que consideramos
#el pronostico 0 o 1.

# Construimos el modelo de predicción con la función glm
m_glm <- glm(Survived ~ Class+Sex, data = d_titanic_train, family = "binomial")
# resumen del modelo
summary(m_glm)

# vemos las predicciones en el conjunto de test
d_titanic_test$pred<-predict(m_glm, d_titanic_test, type= "response")

# Hacemos el resumen gráfico del resultado
hist(100*d_titanic_test$pred, col="skyblue",
     main=" resultados modelo glm() sobre datos Titanic test",
     xlab="Probabilidad en % de supervivencia",
     ylab="Frecuencia")

# Marcamos un umbral en el que consideramos el pronostico como donación
# este umbral lo ponemos en un valor del 60%
abline(v= 60,col= "navy", lwd=3) # marcamos el umbral de supervivencia

d_titanic_test$pred_final_60 <- ifelse(d_titanic_test$pred > 0.6, 1, 0)
# resumen de resultados
table(d_titanic_test$pred_final_60)
