# Red neuronal para aproximar la hipotenusa desde datos de Excel.
# Entrada esperada: pitagoras.xlsx con dos catetos y una hipotenusa.
# Ajusta la ruta del archivo si se ejecuta fuera del equipo original.

library(nnet)
library(neuralnet)
library(caret)
library(lattice)
# después cargar el paquete con
library(readxl)
datos <-read_excel('C:/Mario/RCodigos/pitagoras.xlsx')
names(datos)
names (datos) = c("Cat1", "Cat2", "Hip")
names(datos)
summary(datos)

#Reservo 1/3 de los datos para test y 2/3 para train
fold.test <- sample(nrow(datos), nrow(datos) / 3)
test  <- datos[fold.test, ]
train <- datos[-fold.test, ]

#Genero el modelo neuronal indicando las variables 
#de entrada (catetos) y la salida (Hipotenusa)
ann <- neuralnet(Hip ~ Cat1 + Cat2, train, hidden = 10, rep = 3)
#Forma alternativa:
#neuralnet(formula = Hip ~ Cat1 + Cat2, data = train, hidden = 10,     rep = 3)

#Muestro la RN
plot(ann, rep = "best")

#Usamos gwplot() para obtener una representación de los pesos generalizados 
#(GW, Generalized Weights) de una variable de entrada respecto a una de salida
par(mfrow=c(1,2))#preparo la pantalla para mostrar dos gráficos
gwplot(ann, selected.covariate = 'Cat1', rep = 'best')
gwplot(ann, selected.covariate = 'Cat2', rep = 'best')

#Hacemos predicciones con conjunto de prueba test y almacenamos 
#en otro dataframe
output <- neuralnet::compute(ann, test[ , c("Cat1", "Cat2")], rep = 1)
predicciones<-data.frame(Real = test$Hip, Predicted = output$net.result, 
                         Error = abs(test$Hip - output$net.result) / test$Hip)
predicciones
