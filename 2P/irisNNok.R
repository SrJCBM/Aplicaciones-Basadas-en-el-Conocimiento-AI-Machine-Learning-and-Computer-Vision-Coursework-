# Red neuronal para clasificar especies del dataset Iris.
# Divide los datos en entrenamiento/prueba, entrena con neuralnet y compara
# etiqueta real contra prediccion aproximada.

library(neuralnet)
#datos <- read.table("C:/Mario/RCodigos/iris.data", sep = ",", header = FALSE)
data(iris)
head(iris)
fold.test <- sample(nrow(iris), nrow(iris) / 3)
test <- iris[fold.test, ]
train <- iris[-fold.test, ]

ann <- neuralnet(as.numeric(Species) ~ Sepal.Length + Sepal.Width + 
                   Petal.Length + Petal.Width, train, hidden = c(10,5))
ann
plot(ann, rep = "best")
par(mfrow=c(2,2))
gwplot(ann, selected.covariate = "Sepal.Length")
gwplot(ann, selected.covariate = "Sepal.Width")
gwplot(ann, selected.covariate = "Petal.Length")
gwplot(ann, selected.covariate = "Petal.Width")

output <- compute(ann, test[ , c("Sepal.Length", "Sepal.Width", 
                                 "Petal.Length", "Petal.Width")])

result <- data.frame(
  Real = test$Species, 
  Predicted = levels(iris$Species)[round(output$net.result)])
result
