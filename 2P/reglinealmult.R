# Regresion lineal multiple con state.x77.
# Objetivo: predecir esperanza de vida usando variables socioeconomicas,
# seleccionando predictores con stepwise/AIC y validando supuestos.
#
#Un estudio quiere generar un modelo que permita 
#predecir la esperanza de vida media de los habitantes 
#de una ciudad en funci?n de diferentes variables. 
#Se dispone de informaci?n sobre: habitantes, analfabetismo, 
#ingresos, esperanza de vida, asesinatos, universitarios, 
#heladas, ?rea y densidad poblacional.

#PASO 1: Cargamos el data set
# El data set empleado es el state.x77
# Para facilitar su interpretaci?n se renombra y se modifica
library(dplyr)
datos <- as.data.frame(state.x77)
datos <- rename(habitantes = Population, analfabetismo = Illiteracy,
                ingresos = Income, esp_vida = `Life Exp`, asesinatos = Murder,
                universitarios = `HS Grad`, heladas = Frost, area = Area,
                .data = datos)
datos <- mutate(.data = datos, densidad_pobl = habitantes * 1000 / area)

# Calculamos la mediana de universitarios para usarla como frontera
mediana_univ <- median(datos$universitarios)

# Creamos la variable dependiente binaria (alto_univ): 1 si supera la mediana, 0 si no
datos <- mutate(.data = datos, alto_univ = ifelse(universitarios >= mediana_univ, 1, 0))

#PASO 2: Analizar relaci?n entre variables
#para ver cu?les pueden ser los mejores predictores para el modelo, es
#decir, qu? variables presentan relaciones de tipo no lineal 
#(por lo que no pueden ser incluidas)
#round(cor(x = datos, method = "pearson"), 3)
cor(x = datos, method = "pearson")
#A modo complementario, es recomendable representar 
#la distribuci?n de cada variable mediante histogramas.
library(psych)
multi.hist(x = datos, dcol = c("blue", "red"), dlty = c("dotted", "solid"),
           main = "")
#Otros paquetes permiten representar a la vez 
#los diagramas de dispersi?n, los valores de correlaci?n para 
#cada par de variables y la distribuci?n de cada una de las variables.
library(GGally)
ggpairs(datos, lower = list(continuous = "smooth"),
        diag = list(continuous = "barDiag"), axisLabels = "none")

#PASO 3: Generar el modelo
#En este caso se va a emplear el m?todo mixto iniciando el modelo 
#con todas las variables como predictores y realizando 
#la selecci?n de los mejores predictores con la medici?n Akaike(AIC).
modelo_cuadratico <- lm(esp_vida ~ habitantes + I(habitantes^2) + ingresos + 
                          analfabetismo + asesinatos + universitarios + 
                          heladas + area + densidad_pobl, data = datos)
#Se aprecia que el modelo con todas las variables introducidas 
#como predictores tiene un R2 alta (0.7501), es capaz de explicar 
#el 75,01% de la variabilidad observada en la esperanza de vida
#El p-value del modelo es significativo (3.787e-10) 
#por lo que se puede aceptar que el modelo no es por azar, 
#al menos uno de los coeficientes parciales de regresi?n es distinto de 0. 
#Muchos de ellos no son significativos, lo que es un indicativo 
#de que podr?an no contribuir al modelo.

#PASO 4: Selecci[on de los mejores predictores
#En este caso se van a emplear la estrategia de stepwise mixto. 
#El valor matem?tico empleado para determinar la calidad del 
#modelo va a ser Akaike(AIC).
step(object = modelo_cuadratico, direction = "both", trace = 1)

#El mejor modelo resultante del proceso de selecci?n ha sido:
modelo <- (lm(formula = esp_vida ~ habitantes + asesinatos + universitarios +
                heladas, data = datos))
summary(modelo)

#PASO 5: Validaci?n de condiciones para la regresi?n m?ltiple lineal
#Esta condici?n se puede validar bien mediante diagramas de dispersi?n 
#entre la variable dependiente y cada uno de los predictores 
#(como se ha hecho en el an?lisis preliminar) o con diagramas 
#de dispersi?n entre cada uno de los predictores y los residuos del modelo. 
#Si la relaci?n es lineal, los residuos deben de distribuirse 
#aleatoriamente en torno a 0 con una variabilidad constante a 
#lo largo del eje X. Esta ?ltima opci?n suele ser 
#m?s indicada ya que permite identificar posibles datos at?picos.
library(ggplot2)
library(gridExtra)
plot1 <- ggplot(data = datos, aes(habitantes, modelo$residuals)) +
  geom_point() + geom_smooth(color = "firebrick") + geom_hline(yintercept = 0) +
  theme_bw()
plot2 <- ggplot(data = datos, aes(asesinatos, modelo$residuals)) +
  geom_point() + geom_smooth(color = "firebrick") + geom_hline(yintercept = 0) +
  theme_bw()
plot3 <- ggplot(data = datos, aes(universitarios, modelo$residuals)) +
  geom_point() + geom_smooth(color = "firebrick") + geom_hline(yintercept = 0) +
  theme_bw()

plot4 <- ggplot(data = datos, aes(heladas, modelo$residuals)) +
  geom_point() + geom_smooth(color = "firebrick") + geom_hline(yintercept = 0) +
  theme_bw()
grid.arrange(plot1, plot2, plot3, plot4)

#Vemos que se cumple la linealidad para todos los predictores

#PASO 6: Verifico distribucion normal de los residuos
qqnorm(modelo$residuals)
qqline(modelo$residuals)
#Aplico Ho:los residuos provienen de una distribucion normal
#Uso test de Shapiro
shapiro.test(modelo$residuals)
#Vemos que pvalue es grande, entonces acepto Ho (mayor que 5%)

#PASO 7: Verifico variabilidad constante de los residuos (Homocedasticidad)
ggplot(data = datos, aes(modelo$fitted.values, modelo$residuals)) +
  geom_point() +
  geom_smooth(color = "firebrick", se = FALSE) +
  geom_hline(yintercept = 0) +
  theme_bw()
#Aplico test de Breusch-Pagan Ho:los residuos cumplen la homocedasticidad
library(lmtest)
bptest(modelo)
#De la salida anterior se observa que el valor-P es mayor
#que el nivel de significancia usual de 5%,
#por lo tanto, hay evidencias para decir que se cumple 
#la homocedasticidad de los residuos 

#PASO 8: Matriz de correlacion entre predictores
library(corrplot)
corrplot(cor(dplyr::select(datos, habitantes, asesinatos,universitarios,heladas)),
         method = "number", tl.col = "black")
#Se aprecia que no hay predictores que muestren una 
#correlaci?n lineal muy alta
