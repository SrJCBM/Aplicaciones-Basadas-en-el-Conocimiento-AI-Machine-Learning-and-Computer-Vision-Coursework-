# Estadistica basica con datos simulados.
# Revisa tendencia central, dispersion, forma, histogramas y pruebas de
# normalidad/aleatoriedad. Sirve como chuleta rapida para analisis descriptivo.

#ESTADISTICA BASICA
library(modeest)
library(moments)
library(tseries)
#PASO 1: Genero datos con n?meros aleatorios enttre 0 y 1
datos=runif(100)

#PASO 2: Algunas funciones de c?lculo general
length(datos) #cantidad de datos
datos1=log(datos) #genero otro grupo de datos negativos
exp(mean(datos1)) #obtengo el valor exponencial de la media
range(datos) #rango de datos
fivenum(datos) # 5valores: m?n, percetiles 25,50,75 y m?x

#PASO 3: Estad?sticos de tendencia central (se ubican al centro
#de los datos)
#Media, Mediana y Moda
mean(datos)
median(datos)
mfv(datos) #obtiene el valor m?s frecuente (moda)

#PASO 3: Estad?sticos de dispersi?n o variabilidad de datos respecto
#a su valor central
#Varianza, Desviaci?n est?ndar, Coef de variaci?n
var(datos)
sd(datos)
cv <- sd (datos) / mean (datos) * 100
#cv se usa para ver la variaci?n entre grupos de datos diferentes,
#por ejemplo para ver cu?l es la mejor inversi?n
#para una empresa

#PASO 4: Estad?sticos de forma, miden el grado de deformaci?n
#horizontal de apuntamiento de un conjunto de datos
#Asimetr?a, Curtosis
skewness(datos) #nos da el valor de la asimetria de los datos
#hay asimetr?a negativa, sim?trica y asimetr?a positiva
#En negativa, la cola se alarga para valores inferiores a la media
#En postiva, la cola se alarga para valores superiores a la media
#En simetr?ca, hay la misma cantida de elementos a la izquierda y derecha
#de la media. Coinciden la media, mediana y moda
kurtosis(datos) #nos da el achatamiento de la distribucion de los datos
#kurtosis 3 es normal, < 3 es m?s achatada, > 3 es m?s puntiaguda

# PASO 4: Histograma
hist(datos, main="Estudio en datos",xlab="clases(datos)",ylab="Frec")

# PASO 5: Diagrama de pastel
tipo<-rep(datos,1)
tipo[datos<=0.33] <- 'Baja'
tipo[datos>0.33 & datos<=0.66]<-'Media'
tipo[datos>0.66 & datos<=1.00]<-'Alta'
frecuencia<-table(tipo)
pie(frecuencia, labels=tipo, main="Pastel")

# PASO 5: Test t-student para verificar si la media muestral coincide
# con una valor te?rico (media te?rica). Es necesario que los datos
# tengan una distribuci?n normal
dnormales<-rnorm(100,mean=0,sd=1)
t.test(dnormales, alternative='greater',mu=0.6,conf.level=.95)
hist(dnormales, main="Estudio en datos",xlab="clases(datos)",ylab="Frec")
# mu es la media te?rica
# si p-value > 0.05 acepto Ho="datos tienen media mu" al 95% de confianza

# PASO 6: Test K-S para bondad de ajuste
#veo si se ajusta a normal
# si p-value > 0.05 acepto Ho="datos provienen de una distribuci?n normal"
ks.test(dnormales,"pnorm",mean(dnormales),sd(dnormales)) 

#veo si se ajusta a uniforme
# si p-value > 0.05 acepto Ho="datos provienen de una distribuci?n uniforme"
ks.test(dnormales,"punif")

#puedo ver si dos grupos de datos tienen la misma distribuci?n
# si p-value > 0.05 acepto Ho="datos provienen de una misma distribuci?n"
ks.test(datos,dnormales)

# PASO 7: test de Rachas para aleatoriedad
# si p-value > 0.05 acepto Ho="datos se generan aleatoriamente"
runs.test(as.factor(datos>median(datos)))


