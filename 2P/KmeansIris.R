# Clustering no supervisado con Iris.
# Usa K-means, PCA y visualizaciones para comparar clusters contra especies
# reales. Las etiquetas reales se usan solo para interpretar el resultado.

#Kmeans con iris
#PASO 1: cargo librerias

library(ggplot2)
library(car)
library(dplyr)
library(factoextra)
library(cluster)
library(simstudy)
library(data.table)
library(tidyverse)
library(PerformanceAnalytics)
library(corrr)

#PASO 2: Análisis exploratorio de los datos
df <- data.frame(iris)
iris.2 <- iris[,-5] #todas las columnas menos cible
species <- iris[,5] #columna cible
di=data.frame(df) %>% 
  mutate(Species=dplyr::recode(Species,
                               setosa="st",
                               versicolor="vs",
                               virginica="vg")) #cambio etiquetas en cible 
pairs(di[,1:4], col = species,lower.panel = NULL)
par(xpd = TRUE)
legend(x = 0.04, y = 0.5, cex = 1,
       legend=as.character(levels(species)),
       fill = unique(species))
par(xpd = NA)

#En los resultados del análisis exploratorio se evidencia que para 
#varias combinaciones de variables pueden formarse grupos diferenciados, 
#especialmente de la especie setosa. Sabiendo esto, se justifica 
#intentar correr los métodos de clasificación de clusters.

#PASO 3: Método de K-means
#Este algoritmo de clasificación no supervisada agrupa objetos en 
#k grupos basándose en la mínima suma de distancias entre cada objeto 
#y el centroide de su grupo o cluster.
set.seed(20)
k.means.fit <-kmeans(di[,1:4], 3, nstart = 10)
k.means.fit
#Se eligieron 3 clústers (centros) debido al análisis exploratorio 
#que se realizó. Ya se ha realizado una primera clasificación, 
#¿pero qué tanta coincidencia tiene esta clasificación?

k.means.fit$centers
k.means.fit$ifault
grupos=k.means.fit$cluster
table(di$Species,grupos) #Matriz de confusión primaria

#Preparamos datos para mostrar mas claramente matriz de confusion
dif=data.frame(di,grupos)
dif=data.frame(dif) %>% 
  mutate(grupos=dplyr::recode(grupos,
                              "3"="st",
                              "2"="vs",
                              "1"="vg")) #reetiquetamos cible
table(dif$grupos,dif$Species)#Matriz de confusion final
#Al observar la matriz de confusión, se aprecia que la especie 
#setosa quedó totalmente clasificada en un grupo, 
#48 de los datos de versicolor fueron agrupados mientras que dos 
#datos quedaron dentro de otro grupo. Virginica es el que presenta 
#datos más confusos, ya que 16 de los 50 datos se encuentran 
#en otro grupo junto con Versicolor.

#PASO 4: Combinación K-means y PCA (Analisis de Componenetes Principales)
#A pesar de que la agrupación de variables puede ayudar en el 
#análisis de la totalidad de datos, el proceso se hace cada vez más 
#demandante entre mayor sea el número de variables. Por esta razón el PCA 
#se hace una herramienta importante para identificar las variables 
#que mayor aportan a la variabilidad de datos y trabajar con estas únicamente.

d2 <- scale(di[,1:4])#siempre escalamos los datos antes de aplicar PCA
rownames(d2) <- di$Species

fviz_nbclust(x = d2, FUNcluster = kmeans, method = "wss", k.max = 15, 
             diss = get_dist(d2, method = "euclidean"), nstart = 50)
#La figura de números óptimos de clusters indica que, con los datos 
#actuales, puede hacerse una clasificación de máximo 15 clusters, 
#aunque ya se ha evidenciado que tres clusters pueden ser suficientes.
set.seed(123)
d2f=data.frame(d2)
km_clusters <- kmeans(x = d2f, centers = 3, nstart = 50)

# Las funciones del paquete factoextra emplean el nombre de las filas del
# dataframe que contiene los datos como identificador de las observaciones.
# Esto permite añadir labels a los gráficos.
fviz_cluster(object = km_clusters, data = d2f, show.clust.cent = TRUE,
             ellipse.type = "euclid", star.plot = TRUE, repel = TRUE,
             pointsize=0.5,outlier.color="darkred") +
  labs(title = "Resultados clustering K-means") +
  theme_bw() +  theme(legend.position = "none")
#En esta imagen se combinan el método K-Means con PCA. Los dos 
#componentes graficados representan 95% de la variabilidad de los datos, 
#por lo que es más que suficiente trabajar con estos dos elementos.

#Se puede realizar unos ajustes para mejorar la presentación de los clusters.
require(cluster)
pam.res <- pam(d2f, 3)
# Visualización
fviz_cluster(pam.res, geom = "point", ellipse.type = "norm",
             show.clust.cent = TRUE,star.plot = TRUE)+
  labs(title = "Resultados clustering K-means")+ theme_bw()
#Con esta imagen se evidencia que hay cierto grado de conflicto entre 
#los clusters 2 y 3, ya que tienen cierta área solapada entre ambos. 
#Estas representaciones mezclan cluster y PCA, pero no indican el 
#grado de representación de cada variable en cada uno de los componentes.

#Biplot PCA y K-Means para medir representatividad
data(iris)
# PCA
pca <- prcomp(iris[,-5], scale=TRUE)
df.pca <- pca$x
# Cluster over the three first PCA dimensions
kc <- kmeans(df.pca[,1:3], 3)
fviz_pca_biplot(pca, label="var", habillage=as.factor(kc$cluster)) +
  labs(color=NULL) + ggtitle("") +
  theme(text = element_text(size = 15),
        panel.background = element_blank(), 
        panel.grid.major = element_blank(),
        panel.grid.minor = element_blank(),
        axis.line = element_line(colour = "black"),
        legend.key = element_rect(fill = "white"))
#Gracias a esta gráfica ahora se sabe que la longitud de pétalo 
#es la variable más reresentada por el primer componente, al igual 
#que el ancho de pétalo. En el caso del componente dos, la variable 
#ancho de pétalo es la que está más representada. No obstante, hay 
#algunos datos que presentan inconsistencia, especialmente en la 
#zona de conflicto entre los clusters. A continuacion, vamos a probar 
#un método más robusto que no se vea afectado por valores extraños.

#PASO 4: K-Medioides con algoritmo PAM
#Como alternativa de Kmeans se puede aplicar este metodo para
#disminuir ruido
fviz_nbclust(x = d2f[,1:4], FUNcluster = pam, method = "wss", k.max = 15,
             diss = dist(d2, method = "manhattan"))
set.seed(123)
pam_clusters <- pam(x = d2f[,1:4], k = 3, metric = "manhattan")
pam_clusters$medoids
fviz_cluster(object = pam_clusters, data = d2f[,1:4], 
             ellipse.type = "t",repel = TRUE) +
  theme_bw() +   labs(title = "Resultados clustering PAM") +
  theme(legend.position = "none")

medoids <- prcomp(d2f[,1:4])$x
medoids <- medoids[rownames(pam_clusters$medoids), c("PC1", "PC2")]
medoids <- as.data.frame(medoids)
colnames(medoids) <- c("x", "y")

# Creación del gráfico
fviz_cluster(object = pam_clusters, data = d2f[,1:4], ellipse.type = "t",
             repel = TRUE) +  theme_bw() +
  # Se resaltan las observaciones que actúan como medoids
  geom_point(data = medoids, color = "firebrick", size = 2) +
  labs(title = "Resultados clustering PAM") +
  theme(legend.position = "none")
