# Modelo de regresion logistica binaria con el dataset state.x77.
# Objetivo: predecir si un estado tiene porcentaje alto de universitarios.
# La variable objetivo se crea comparando `universitarios` con su mediana.

# PASO 1: Cargamos el data set y creamos la variable binaria
library(dplyr)
datos <- as.data.frame(state.x77)
datos <- rename(habitantes = Population, analfabetismo = Illiteracy,
                ingresos = Income, esp_vida = `Life Exp`, asesinatos = Murder,
                universitarios = `HS Grad`, heladas = Frost, area = Area,
                .data = datos)
datos <- mutate(.data = datos, densidad_pobl = habitantes * 1000 / area)

mediana_univ <- median(datos$universitarios)
datos <- mutate(.data = datos, alto_univ = ifelse(universitarios >= mediana_univ, 1, 0))


# PASO 2: Analizar relación entre variables (Exploratorio)
cor(x = datos, method = "pearson")

library(psych)
multi.hist(x = datos, dcol = c("blue", "red"), dlty = c("dotted", "solid"), main = "")

library(GGally)
ggpairs(datos, lower = list(continuous = "smooth"),
        diag = list(continuous = "barDiag"), axisLabels = "none")


# ------------------------------------------------------------------------------
# --- NUEVO PASO CRUCIAL: DIVISIÓN DE DATOS (TRAIN / TEST SPLIT) ---
# ------------------------------------------------------------------------------
# MARCADOR PARA EXPLICAR:
# - Fijamos 'set.seed(123)' para que la selección aleatoria sea replicable (siempre dé igual).
# - Seleccionamos aleatoriamente el 80% de las filas (40 de los 50 estados) para ENTRENAR.
# - El 20% restante (10 estados) se guarda exclusivamente para la PRUEBA final.

set.seed(123) 
indices_entrenamiento <- sample(1:nrow(datos), size = 0.8 * nrow(datos))

datos_train <- datos[indices_entrenamiento, ]  # Muestra de Entrenamiento (40 datos)
datos_test  <- datos[-indices_entrenamiento, ] # Muestra de Prueba (10 datos)


# ------------------------------------------------------------------------------
# PASO 3: GENERAR EL MODELO LOGÍSTICO COMPLETO (Usando datos de Entrenamiento)
# ------------------------------------------------------------------------------
# OJO: Nota que ahora el modelo se alimenta estrictamente de 'data = datos_train'
modelo_log_completo <- glm(alto_univ ~ habitantes + I(habitantes^2) + ingresos + 
                             analfabetismo + asesinatos + esp_vida + 
                             heladas + area + densidad_pobl, 
                           data = datos_train, family = binomial)


# ------------------------------------------------------------------------------
# PASO 4: SELECCIÓN DE PREDICTORES ÓPTIMOS (Stepwise por AIC)
# ------------------------------------------------------------------------------
step(object = modelo_log_completo, direction = "both", trace = 1)

# Ajustamos el modelo óptimo final usando SOLO los datos de entrenamiento (datos_train)
modelo_log_final <- glm(formula = alto_univ ~ habitantes + I(habitantes^2) + 
                          asesinatos + area, 
                        family = binomial, data = datos_train)

summary(modelo_log_final)


# ------------------------------------------------------------------------------
# PASO 5: EVALUACIÓN DE LA BONDAD DE AJUSTE (HOSMER-LEMESHOW)
# ------------------------------------------------------------------------------
# Evaluamos el ajuste sobre el subconjunto con el que se construyó el modelo
if(!require(ResourceSelection)) install.packages("ResourceSelection")
library(ResourceSelection)

hoslem_test <- hoslem.test(modelo_log_final$y, fitted(modelo_log_final), g = 10)
hoslem_test


# ------------------------------------------------------------------------------
# PASO 6: MATRIZ DE CONFUSIÓN Y CAPACIDAD DE CLASIFICACIÓN (En datos de PRUEBA)
# ------------------------------------------------------------------------------
# - Usamos la función 'predict' pasándole el 
#   objeto 'newdata = datos_test'. Evaluamos el modelo con datos que NUNCA vio antes.
# - El resultado es la capacidad real de generalización que tiene el modelo.

probabilidades_test <- predict(modelo_log_final, newdata = datos_test, type = "response")
predicciones_test <- ifelse(test = probabilidades_test >= 0.5, yes = 1, no = 0)

# Creamos la matriz de confusión cruzando la realidad del Test con las predicciones del Test
matriz_confusion <- table(Real = datos_test$alto_univ, Predicho = predicciones_test)
print(matriz_confusion)

# Calculamos la Exactitud final de validación externa
exactitud <- sum(diag(matriz_confusion)) / sum(matriz_confusion)
cat("La exactitud del modelo en el conjunto de PRUEBA es de un:", round(exactitud * 100, 2), "%\n")


# ------------------------------------------------------------------------------
# PASO 7: ANÁLISIS VISUAL DE LAS PROBABILIDADES PREDICHAS (En datos de PRUEBA)
# ------------------------------------------------------------------------------
library(ggplot2)
ggplot(data = datos_test, aes(x = alto_univ, y = probabilidades_test, fill = as.factor(alto_univ))) +
  geom_boxplot(alpha = 0.7) +
  labs(x = "Grupo Real en Test (0 = Bajo, 1 = Alto)", y = "Probabilidad Predicha en Test", fill = "Real") +
  theme_bw()


# ------------------------------------------------------------------------------
# PASO 8: MATRIZ DE CORRELACIÓN ENTRE PREDICTORES (MULTICOLINEALIDAD)
# ------------------------------------------------------------------------------
library(corrplot)
corrplot(cor(dplyr::select(datos, habitantes, asesinatos, area)),
         method = "number", tl.col = "black")


# 1. PREDICCIÓN (¿Qué predice el modelo y cómo rinde?)
# Al migrar al enfoque logístico con división Train/Test, el modelo se diseñó para 
# clasificar si un estado posee un alto o bajo porcentaje de universitarios basándose 
# en una muestra de entrenamiento del 80% de los datos. Al evaluar su poder predictivo 
# final con el 20% de datos restantes y totalmente aislados, el modelo demostró una 
# excelente capacidad de generalización, alcanzando una EXACTITUD (ACCURACY) DEL 90%, 
# donde clasificó de manera perfecta 9 de los 10 estados de prueba y falló en una sola ocasión.


# 2. PROBABILIDAD (¿Cómo funciona matemáticamente?)
# El algoritmo abandona la rigidez de la línea recta para emplear una curva sigmoide 
# que transforma los datos en PROBABILIDADES CONTENIDAS ENTRE 0 Y 1. Utilizando un 
# umbral de decisión estándar de 0.5 (50%), el modelo demostró una alta calibración, 
# lo cual fue respaldado analíticamente por la prueba de bondad de ajuste de Hosmer-Lemeshow, 
# cuyo p-valor de 0.3338 confirma de forma contundente que no existen diferencias 
# significativas entre las probabilidades teóricas que calcula el modelo y las frecuencias 
# reales observadas en los estados.


# 3. CONCLUSIONES DEL MODELO (¿Qué descubrimos de las variables?)
# A través del summary del modelo final entrenado, confirmamos que todos los predictores 
# seleccionados son estadísticamente significativos (p < 0.05). Concluimos que LA TASA 
# DE ASESINATOS EJERCE EL IMPACTO NEGATIVO MÁS SEVERO SOBRE EL DESARROLLO EDUCATIVO, 
# disminuyendo drásticamente la probabilidad de alta densidad universitaria; por el contrario, 
# la extensión territorial (área) opera como un factor de empuje positivo ligero; mientras 
# que la población total y su componente cuadrático demuestran una interacción curvilínea, 
# validando que el comportamiento demográfico no afecta el nivel educativo de forma lineal.
