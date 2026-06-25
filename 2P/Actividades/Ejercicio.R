# Practica de analisis exploratorio y preparacion de datos en R.
# Entrada: un CSV elegido manualmente con file.choose().
# Salida: vistas, resumenes y transformaciones para revisar calidad de datos.

library(tidyverse) # para gestionar datos

# Paso 1: Cargar el CSV generado con Python
datos <- read.csv(file.choose(), na.strings = c("", "NA"))
View(datos)

# Paso 2: ver tipos de variables
glimpse(datos)

class(datos$Nombre)
class(datos$Id)
class(datos$Edad)
class(datos$Carrera)
class(datos$Creditos_aprobados)
class(datos$Promedio_hasta_el_momento)

unique(datos$Carrera)

# Paso 3: transformar atributos a factor
datos$Carrera <- as.factor(datos$Carrera)

class(datos$Carrera)
levels(datos$Carrera)

# Paso 4: seleccionar variables a limpiar
datos %>%
  select(Nombre, Id, Edad, Carrera, Creditos_aprobados, Promedio_hasta_el_momento) %>%
  names()

# Paso 5: filtrar registros que necesitamos
datos %>%
  select(Nombre, Id, Edad, Carrera, Creditos_aprobados, Promedio_hasta_el_momento) %>%
  filter(Creditos_aprobados >= 80 &
           Promedio_hasta_el_momento >= 8)

# Paso 6: Tratamiento de datos faltantes

mean(datos$Edad)
mean(datos$Edad, na.rm = TRUE)

mean(datos$Creditos_aprobados)
mean(datos$Creditos_aprobados, na.rm = TRUE)

mean(datos$Promedio_hasta_el_momento)
mean(datos$Promedio_hasta_el_momento, na.rm = TRUE)

# Mostrar registros con datos faltantes
datos %>%
  select(Nombre, Id, Edad, Carrera, Creditos_aprobados, Promedio_hasta_el_momento) %>%
  filter(!complete.cases(.))

# Eliminar registros con faltantes en Edad, solo para mostrar ejemplo
datos %>%
  select(Nombre, Id, Edad, Carrera, Creditos_aprobados, Promedio_hasta_el_momento) %>%
  filter(!complete.cases(.)) %>%
  drop_na(Edad)

# Eliminar faltantes en Edad sin filtrar antes, solo para mostrar ejemplo
datos %>%
  select(Nombre, Id, Edad, Carrera, Creditos_aprobados, Promedio_hasta_el_momento) %>%
  drop_na(Edad) %>%
  View()

# Reemplazar valores faltantes
# Como Carrera es factor, primero la convertimos a character
datos_reemplazados <- datos %>%
  select(Nombre, Id, Edad, Carrera, Creditos_aprobados, Promedio_hasta_el_momento) %>%
  mutate(Carrera = as.character(Carrera)) %>%
  mutate(Nombre = replace_na(Nombre, "Sin nombre"),
         Id = replace_na(Id, "Sin ID"),
         Carrera = replace_na(Carrera, "Sin carrera"),
         Edad = replace_na(Edad, 0),
         Creditos_aprobados = replace_na(Creditos_aprobados, 0),
         Promedio_hasta_el_momento = replace_na(Promedio_hasta_el_momento, 0))

View(datos_reemplazados)

# Paso 7: Tratamiento de duplicados

# Mostrar registros duplicados completos
datos_reemplazados[duplicated(datos_reemplazados), ]

# Mostrar registros sin duplicados completos, solo para ejemplo
datos_reemplazados[!duplicated(datos_reemplazados), ]

# Mostrar nombres duplicados
datos_reemplazados[duplicated(datos_reemplazados$Nombre), ]

# Importante:
# No eliminamos nombres duplicados porque el ejercicio pide poner duplicados en el nombre

# Paso 8: Recodificación de valores

datos_recodificados <- datos_reemplazados %>%
  mutate(Carrera = recode(Carrera,
                          "Ingenieria en Software" = "Software",
                          "Medicina" = "Salud",
                          "Derecho" = "Leyes",
                          "Arquitectura" = "Diseño",
                          "Psicologia" = "Salud mental",
                          "Contabilidad" = "Finanzas",
                          "Administracion" = "Negocios",
                          "Sin carrera" = "Sin carrera"))

View(datos_recodificados)

# Resultado final: datos limpios
# Se corrigieron los NA, pero NO se eliminaron los nombres duplicados
datos_limpios <- datos_recodificados

View(datos_limpios)
glimpse(datos_limpios)

# Guardar resultado final como CSV
write.csv(datos_limpios, "estudiantes_limpios.csv", row.names = FALSE)
