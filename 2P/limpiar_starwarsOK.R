# Limpieza de datos con el dataset starwars de tidyverse.
# Incluye seleccion de columnas, filtros, manejo de NA, duplicados y
# recodificacion de valores.

library(tidyverse) # para gestionar datos
# Paso 0: consulto todos los datsets incluidos en R
data()

# Paso 1: Cargar dataset starwars, incluido
data(starwars)
datos<-starwars
View(datos)

# Paso 2: ver tipos de variables
glimpse(datos) # muestra resumen de todos los atributos y sus tipos
class(datos$gender) # indica el tipo de variable del atributo
unique(datos$gender) # indica los valores de atributo

# Paso 3: transformo, si es el caso atributos a factor
datos$gender<-as.factor(datos$gender)
class(datos$gender) # indica que se transformo a factor. 
levels(datos$gender)# Ahora tenemos los niveles femenine y masculine en ese orden
datos$gender<-factor((datos$gender),levels=c("masculine","femenine")) # si deseo cambio orden
levels(datos$gender)# verifico el cambio de orden

# Paso 4: seleccionar variables a limpiar (puedo usar tuberias %>%)
datos %>%
  select(name,height,ends_with("color")) %>% #ademas, atributos terminadosmen color
  names()

# Paso 5: Filtramos los registros que necesitamos
datos %>%
  select(name,height,ends_with("color")) %>%
  filter(hair_color %in% c("blond","brown") &
           height<180)

# Paso 6: Tratatmiento de Missing data/values (datos faltantes)
mean(datos$height) # indica NA, no puede sacar media por datos faltantes
mean(datos$height,na.rm=TRUE) # saca media omitiendo faltantes
datos %>%
  select(name,gender,hair_color,height) # %>% activar tuberia para enlazar sgte linea
  # na.omit  si activo se eliminaran de dataset los registros con faltantes

# Filtramos para mostrar los registros que tienen faltantes en los atributos indicados
datos %>%
  select(name,gender,hair_color,height) %>%
  filter(!complete.cases(.))

# Filtramos, eliminando registros con faltantes en un atributo
datos %>%
  select(name,gender,hair_color,height) %>%
  filter(!complete.cases(.)) %>%
  drop_na(height)

# Eliminando sin filtrar tendriamos
datos %>%
  select(name,gender,hair_color,height) %>%
  drop_na(height) %>%
  View()

# Si deseamos reemplazar los faltantes por un valor hacemos
datos %>%
  select(name,gender,hair_color,height) %>%
  filter(!complete.cases(.)) %>%
  mutate(hair_color=replace_na(hair_color,"none"))
  #mutate(hair_color2=replace_na(hair_color,"none")) si queremos crear otro atributo

# Paso 7: Tratamiento de duplicados
# No hay en nuetro dataset
# Crear un dataframe para experimentar con duplicados
nombres<-c("Peter","John","Andrew", "Peter")
edad<-c(22,23,44,22)
amigos<-data.frame(nombres,edad)

amigos[duplicated(amigos),] # muestro registros que estan duplicados
amigos[!duplicated(amigos),] # muestro registros sin duplicados

# Puedo tambien mostrar sin duplicados con tidyverse
amigos %>%
  distinct() %>%
  View()

# Paso 8: Recodificacion de valores
# Puedo cambiar los valores de atributos
datos %>%
  select(name,gender) %>%
  mutate(gender=recode(gender,"masculine"=1,"femenine"=2))

