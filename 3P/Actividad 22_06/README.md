# Clasificacion de marcas de carros

Este proyecto entrena y compara tres enfoques para clasificar imagenes de marcas de carros:

- `tensorflow8.py`: CNN normal entrenada desde cero.
- `tensorflow8_mobilenet.py`: MobileNetV2 con transferencia de aprendizaje y fine tuning.
- `tensorflow8_efficientnet.py`: EfficientNetB0 con transferencia de aprendizaje y fine tuning.
- `tensorflow8_efficientnetv2.py`: EfficientNetV2B0 con transferencia de aprendizaje y fine tuning.
- `comparar_modelos.py`: compara las predicciones de los modelos entrenados sobre las mismas imagenes.
- `ensemble_modelos.py`: combina modelos ya entrenados sin volver a entrenar.

El dataset esperado es:

```text
Car Brand Classification Dataset/
  train/
    Acura/
    BMW/
    ...
  val/
    Acura/
    BMW/
    ...
  test/
    Acura/
    BMW/
    ...
```

Cada carpeta interna representa una clase. Por ejemplo, una imagen dentro de `train/Toyota/` tiene etiqueta `Toyota`.

## CNN normal

Archivo:

```bash
python3 tensorflow8.py
```

Este modelo aprende desde cero. No trae conocimiento previo.

Arquitectura principal:

```text
Entrada 128x128 RGB
Data augmentation
Rescaling 1/255
Conv2D 32 + MaxPooling + BatchNorm
Conv2D 64 + MaxPooling + BatchNorm
Conv2D 128 + MaxPooling + BatchNorm
Conv2D 256 + MaxPooling + BatchNorm
GlobalAveragePooling2D
Dense 512
Dropout 0.30
Dense 33 softmax
```

Desglose de la arquitectura:

`Entrada 128x128 RGB`: la CNN recibe imagenes a color con tres canales. Se usa `128x128` como punto medio: conserva mas detalle que `100x100`, pero no vuelve el entrenamiento tan pesado como `224x224`.

`Data augmentation`: aplica pequenas variaciones aleatorias durante el entrenamiento. Ayuda a que el modelo no memorice exactamente las mismas fotos. En este caso se usan cambios suaves porque una rotacion o zoom muy agresivo podria deformar detalles importantes del carro.

`Rescaling 1/255`: normaliza los pixeles de rango `0-255` a `0-1`. Esto facilita el aprendizaje porque la red trabaja con valores mas pequenos y estables.

`Conv2D`: aprende filtros visuales. Las primeras convoluciones suelen aprender bordes y texturas; las siguientes aprenden formas mas complejas como faros, parrillas, ventanas, siluetas o partes del carro.

`MaxPooling2D`: reduce el tamano espacial de la imagen. Esto baja el costo computacional y ayuda a que el modelo se enfoque en patrones importantes, no en cada pixel exacto.

`BatchNormalization`: estabiliza el entrenamiento normalizando activaciones internas. Ayuda a que la red aprenda de manera mas suave y reduce problemas de cambios bruscos entre capas.

`Conv2D 32, 64, 128, 256`: el numero de filtros aumenta progresivamente. Al inicio la red aprende patrones simples; al final necesita mas filtros para representar combinaciones visuales mas especificas.

`GlobalAveragePooling2D`: resume cada mapa de caracteristicas en un valor promedio. Se usa en vez de `Flatten` porque reduce muchisimo la cantidad de parametros y disminuye el riesgo de sobreentrenamiento.

`Dense 512`: combina las caracteristicas extraidas por las convoluciones para decidir la clase.

`Dropout 0.30`: apaga aleatoriamente parte de las neuronas durante el entrenamiento. Esto obliga a la red a no depender demasiado de una sola ruta interna y mejora la generalizacion.

`Dense 33 softmax`: capa final. Tiene una salida por cada marca. `softmax` convierte las salidas en probabilidades.

Detalles importantes:

- `IMG_SIZE = 128`
- `LR = 3e-4`
- `EPOCHS = 50`
- `BATCH_SIZE = 32`
- Usa `EarlyStopping`.
- Usa `ReduceLROnPlateau`, que baja el learning rate si la validacion se estanca.
- Guarda el mejor modelo segun `val_accuracy`.

En teoria, la CNN aprende desde pixeles: primero bordes, luego formas, luego partes del carro y finalmente marcas. La ventaja es que es simple y sirve como base comparativa. La desventaja es que necesita aprender todo desde cero, por eso puede quedarse corta o sobreentrenar.

## MobileNetV2

Archivo:

```bash
python3 tensorflow8_mobilenet.py
```

Este modelo usa transferencia de aprendizaje. MobileNetV2 ya fue entrenado con ImageNet, entonces ya sabe extraer patrones visuales generales: bordes, texturas, ruedas, luces, siluetas, parrillas, etc.

Tiene dos fases:

### Fase 1: base congelada

```text
Imagen 224x224 RGB
Data augmentation
preprocess_input de MobileNetV2
MobileNetV2 congelado
GlobalAveragePooling2D
Dropout 0.35
Dense 33 softmax
```

Solo se entrena el clasificador final.

Desglose de la fase congelada:

`Imagen 224x224 RGB`: MobileNetV2 fue disenada y preentrenada usando imagenes de este tamano. Mantener `224x224` aprovecha mejor los pesos preentrenados.

`Data augmentation`: igual que en la CNN, introduce variaciones suaves. Sirve para que el clasificador final aprenda a reconocer una marca aunque cambie un poco el encuadre, el contraste o la posicion del carro.

`preprocess_input de MobileNetV2`: MobileNetV2 no espera pixeles simplemente en `0-1`. Su funcion de preprocesamiento transforma la imagen al formato usado durante su entrenamiento original con ImageNet. Esto es importante porque los pesos preentrenados fueron ajustados bajo esa escala.

`MobileNetV2 congelado`: sus capas no cambian durante esta fase. Se usa como extractor de caracteristicas. La idea es aprovechar lo que ya sabe sobre imagenes sin destruirlo con un entrenamiento inicial demasiado agresivo.

`GlobalAveragePooling2D`: convierte los mapas de caracteristicas de MobileNetV2 en un vector compacto. Reduce parametros y hace que el clasificador final sea mas simple.

`Dropout 0.35`: ayuda a que la cabeza nueva no memorice demasiado rapido el dataset. Es un poco mayor que en la CNN porque la cabeza final tiene que adaptarse sobre caracteristicas ya muy fuertes.

`Dense 33 softmax`: reemplaza la cabeza original de ImageNet. En vez de clasificar 1000 clases generales, aprende tus 33 marcas de carros.

Esta fase funciona como adaptacion inicial: MobileNetV2 ya extrae informacion visual y el modelo solo aprende a mapear esas caracteristicas a marcas.

### Fase 2: fine tuning

Luego se descongelan suavemente las ultimas capas de MobileNetV2:

```python
FINE_TUNE_LR = 7e-6
FINE_TUNE_LAYERS = 60
FINE_TUNE_EPOCHS = 40
```

Las capas `BatchNormalization` se mantienen congeladas para no dañar el conocimiento preentrenado.

En practica, este enfoque suele generalizar mejor que la CNN normal porque no aprende desde cero. Primero adapta la cabeza final al dataset y luego ajusta ligeramente las ultimas capas del extractor visual.

Desglose del fine tuning:

`Descongelar ultimas capas`: las primeras capas de MobileNetV2 aprenden patrones muy generales como bordes, lineas y texturas. Las ultimas capas aprenden patrones mas especificos. Por eso solo se ajusta una parte final de la red: son las capas mas utiles para adaptar el modelo a marcas de carros sin reentrenar toda la red.

`FINE_TUNE_LR`: se usa un learning rate muy pequeno para no modificar demasiado los pesos preentrenados. Si el learning rate fuera alto, el modelo podria olvidar lo que aprendio en ImageNet.

`FINE_TUNE_EPOCHS = 40`: se aumento la duracion del fine tuning porque la corrida anterior seguia mejorando al final. No significa que siempre deba entrenar las 40 epocas; `EarlyStopping` puede detenerlo si deja de mejorar.

`BatchNormalization congelado`: estas capas guardan estadisticas internas del entrenamiento original. Si se actualizan con un dataset pequeno o diferente, pueden desestabilizar el modelo. Por eso se mantienen congeladas incluso cuando otras capas finales se entrenan.

`Checkpoint por fase`: se guarda el mejor modelo de la fase congelada y el mejor del fine tuning. Luego se copia como `car-brand-mobilenetv2-best.keras` el mejor global segun `val_accuracy`.

`Evaluacion final con el mejor global`: el modelo que se evalua en `test` no es necesariamente el ultimo de la ultima epoca, sino el mejor checkpoint disponible. Esto evita quedarnos con una version peor solo porque fue la ultima.

La logica completa es:

```text
1. Entrenar cabeza final con MobileNetV2 congelado.
2. Cargar el mejor checkpoint de esa fase.
3. Descongelar suavemente las ultimas capas.
4. Entrenar con learning rate muy bajo.
5. Elegir el mejor modelo entre fase congelada y fine tuning.
6. Evaluar en test y guardar resultados.
```

## EfficientNetB0

Archivo:

```bash
python3 tensorflow8_efficientnet.py
```

Este modelo se agrego para buscar un salto de accuracy sin seguir probando muchas combinaciones pequenas en MobileNetV2.

EfficientNetB0 tambien usa transferencia de aprendizaje con ImageNet, pero su extractor visual es mas fuerte que MobileNetV2. La idea es que pueda distinguir mejor marcas parecidas cuando el detalle visual es sutil.

Configuracion inicial preparada:

```text
Imagen 224x224 RGB
Batch size 24
Fase congelada: 45 epocas
Fine tuning: 35 epocas
Capas finales fine tuning: 50
Fine tuning learning rate: 1e-5
Dropout: 0.40
```

Se usa `batch_size = 24` para cuidar la VRAM de la RTX 4050. Si entrena estable y sobra memoria, despues se podria probar `BATCH_SIZE=32`, pero para una primera corrida seria conviene evitar errores por memoria.

Comando recomendado:

```bash
./train_efficientnetb0.sh
```

Archivos generados:

```text
resultados_carros/efficientnetb0/
  runs/
  latest/
  runs_summary.csv
```

El comparador `comparar_modelos.py` tambien queda preparado para incluir EfficientNetB0 cuando exista un modelo entrenado.

## EfficientNetV2B0

Archivo:

```bash
./train_efficientnetv2b0.sh
```

Este modelo es la siguiente apuesta para acercarnos al `70%`. EfficientNetV2B0 es un backbone mas moderno que EfficientNetB0 y MobileNetV2. La idea es que pueda extraer caracteristicas mas fuertes sin subir demasiado el consumo de VRAM.

Configuracion preparada:

```text
Imagen 224x224 RGB
Batch size 16
Fase congelada: 40 epocas maximas
Fine tuning: 35 epocas maximas
Capas finales fine tuning: 60
Fine tuning learning rate: 8e-6
Preprocesamiento incluido dentro de EfficientNetV2B0
```

Por que estos valores:

`Batch size 16`: EfficientNetV2B0 consume mas memoria que MobileNetV2. Se baja el batch para evitar errores de VRAM en la RTX 4050.

`40 + 35 epocas`: mantiene una corrida seria sin hacerla exageradamente larga. EarlyStopping puede detener antes si la validacion deja de mejorar.

`60 capas finales`: se ajusta una parte mas amplia del extractor visual que en EfficientNetB0, pero sin descongelar toda la red.

`8e-6`: learning rate bajo para fine tuning. Es lo bastante pequeno para no destruir los pesos preentrenados, pero permite adaptar las ultimas capas al dataset de marcas.

Comando recomendado:

```bash
cd ~/actividad_carros
./train_efficientnetv2b0.sh
```

Mientras corre:

```bash
tail -f ejecuciones_logs/current_efficientnetv2_training.log
watch -n 1 nvidia-smi
```

Cuando termine, volver a ejecutar:

```bash
MAX_ENSEMBLE_MODELS=4 ENSEMBLE_GRID_STEPS=50 ENSEMBLE_TTA_FLIP=1 python3 ensemble_modelos.py
```

Asi el ensemble podra incluir MobileNetV2, EfficientNetB0 y EfficientNetV2B0.

## Resultados

Cada ejecucion crea una corrida nueva con fecha/hora:

```text
resultados_carros/
  cnn_normal/
    runs/
      20260622_095743/
        datos/
        logs/
        modelos/
        graficas/
        metadata/
    latest/
    runs_summary.csv

  mobilenetv2/
    runs/
      20260622_101530/
        datos/
        logs/
        modelos/
        graficas/
        metadata/
    latest/
    runs_summary.csv

  efficientnetb0/
    runs/
      20260623_000000_efficientnetb0/
        datos/
        logs/
        modelos/
        graficas/
        metadata/
    latest/
    runs_summary.csv

  comparacion_modelos/
    datos/
    graficas/
```

`runs/` conserva todas las corridas.

`latest/` contiene una copia de la ultima corrida de ese modelo.

`runs_summary.csv` acumula el resumen de cada corrida:

- epocas completadas
- mejor `val_accuracy`
- mejor `val_loss`
- accuracy final
- test accuracy
- ruta de la corrida

## Archivos generados

Dentro de cada corrida:

```text
datos/
  dataset_info.txt

logs/
  *.csv

modelos/
  *-best.keras
  *.keras

graficas/
  *_training_history.png
  *_predictions.png

metadata/
  car_brand_classes.txt
```

En MobileNetV2 se guardan modelos por fase:

```text
car-brand-mobilenetv2-head-best.keras
car-brand-mobilenetv2-fine-best.keras
car-brand-mobilenetv2-best.keras
car-brand-mobilenetv2.keras
```

El archivo `car-brand-mobilenetv2-best.keras` es el mejor global entre fase congelada y fine tuning.

## Comparacion de modelos

Despues de entrenar ambos modelos:

```bash
python3 comparar_modelos.py
```

Esto carga los modelos desde `latest/` y compara sobre las mismas imagenes.

Genera:

```text
resultados_carros/comparacion_modelos/datos/comparison_info.txt
resultados_carros/comparacion_modelos/datos/comparison_predictions.csv
resultados_carros/comparacion_modelos/graficas/comparacion_predicciones.png
```

El CSV guarda por imagen:

```text
image_path
real_label
model
predicted_label
confidence
is_correct
```

## Ensemble de modelos

Para buscar una mejora rapida sin volver a entrenar se agrego:

```bash
python3 ensemble_modelos.py
```

El ensemble carga los mejores checkpoints ya entrenados, predice sobre validacion y test, y busca pesos usando validacion. Despues evalua una sola vez en test.

La idea practica es simple:

```text
Un modelo puede equivocarse en ciertas clases.
Otro modelo puede acertar esas mismas imagenes.
El ensemble promedia las probabilidades y reduce errores individuales.
```

Tambien se puede activar TTA horizontal:

```bash
MAX_ENSEMBLE_MODELS=3 ENSEMBLE_GRID_STEPS=50 ENSEMBLE_TTA_FLIP=1 python3 ensemble_modelos.py
```

`TTA` significa `Test-Time Augmentation`. En este caso el modelo predice dos veces:

```text
1. Imagen original.
2. Imagen espejada horizontalmente.
```

Luego promedia ambas predicciones. No entrena nada nuevo; solo hace una evaluacion mas robusta. En carros suele tener sentido porque un auto visto hacia la izquierda o hacia la derecha sigue siendo la misma marca.

Ultimo resultado del ensemble con TTA:

```text
Modelos usados:
- mobilenetv2:20260622_122719
- mobilenetv2:20260622_233507_ft50_lr1e5
- efficientnetb0:20260623_193955

Pesos elegidos por validacion:
- mobilenetv2:20260622_122719:          0.18
- mobilenetv2:20260622_233507_ft50_lr1e5: 0.28
- efficientnetb0:20260623_193955:       0.54

Validacion accuracy: 64.08%
Validacion top_3:   76.36%
Test accuracy:      62.59%
Test top_3:         76.93%
```

Este es el mejor resultado global hasta ahora. No llega todavia a `70%`, pero mejora al mejor modelo individual:

```text
Mejor modelo individual: 58.99%
Mejor ensemble:          62.59%
Mejora:                  +3.60 puntos
```

## Ejecucion recomendada en WSL

Entrar al proyecto:

```bash
cd ~/actividad_carros
source .venv/bin/activate
```

Entrenar CNN normal:

```bash
python3 tensorflow8.py
```

Entrenar MobileNetV2:

```bash
python3 tensorflow8_mobilenet.py
```

Entrenar EfficientNetB0:

```bash
./train_efficientnetb0.sh
```

Entrenar EfficientNetV2B0:

```bash
./train_efficientnetv2b0.sh
```

Comparar modelos:

```bash
python3 comparar_modelos.py
```

Ver uso de GPU:

```bash
watch -n 1 nvidia-smi
```

## Variables utiles

Cambiar epocas:

```bash
EPOCHS=80 python3 tensorflow8.py
```

Cambiar batch size:

```bash
BATCH_SIZE=64 python3 tensorflow8.py
```

Desactivar fine tuning en MobileNetV2:

```bash
USE_FINE_TUNING=0 python3 tensorflow8_mobilenet.py
```

Ajustar fine tuning sin editar el archivo:

```bash
FINE_TUNE_LAYERS=60 FINE_TUNE_EPOCHS=40 FINE_TUNE_LR=7e-6 python3 tensorflow8_mobilenet.py
```

No sincronizar automaticamente a Windows:

```bash
AUTO_SYNC_WINDOWS=0 python3 tensorflow8.py
```

Mostrar ventanas de Matplotlib:

```bash
SHOW_PLOTS=1 python3 tensorflow8.py
```

## Como interpretar las metricas

`accuracy`: rendimiento sobre entrenamiento.

`top_3_accuracy`: porcentaje de casos donde la marca correcta esta entre las 3 predicciones mas probables.

`val_accuracy`: rendimiento sobre validacion. Es la metrica mas importante durante el entrenamiento.

`loss`: error en entrenamiento.

`val_loss`: error en validacion.

Buenas senales:

```text
accuracy sube
val_accuracy sube
loss baja
val_loss baja o se mantiene estable
```

Sobreentrenamiento:

```text
accuracy sube mucho
val_accuracy se estanca o baja
loss baja
val_loss sube
```

Underfitting:

```text
accuracy baja
val_accuracy baja
loss alta
val_loss alta
```

Para comparar modelos, usa principalmente:

- mejor `val_accuracy`
- mejor `val_top_3_accuracy`
- `test_accuracy`
- `test_top_3_accuracy`
- matriz visual de predicciones
- matriz de confusion
- confianza de prediccion

## Top-3 accuracy y matriz de confusion

Ambos entrenamientos guardan ahora la metrica `top_3_accuracy`.

La diferencia es:

```text
accuracy: acierta si la primera prediccion es la marca correcta.
top_3_accuracy: acierta si la marca correcta esta entre las 3 mejores predicciones.
```

Esto es util en marcas de carros porque algunas marcas son visualmente parecidas. Si el modelo falla el top-1 pero acierta el top-3, significa que esta aprendiendo rasgos utiles aunque todavia tenga dudas.

Tambien se guarda una matriz de confusion por corrida:

```text
cnn_normal/.../datos/cnn_confusion_matrix.csv
cnn_normal/.../graficas/cnn_confusion_matrix.png

mobilenetv2/.../datos/mobilenet_confusion_matrix.csv
mobilenetv2/.../graficas/mobilenet_confusion_matrix.png
```

La matriz de confusion muestra:

```text
filas: marca real
columnas: marca predicha
```

Sirve para ver errores especificos, por ejemplo si el modelo confunde mucho `Chevrolet` con `GMC`, `Dodge` con `Ram` o `Toyota` con `Lexus`.

## Diferencia teorica principal

La CNN normal aprende todo desde cero:

```text
pixeles -> bordes -> formas -> partes -> marca
```

MobileNetV2 ya sabe extraer patrones visuales:

```text
imagen -> extractor preentrenado -> caracteristicas -> marca
```

Por eso MobileNetV2 normalmente necesita menos datos y generaliza mejor.

## Resultados actuales

Ultimas corridas revisadas:

```text
CNN normal
run: 20260622_095743
epocas: 50
best val_accuracy: 32.69%
test_accuracy:     32.48%
```

```text
MobileNetV2 con fine tuning
run: 20260622_122719
epocas totales: 90
fase congelada: 50 epocas
fine tuning: 40 epocas
capas fine tuning: 50
best val_accuracy: 58.91%
test_accuracy:     57.94%
test_top_3:        73.45%
```

Comparacion:

```text
MobileNetV2 supera a la CNN normal por +25.46 puntos en test_accuracy.
```

La configuracion anterior de MobileNetV2 usaba:

```text
FINE_TUNE_LAYERS = 30
FINE_TUNE_EPOCHS = 20
test_accuracy = 46.18%
```

La configuracion nueva usa:

```text
FINE_TUNE_LAYERS = 50
FINE_TUNE_EPOCHS = 40
test_accuracy = 57.94%
```

Mejora obtenida:

```text
+11.76 puntos en test_accuracy
+10.38 puntos en val_accuracy
```

En la comparacion visual de 16 imagenes:

```text
CNN best:       2/16 = 12.50%
CNN final:      2/16 = 12.50%
MobileNet best: 8/16 = 50.00%
MobileNet final:8/16 = 50.00%
```

Clases donde MobileNetV2 obtuvo mejor desempeno:

```text
Ram:          90.7%
FIAT:         89.3%
MINI:         86.7%
Aston Martin:84.0%
Chrysler:     78.7%
Mitsubishi:   76.0%
GMC:          76.0%
Land Rover:   74.7%
```

Clases mas dificiles:

```text
Ford:      17.3%
Hyundai:   25.3%
Toyota:    30.7%
Nissan:    33.3%
Kia:       37.3%
Jaguar:    38.7%
Mazda:     38.7%
Chevrolet: 42.7%
```

Confusiones frecuentes:

```text
Toyota -> GMC
Chevrolet -> GMC
Hyundai -> Kia
Mercedes-Benz -> Jaguar
Jaguar -> Mercedes-Benz
INFINITI -> Lexus
Ford -> GMC
Ford -> Chevrolet
```

Experimentos adicionales probados:

```text
MobileNetV2
run: 20260622_144824
epocas totales: 90
fase congelada: 50 epocas
fine tuning: 40 epocas
capas fine tuning: 70
fine_tune_lr: 5e-6
best val_accuracy: 52.28%
test_accuracy:     50.71%
test_top_3:        69.13%
```

```text
MobileNetV2
run: 20260622_213815
epocas totales: 90
fase congelada: 50 epocas
fine tuning: 40 epocas
capas fine tuning: 60
fine_tune_lr: 7e-6
best val_accuracy: 55.35%
best val_top_3:    72.08%
test_accuracy:     53.94%
test_top_3:        71.43%
```

```text
MobileNetV2
run: 20260622_224007_ft50_lr8e6
epocas totales: 90
fase congelada: 50 epocas
fine tuning: 40 epocas
capas fine tuning: 50
fine_tune_lr: 8e-6
best val_accuracy: 56.24%
best val_top_3:    72.53%
test_accuracy:     56.36%
test_top_3:        72.44%
```

El experimento de `70` capas y `5e-6` no supero al de `50` capas y `1e-5`. La conclusion es que descongelar mas capas no garantiza mejorar. En esa prueba el modelo aprendio menos y quedo por debajo del mejor resultado anterior.

El experimento de `60` capas y `7e-6` recupero parte del rendimiento perdido frente al de `70` capas, pero tampoco alcanzo al mejor modelo de `50` capas. Es decir, el punto medio fue mas estable que `70/5e-6`, pero no mejor que `50/1e-5`.

El experimento de `50` capas y `8e-6` fue el segundo mejor resultado hasta ahora. Mejoro frente a `60/7e-6` y `70/5e-6`, pero todavia quedo por debajo del mejor historico `50/1e-5`.

Comparacion entre configuraciones de MobileNetV2:

```text
50 capas, lr 1e-5:
best val_accuracy: 58.91%
test_accuracy:     57.94%
test_top_3:        73.45%

50 capas, lr 8e-6:
best val_accuracy: 56.24%
test_accuracy:     56.36%
test_top_3:        72.44%

60 capas, lr 7e-6:
best val_accuracy: 55.35%
test_accuracy:     53.94%
test_top_3:        71.43%

70 capas, lr 5e-6:
best val_accuracy: 52.28%
test_accuracy:     50.71%
test_top_3:        69.13%
```

En la corrida de `50` capas y `8e-6`, las clases mas fuertes fueron:

```text
Ram:        90.7%
MINI:       88.0%
FIAT:       88.0%
Chrysler:   80.0%
Mitsubishi: 78.7%
Land Rover: 77.3%
Bentley:    74.7%
Aston Martin: 73.3%
```

Las clases mas dificiles fueron:

```text
Ford:          18.7%
Toyota:        25.3%
Hyundai:       26.7%
Kia:           30.7%
Nissan:        34.7%
Honda:         34.7%
Jaguar:        36.0%
Mercedes-Benz: 40.0%
```

Confusiones frecuentes en la corrida de `50` capas y `8e-6`:

```text
Honda -> Acura
Toyota -> Mitsubishi
Mazda -> INFINITI
Hyundai -> Kia
Hyundai -> INFINITI
Kia -> Buick
Jaguar -> Mercedes-Benz
Nissan -> Toyota
Toyota -> GMC
Ford -> Ram
Mercedes-Benz -> Audi
```

Nota sobre la comparacion visual:

```text
El archivo comparacion_modelos fue generado antes de las ultimas corridas.
Por eso, para estas conclusiones se usan runs_summary.csv, logs y matriz de confusion.
```

Lectura del ultimo experimento:

```text
La fase congelada llego aproximadamente a 32.00% de val_accuracy.
El fine tuning subio hasta 56.24% de val_accuracy.
La mejor validacion aparecio al final del fine tuning, en la epoca 40 de 40.
```

Esto indica que el fine tuning si aporta bastante. La configuracion `50/8e-6` se acerco al mejor resultado, pero el modelo de `50/1e-5` sigue siendo el mejor actual.

Ultimo experimento cerrado:

```text
run: 20260622_224007_ft50_lr8e6
FINE_TUNE_LAYERS = 50
FINE_TUNE_EPOCHS = 40
FINE_TUNE_LR = 8e-6
test_accuracy = 56.36%
test_top_3 = 72.44%
```

Resultado: fue una buena configuracion, pero no supero a `50/1e-5`.

## Camino hacia 70%

El objetivo de llegar a `70%` de `test_accuracy` es posible, pero probablemente no se logre solo cambiando `FINE_TUNE_LAYERS` y `FINE_TUNE_LR`. Los ultimos experimentos muestran que el modelo esta cerca de su techo actual con MobileNetV2 y este flujo de entrenamiento.

Situacion actual:

```text
Mejor test_accuracy individual: 58.99%
Mejor test_accuracy global:     62.59%
Objetivo deseado:          70.00%
Diferencia:                +7.41 puntos
```

Prioridad 1: confirmar la zona ganadora.

```text
Repetir 50 capas / 1e-5 para verificar si el 57.94% se mantiene.
Probar 50 capas / 9e-6 como punto intermedio entre 8e-6 y 1e-5.
Probar 45 capas / 1e-5 para ver si ajustar menos capas mejora generalizacion.
```

Opciones razonables:

```bash
FINE_TUNE_LAYERS=50 FINE_TUNE_EPOCHS=40 FINE_TUNE_LR=1e-5 python3 tensorflow8_mobilenet.py
FINE_TUNE_LAYERS=50 FINE_TUNE_EPOCHS=40 FINE_TUNE_LR=9e-6 python3 tensorflow8_mobilenet.py
FINE_TUNE_LAYERS=45 FINE_TUNE_EPOCHS=40 FINE_TUNE_LR=1e-5 python3 tensorflow8_mobilenet.py
```

Prioridad 2: mejorar datos y evaluacion.

```text
Revisar imagenes mal clasificadas de Ford, Toyota, Hyundai, Kia, Nissan y Honda.
Ver si hay imagenes donde el carro aparece muy pequeno, cortado, con interiores, logos aislados o fondos dominantes.
Separar casos ruidosos o crear una carpeta de revision para las clases mas confundidas.
```

Prioridad 3: probar un backbone mas fuerte.

```text
MobileNetV2 es rapido y liviano, pero puede quedarse corto para 33 marcas visualmente parecidas.
Para buscar 70%, convendria probar EfficientNetB0/B1, MobileNetV3Large o EfficientNetV2B0.
Estos modelos suelen extraer caracteristicas mas fuertes, aunque entrenan mas lento y consumen mas VRAM.
```

Accion tomada:

```text
Se agrego tensorflow8_efficientnet.py con EfficientNetB0.
La primera corrida recomendada es una sola prueba seria, no una busqueda larga de combinaciones.
```

Comando:

```bash
cd ~/actividad_carros
./train_efficientnetb0.sh
```

Prioridad 4: mejorar la estrategia de entrenamiento.

```text
Usar learning rate por fases: primero 1e-5, luego bajar a 5e-6.
Agregar ReduceLROnPlateau tambien durante fine tuning.
Probar imagenes de 256x256 si la VRAM lo permite.
Comparar top-1 y top-3 para detectar si el modelo ya tiene la marca correcta entre sus candidatas.
```

Conclusion:

```text
La CNN normal funciona como linea base.
MobileNetV2 con transferencia de aprendizaje y fine tuning es el mejor modelo actual.
El mejor resultado actual sigue siendo MobileNetV2 con 50 capas descongeladas y lr 1e-5.
El experimento de 50 capas y lr 8e-6 fue el segundo mejor, pero no supero al de 1e-5.
Para llegar a 70%, la siguiente mejora fuerte probablemente debe venir de datos mas limpios o un modelo base mas potente, no solo de mover capas.
```

## Reproducibilidad y SEED

En los scripts aparece:

```python
SEED = 123
```

El `SEED` sirve para que ciertos procesos aleatorios sean reproducibles.

Por ejemplo:

```text
shuffle del dataset
muestra de imagenes para predicciones
algunas operaciones aleatorias de data augmentation
```

No significa que el programa guarde o congele copias de las imagenes. Las imagenes siguen siendo las mismas carpetas del dataset.

Lo que hace el seed es intentar que, si corres el mismo experimento con la misma configuracion, el orden aleatorio sea parecido o igual. Esto ayuda a comparar resultados de forma mas justa.

Aun con seed, en GPU puede haber pequenas diferencias por operaciones internas no completamente deterministas. Por eso no esperes resultados identicos al 100%, pero si mas estables que sin seed.
