# Deber 22_06 - Filtros de imagen

Practica de procesamiento digital de imagenes. El flujo principal esta en la
carpeta `V3/`.

## Estructura

```text
Deber 22_06/
├── imagenes/       # Imagenes de entrada
└── V3/             # Scripts, requirements y README detallado
```

## Flujo recomendado

1. Convertir una imagen a escala de grises y agregar ruido.
2. Filtrar el ruido con mediana.
3. Aplicar realce de bordes con operador de Laplace.
4. Guardar comparaciones en `V3/salidas/`.

## Ejecucion

```bash
cd "3P/Deber 22_06"
py -3.12 -m pip install -r V3/requirements.txt
py -3.12 V3/01_bn_y_ruido.py imagenes/anakin.jpg
py -3.12 V3/02_sin_ruido_y_laplace.py V3/salidas/anakin_bnr.png --no-show
```

Revisa `V3/README.md` para la explicacion teorica completa.
