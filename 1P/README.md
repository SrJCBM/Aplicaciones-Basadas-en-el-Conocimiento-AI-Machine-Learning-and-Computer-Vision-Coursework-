# 1P - Busqueda y razonamiento

Practicas del primer parcial enfocadas en busqueda informada, optimizacion y
representacion logica.

## Archivos

- `busAestrella.py`: implementa busqueda A* sobre una grilla con obstaculos.
- `nodos.py`: resuelve un problema tipo viajante con colonia de hormigas.
- `bill.pl`: base de conocimiento en Prolog sobre comida, preferencias y reglas.

## Requisitos

```bash
pip install numpy matplotlib graphviz
```

Para Prolog se recomienda instalar SWI-Prolog.

## Ejecucion

```bash
python busAestrella.py
python nodos.py
```

En Prolog:

```prolog
consult('bill.pl').
gusta(cacahuates, john).
comida(cacahuates).
```

## Conceptos trabajados

- Heuristica euclidiana.
- Funcion de costo `f = g + h`.
- Reconstruccion de caminos mediante nodos padre.
- Feromonas, evaporacion y exploracion probabilistica.
- Hechos y reglas logicas en Prolog.
