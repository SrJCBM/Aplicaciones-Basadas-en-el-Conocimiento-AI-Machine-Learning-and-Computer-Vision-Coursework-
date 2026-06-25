"""Convierte una imagen a escala de grises y agrega ruido controlado.

El script permite elegir ruido sal-pimienta o gaussiano, guarda imagenes
intermedias y genera una comparacion visual. Las dependencias se cargan de
forma diferida para mostrar mensajes claros si falta algun paquete.
"""

import argparse
import sys
from pathlib import Path


DEFAULT_OUTPUT_DIR = Path("V3") / "salidas"
cv2 = None
np = None
plt = None


def cargar_dependencias():
    global cv2, np, plt
    try:
        import cv2 as cv2_module
        import numpy as np_module
        import matplotlib.pyplot as plt_module
    except ModuleNotFoundError as exc:
        print(f"Falta instalar la dependencia: {exc.name}")
        print(f"Python en uso: {sys.executable}")
        print("Ejecuta: python -m pip install -r V3/requirements.txt")
        print("Si tus paquetes estan en Python 3.12, usa: py -3.12 V3/01_bn_y_ruido.py <imagen>")
        sys.exit(1)

    cv2 = cv2_module
    np = np_module
    plt = plt_module


def leer_imagen(ruta):
    imagen = cv2.imread(str(ruta))
    if imagen is None:
        raise ValueError(f"No se pudo leer la imagen: {ruta}")
    return imagen


def convertir_a_gris(imagen):
    if len(imagen.shape) == 2:
        return imagen
    return cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)


def agregar_ruido_sal_pimienta(imagen, cantidad):
    if not 0 <= cantidad <= 1:
        raise ValueError("La cantidad de ruido debe estar entre 0 y 1.")

    salida = imagen.copy()
    total_pixeles = imagen.size
    cantidad_sal = int(total_pixeles * cantidad * 0.5)
    cantidad_pimienta = int(total_pixeles * cantidad * 0.5)

    filas, columnas = imagen.shape

    coords_sal = (
        np.random.randint(0, filas, cantidad_sal),
        np.random.randint(0, columnas, cantidad_sal),
    )
    coords_pimienta = (
        np.random.randint(0, filas, cantidad_pimienta),
        np.random.randint(0, columnas, cantidad_pimienta),
    )

    salida[coords_sal] = 255
    salida[coords_pimienta] = 0
    return salida


def agregar_ruido_gaussiano(imagen, media, sigma):
    ruido = np.random.normal(media, sigma, imagen.shape)
    imagen_con_ruido = imagen.astype(np.float32) + ruido
    return np.clip(imagen_con_ruido, 0, 255).astype(np.uint8)


def guardar_imagen(ruta, imagen):
    ruta.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(ruta), imagen):
        raise ValueError(f"No se pudo guardar la imagen en: {ruta}")


def construir_rutas_salida(ruta_entrada, ruta_ruido=None):
    carpeta_salida = DEFAULT_OUTPUT_DIR
    nombre_base = ruta_entrada.stem
    ruta_bn = carpeta_salida / f"{nombre_base}_bn.png"
    ruta_comparacion = carpeta_salida / f"{nombre_base}_comparacion_ruido.png"

    if ruta_ruido is None:
        ruta_bnr = carpeta_salida / f"{nombre_base}_bnr.png"
    else:
        ruta_bnr = Path(ruta_ruido)

    return ruta_bn, ruta_bnr, ruta_comparacion


def crear_comparacion(imagen_original, imagen_gris, imagen_con_ruido, ruta_salida, mostrar):
    imagen_original_rgb = cv2.cvtColor(imagen_original, cv2.COLOR_BGR2RGB)
    imagenes = [imagen_original_rgb, imagen_gris, imagen_con_ruido]
    titulos = ["Entrada a color", "Escala de grises", "Grises con ruido"]

    figura, ejes = plt.subplots(1, 3, figsize=(14, 5))
    for indice, (eje, imagen, titulo) in enumerate(zip(ejes, imagenes, titulos)):
        if indice == 0:
            eje.imshow(imagen)
        else:
            eje.imshow(imagen, cmap="gray", vmin=0, vmax=255)
        eje.set_title(titulo)
        eje.axis("off")

    figura.tight_layout()
    ruta_salida.parent.mkdir(parents=True, exist_ok=True)
    figura.savefig(str(ruta_salida), dpi=150, bbox_inches="tight")

    if mostrar:
        plt.show()
    else:
        plt.close(figura)


def pedir_tipo_ruido():
    opciones = {
        "1": "salt-pepper",
        "2": "gaussian",
        "sal": "salt-pepper",
        "salt-pepper": "salt-pepper",
        "gauss": "gaussian",
        "gaussian": "gaussian",
    }

    while True:
        print("Selecciona el tipo de ruido:")
        print("  1. Sal y pimienta")
        print("  2. Gaussiano")
        respuesta = input("Opcion [1/2]: ").strip().lower()

        if respuesta in opciones:
            return opciones[respuesta]

        print("Opcion no valida. Escribe 1 para sal y pimienta o 2 para gaussiano.")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Convierte una imagen a escala de grises y le aplica ruido."
    )
    parser.add_argument("imagen", help="Ruta de la imagen original.")
    parser.add_argument(
        "--noise",
        choices=("salt-pepper", "gaussian"),
        default=None,
        help="Tipo de ruido a aplicar. Si se omite, el script lo pregunta por consola.",
    )
    parser.add_argument(
        "--amount",
        type=float,
        default=0.05,
        help="Cantidad de ruido sal y pimienta entre 0 y 1. Por defecto: 0.05.",
    )
    parser.add_argument(
        "--mean",
        type=float,
        default=0.0,
        help="Media del ruido gaussiano. Por defecto: 0.0.",
    )
    parser.add_argument(
        "--sigma",
        type=float,
        default=25.0,
        help="Desviacion estandar del ruido gaussiano. Por defecto: 25.0.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Ruta de salida de la imagen con ruido. Por defecto: V3/salidas/<nombre>_bnr.png",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Guarda la comparacion sin abrirla.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    cargar_dependencias()

    ruta_entrada = Path(args.imagen)
    ruta_bn, ruta_bnr, ruta_comparacion = construir_rutas_salida(ruta_entrada, args.output)

    imagen_original = leer_imagen(ruta_entrada)
    imagen_gris = convertir_a_gris(imagen_original)
    tipo_ruido = args.noise or pedir_tipo_ruido()

    if tipo_ruido == "salt-pepper":
        imagen_con_ruido = agregar_ruido_sal_pimienta(imagen_gris, args.amount)
    else:
        imagen_con_ruido = agregar_ruido_gaussiano(imagen_gris, args.mean, args.sigma)

    guardar_imagen(ruta_bn, imagen_gris)
    guardar_imagen(ruta_bnr, imagen_con_ruido)
    crear_comparacion(
        imagen_original,
        imagen_gris,
        imagen_con_ruido,
        ruta_comparacion,
        mostrar=not args.no_show,
    )

    print(f"Imagen en blanco y negro guardada en: {ruta_bn}")
    print(f"Ruido aplicado: {tipo_ruido}")
    print(f"Imagen en blanco y negro con ruido guardada en: {ruta_bnr}")
    print(f"Comparacion guardada en: {ruta_comparacion}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"Error: {exc}")
        raise SystemExit(1)
