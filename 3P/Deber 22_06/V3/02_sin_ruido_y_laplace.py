"""Reduce ruido con filtro de mediana y realza bordes con Laplace.

Entrada recomendada: una imagen generada por 01_bn_y_ruido.py. Primero limpia
ruido impulsivo y despues aplica un kernel Laplaciano para mejorar nitidez.
"""

import argparse
import sys
from pathlib import Path


DEFAULT_OUTPUT_DIR = Path("V3") / "salidas"
LAPLACE_KERNEL = [1, 1, 1, 1, -8, 1, 1, 1, 1]
cv2 = None
np = None
Image = None
ImageFilter = None
plt = None


def cargar_dependencias():
    global cv2, np, Image, ImageFilter, plt
    try:
        import cv2 as cv2_module
        import numpy as np_module
        import matplotlib.pyplot as plt_module
        from PIL import Image as image_module
        from PIL import ImageFilter as image_filter_module
    except ModuleNotFoundError as exc:
        print(f"Falta instalar la dependencia: {exc.name}")
        print(f"Python en uso: {sys.executable}")
        print("Ejecuta: python -m pip install -r V3/requirements.txt")
        print("Si tus paquetes estan en Python 3.12, usa: py -3.12 V3/02_sin_ruido_y_laplace.py <imagen>")
        sys.exit(1)

    cv2 = cv2_module
    np = np_module
    Image = image_module
    ImageFilter = image_filter_module
    plt = plt_module


def leer_imagen_gris(ruta):
    imagen = cv2.imread(str(ruta), cv2.IMREAD_GRAYSCALE)
    if imagen is None:
        raise ValueError(f"No se pudo leer la imagen: {ruta}")
    return imagen


def validar_kernel_mediana(kernel):
    if kernel <= 1 or kernel % 2 == 0:
        raise ValueError("El kernel de mediana debe ser impar y mayor que 1.")


def aplicar_laplace_pil(imagen, peso):
    foto_limpia = Image.fromarray(imagen)
    imagen_laplace = foto_limpia.filter(
        ImageFilter.Kernel((3, 3), LAPLACE_KERNEL, 1)
    )
    datos_imagen = np.array(foto_limpia, dtype=np.float32)
    datos_laplace = np.array(imagen_laplace, dtype=np.float32)
    datos_nitidez = datos_imagen - (peso * datos_laplace)
    return np.clip(datos_nitidez, 0, 255).astype(np.uint8)


def guardar_imagen(ruta, imagen):
    ruta.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(ruta), imagen):
        raise ValueError(f"No se pudo guardar la imagen en: {ruta}")


def obtener_nombre_base(ruta_entrada):
    nombre_base = ruta_entrada.stem
    for sufijo in ("_bnr", "_bn"):
        if nombre_base.endswith(sufijo):
            return nombre_base[: -len(sufijo)]
    return nombre_base


def crear_comparacion(imagen_ruido, imagen_sin_ruido, imagen_laplace, ruta_salida, mostrar):
    imagenes = [imagen_ruido, imagen_sin_ruido, imagen_laplace]
    titulos = [
        "Imagen ruidosa",
        "Resultado filtrado",
        "Realce por bordes",
    ]

    figura, ejes = plt.subplots(1, 3, figsize=(14, 5))
    for eje, imagen, titulo in zip(ejes, imagenes, titulos):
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


def parse_args():
    parser = argparse.ArgumentParser(
        description="Quita ruido con mediana y mejora nitidez con Laplace."
    )
    parser.add_argument("imagen", help="Ruta de la imagen en gris con ruido.")
    parser.add_argument(
        "--median-kernel",
        type=int,
        default=5,
        help="Tamano impar del kernel para cv2.medianBlur. Por defecto: 5.",
    )
    parser.add_argument(
        "--laplace-weight",
        type=float,
        default=1.0,
        help="Peso w para imagen_mejorada = imagen - w * laplace. Por defecto: 1.0.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help=f"Carpeta de salida. Por defecto: {DEFAULT_OUTPUT_DIR}",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Guarda los resultados sin abrir la comparacion.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    cargar_dependencias()
    validar_kernel_mediana(args.median_kernel)

    ruta_entrada = Path(args.imagen)
    carpeta_salida = Path(args.output_dir)

    imagen_con_ruido = leer_imagen_gris(ruta_entrada)
    imagen_sin_ruido = cv2.medianBlur(imagen_con_ruido, args.median_kernel)
    imagen_laplace = aplicar_laplace_pil(imagen_sin_ruido, args.laplace_weight)
    nombre_base = obtener_nombre_base(ruta_entrada)

    ruta_sin_ruido = carpeta_salida / f"{nombre_base}_sin_ruido.png"
    ruta_laplace = carpeta_salida / f"{nombre_base}_laplace.png"
    ruta_comparacion = carpeta_salida / f"{nombre_base}_comparacion.png"

    guardar_imagen(ruta_sin_ruido, imagen_sin_ruido)
    guardar_imagen(ruta_laplace, imagen_laplace)
    crear_comparacion(
        imagen_con_ruido,
        imagen_sin_ruido,
        imagen_laplace,
        ruta_comparacion,
        mostrar=not args.no_show,
    )

    print(f"Imagen sin ruido guardada en: {ruta_sin_ruido}")
    print(f"Imagen con Laplace guardada en: {ruta_laplace}")
    print(f"Comparacion guardada en: {ruta_comparacion}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"Error: {exc}")
        raise SystemExit(1)
