"""Dataset sintético de clientes de e-commerce construido a partir de arquetipos.

Cada arquetipo define el comportamiento típico (media) y la dispersión de cada
variable. Las distribuciones se solapan a propósito: los grupos no son
perfectamente separables. Además se inyecta un pequeño grupo de clientes
anómalos (clientes con tres variables en un extremo) para que el análisis de atípicos y DBSCAN
tengan algo real que detectar.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

VARIABLES = [
    "frecuencia_compras_mes",
    "ticket_promedio_usd",
    "dias_desde_ultima_compra",
    "num_categorias_distintas",
    "porcentaje_compras_con_descuento",
    "num_devoluciones_año",
    "horas_navegacion_semana",
    "num_reviews_escritos",
    "tasa_abandono_carrito",
]

# Rangos del enunciado: los valores generados se recortan a estos límites.
RANGOS = {
    "frecuencia_compras_mes": (0.5, 20),
    "ticket_promedio_usd": (5, 500),
    "dias_desde_ultima_compra": (1, 365),
    "num_categorias_distintas": (1, 15),
    "porcentaje_compras_con_descuento": (0.0, 1.0),
    "num_devoluciones_año": (0, 10),
    "horas_navegacion_semana": (0.5, 30),
    "num_reviews_escritos": (0, 50),
    "tasa_abandono_carrito": (0.0, 1.0),
}
ENTEROS = ["dias_desde_ultima_compra", "num_categorias_distintas", "num_devoluciones_año", "num_reviews_escritos"]

# Arquetipos: (proporción, {variable: (media, desviación)}).
# Las variables positivas y asimétricas (ticket, recencia, reviews) se generan en
# escala logarítmica para que tengan colas realistas.
ARQUETIPOS = {
    "Cazador de ofertas": (0.28, {
        "frecuencia_compras_mes": (4.0, 1.4),
        "ticket_promedio_usd": (28, 0.35),
        "dias_desde_ultima_compra": (20, 0.55),
        "num_categorias_distintas": (4, 1.5),
        "porcentaje_compras_con_descuento": (0.82, 0.09),
        "num_devoluciones_año": (1.5, 1.0),
        "horas_navegacion_semana": (8, 2.5),
        "num_reviews_escritos": (3, 0.6),
        "tasa_abandono_carrito": (0.55, 0.12),
    }),
    "Premium": (0.16, {
        "frecuencia_compras_mes": (3.5, 1.3),
        "ticket_promedio_usd": (270, 0.28),
        "dias_desde_ultima_compra": (14, 0.55),
        "num_categorias_distintas": (5, 1.8),
        "porcentaje_compras_con_descuento": (0.10, 0.07),
        "num_devoluciones_año": (0.6, 0.6),
        "horas_navegacion_semana": (4.5, 1.8),
        "num_reviews_escritos": (7, 0.6),
        "tasa_abandono_carrito": (0.18, 0.09),
    }),
    "Leal frecuente": (0.20, {
        "frecuencia_compras_mes": (11.5, 2.8),
        "ticket_promedio_usd": (60, 0.3),
        "dias_desde_ultima_compra": (4, 0.5),
        "num_categorias_distintas": (10, 2.0),
        "porcentaje_compras_con_descuento": (0.35, 0.10),
        "num_devoluciones_año": (2.0, 1.2),
        "horas_navegacion_semana": (11, 3.0),
        "num_reviews_escritos": (18, 0.45),
        "tasa_abandono_carrito": (0.22, 0.09),
    }),
    "Explorador indeciso": (0.20, {
        "frecuencia_compras_mes": (1.6, 0.7),
        "ticket_promedio_usd": (75, 0.35),
        "dias_desde_ultima_compra": (55, 0.5),
        "num_categorias_distintas": (3, 1.3),
        "porcentaje_compras_con_descuento": (0.40, 0.13),
        "num_devoluciones_año": (1.0, 0.9),
        "horas_navegacion_semana": (19, 4.0),
        "num_reviews_escritos": (1.5, 0.7),
        "tasa_abandono_carrito": (0.80, 0.08),
    }),
    "Dormido": (0.16, {
        "frecuencia_compras_mes": (0.8, 0.3),
        "ticket_promedio_usd": (45, 0.4),
        "dias_desde_ultima_compra": (210, 0.3),
        "num_categorias_distintas": (2, 1.0),
        "porcentaje_compras_con_descuento": (0.30, 0.12),
        "num_devoluciones_año": (0.4, 0.5),
        "horas_navegacion_semana": (1.5, 0.8),
        "num_reviews_escritos": (0.8, 0.7),
        "tasa_abandono_carrito": (0.50, 0.15),
    }),
}
# Factor que amplía la dispersión de todos los arquetipos (solapamiento realista).
RUIDO = 1.3
LOG = {"ticket_promedio_usd", "dias_desde_ultima_compra", "num_reviews_escritos"}


def _arquetipo(nombre: str, n: int, rng: np.random.Generator) -> pd.DataFrame:
    _, params = ARQUETIPOS[nombre]
    datos = {}
    for var, (media, desv) in params.items():
        if var in LOG:
            datos[var] = rng.lognormal(np.log(media + 1), desv * RUIDO, n) - 1
        else:
            datos[var] = rng.normal(media, desv * RUIDO, n)
    df = pd.DataFrame(datos)
    df["arquetipo_simulado"] = nombre
    return df


def _anomalos(n: int, rng: np.random.Generator) -> pd.DataFrame:
    """Clientes anómalos: parten de un arquetipo y llevan 3 variables a un extremo del rango.

    Representan casos raros reales (revendedores, cuentas automatizadas, errores de
    registro). Cada uno es raro a su manera, así que no forman un grupo propio.
    """
    nombres = list(ARQUETIPOS)
    filas = []
    for _ in range(n):
        fila = _arquetipo(nombres[rng.integers(len(nombres))], 1, rng).iloc[0].copy()
        for var in rng.choice(VARIABLES, size=3, replace=False):
            lo, hi = RANGOS[var]
            # Extremo opuesto al valor típico del cliente: el más improbable para él.
            fila[var] = hi if fila[var] < (lo + hi) / 2 else lo
            fila[var] = fila[var] - rng.uniform(0, 0.03) * (hi - lo) * np.sign(fila[var] - (lo + hi) / 2)
        fila["arquetipo_simulado"] = "Anómalo"
        filas.append(fila)
    return pd.DataFrame(filas).reset_index(drop=True)


def generar_clientes(n: int = 500, n_anomalos: int = 12, semilla: int = 42) -> pd.DataFrame:
    """Genera ``n`` clientes: ``n - n_anomalos`` de los arquetipos y ``n_anomalos`` anómalos."""
    if n_anomalos < 0 or n_anomalos >= n:
        raise ValueError("n_anomalos debe estar entre 0 y n - 1")
    rng = np.random.default_rng(semilla)
    n_normales = n - n_anomalos
    proporciones = np.array([p for p, _ in ARQUETIPOS.values()])
    conteos = np.floor(proporciones / proporciones.sum() * n_normales).astype(int)
    conteos[0] += n_normales - conteos.sum()  # el resto al primer arquetipo

    partes = [_arquetipo(nombre, c, rng) for nombre, c in zip(ARQUETIPOS, conteos)]
    if n_anomalos:
        partes.append(_anomalos(n_anomalos, rng))
    df = pd.concat(partes, ignore_index=True)

    for var, (lo, hi) in RANGOS.items():
        df[var] = df[var].clip(lo, hi)
    for var in ENTEROS:
        df[var] = df[var].round().astype(int)
    for var in ["frecuencia_compras_mes", "horas_navegacion_semana"]:
        df[var] = df[var].round(1)
    df["ticket_promedio_usd"] = df["ticket_promedio_usd"].round(2)
    for var in ["porcentaje_compras_con_descuento", "tasa_abandono_carrito"]:
        df[var] = df[var].round(3)

    df = df.sample(frac=1, random_state=semilla).reset_index(drop=True)  # mezcla el orden
    df.insert(0, "cliente_id", [f"CLI-{i:05d}" for i in range(1, n + 1)])
    return df[["cliente_id"] + VARIABLES + ["arquetipo_simulado"]]


def guardar(df: pd.DataFrame, ruta: str | Path) -> Path:
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(ruta, index=False, encoding="utf-8")
    return ruta


if __name__ == "__main__":
    destino = guardar(generar_clientes(), Path(__file__).resolve().parents[1] / "datos" / "clientes.csv")
    print(f"Dataset guardado en {destino}")
