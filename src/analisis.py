"""Atípicos, nombres de segmentos y estrategias para el análisis de clientes."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment


def detectar_atipicos_iqr(df: pd.DataFrame, columnas: list[str], factor: float = 3.0) -> pd.DataFrame:
    """Marca con True los valores fuera de [Q1 - factor·IQR, Q3 + factor·IQR].

    factor = 3 corresponde a atípicos *extremos* (Tukey); 1.5 a atípicos leves.
    """
    q1, q3 = df[columnas].quantile(0.25), df[columnas].quantile(0.75)
    iqr = q3 - q1
    return (df[columnas] < q1 - factor * iqr) | (df[columnas] > q3 + factor * iqr)


def winsorizar(df: pd.DataFrame, columnas: list[str], inferior: float = 0.01, superior: float = 0.99):
    """Recorta cada columna a sus percentiles ``inferior`` y ``superior``.

    No elimina clientes: solo limita cuánto puede tirar un valor extremo de un centroide.
    Devuelve el DataFrame tratado y los límites usados.
    """
    limites = pd.DataFrame({"p_inf": df[columnas].quantile(inferior), "p_sup": df[columnas].quantile(superior)})
    tratado = df.copy()
    tratado[columnas] = df[columnas].clip(limites["p_inf"], limites["p_sup"], axis=1)
    return tratado, limites


# Perfil esperado de cada segmento de negocio, en desviaciones estándar respecto a la media
# general (+1 = alto, -1 = bajo, 0 = neutro). Sirve para asignar el nombre más parecido a cada
# centroide; la justificación final se lee en la tabla de medias.
PERFILES = {
    "Cazadores de ofertas": {"porcentaje_compras_con_descuento": 1.5, "ticket_promedio_usd": -0.7,
                             "tasa_abandono_carrito": 0.3},
    "Clientes premium": {"ticket_promedio_usd": 2.0, "porcentaje_compras_con_descuento": -1.0,
                         "tasa_abandono_carrito": -0.8, "num_devoluciones_año": -0.5},
    "Leales frecuentes": {"frecuencia_compras_mes": 2.0, "num_categorias_distintas": 1.5,
                          "num_reviews_escritos": 1.5, "dias_desde_ultima_compra": -0.8},
    "Exploradores indecisos": {"horas_navegacion_semana": 1.8, "tasa_abandono_carrito": 1.5,
                               "frecuencia_compras_mes": -0.6},
    "Clientes dormidos": {"dias_desde_ultima_compra": 2.2, "horas_navegacion_semana": -1.0,
                          "frecuencia_compras_mes": -0.7},
}

ESTRATEGIAS = {
    "Cazadores de ofertas": "Campañas de cupones por tiempo limitado y combos que suban el ticket. "
                            "Avisar de rebajas en sus categorías. Medir margen neto, no solo ventas.",
    "Clientes premium": "Programa VIP con envío gratis y atención prioritaria. Lanzamientos exclusivos "
                        "sin descuentos. Evitar saturarlos con promociones masivas.",
    "Leales frecuentes": "Puntos por compra y por reseña. Recomendaciones cruzadas entre sus categorías. "
                         "Invitarlos a un programa de embajadores.",
    "Exploradores indecisos": "Recordatorios de carrito abandonado con envío gratis. Reseñas y comparadores "
                              "visibles en la ficha. Chat de ayuda durante la navegación.",
    "Clientes dormidos": "Campaña de reactivación por correo con un incentivo único. Encuesta corta de "
                         "salida. Si no responden en 60 días, bajar la frecuencia de contacto.",
}


def nombrar_segmentos(medias_z: pd.DataFrame) -> dict:
    """Asigna a cada cluster el perfil de negocio más cercano (asignación húngara 1 a 1).

    ``medias_z``: centroides en z-scores (filas = clusters, columnas = variables).
    Si hay más clusters que perfiles, los sobrantes se llaman 'Segmento mixto N'.
    """
    perfiles = pd.DataFrame(PERFILES).T.reindex(columns=medias_z.columns).fillna(0.0)
    costo = np.array([[np.linalg.norm(medias_z.loc[c] - perfiles.loc[p]) for p in perfiles.index]
                      for c in medias_z.index])
    filas, cols = linear_sum_assignment(costo)
    nombres = {medias_z.index[f]: perfiles.index[c] for f, c in zip(filas, cols)}
    for i, c in enumerate([c for c in medias_z.index if c not in nombres], start=1):
        nombres[c] = f"Segmento mixto {i}"
    return nombres


def rasgos_principales(medias_z: pd.Series, n: int = 3) -> str:
    """Describe las ``n`` variables que más se alejan de la media en un centroide."""
    top = medias_z.reindex(medias_z.abs().sort_values(ascending=False).index[:n])
    return ", ".join(f"{v} {'alto' if z > 0 else 'bajo'} ({z:+.1f} σ)" for v, z in top.items())
