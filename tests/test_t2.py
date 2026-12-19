"""Pruebas del generador de clientes y de las funciones de análisis."""
import numpy as np
import pandas as pd
import pytest

from src.analisis import (
    ESTRATEGIAS,
    PERFILES,
    detectar_atipicos_iqr,
    nombrar_segmentos,
    rasgos_principales,
    winsorizar,
)
from src.datos import ARQUETIPOS, RANGOS, VARIABLES, generar_clientes


@pytest.fixture(scope="module")
def df():
    return generar_clientes(n=500, n_anomalos=12, semilla=42)


def test_tamano_e_identificador(df):
    assert len(df) >= 400
    assert df["cliente_id"].is_unique
    assert list(df.columns[1:10]) == VARIABLES


@pytest.mark.parametrize("var", VARIABLES)
def test_rangos_del_enunciado(df, var):
    lo, hi = RANGOS[var]
    assert df[var].between(lo, hi).all()


def test_al_menos_cuatro_arquetipos(df):
    assert len(ARQUETIPOS) >= 4
    assert df["arquetipo_simulado"].nunique() == len(ARQUETIPOS) + 1  # + anómalos
    assert (df["arquetipo_simulado"] == "Anómalo").sum() == 12


def test_arquetipos_coherentes(df):
    medias = df.groupby("arquetipo_simulado")[VARIABLES].mean()
    assert medias["ticket_promedio_usd"].idxmax() == "Premium"
    assert medias.loc["Cazador de ofertas", "porcentaje_compras_con_descuento"] > 0.7
    assert medias.drop("Anómalo")["dias_desde_ultima_compra"].idxmax() == "Dormido"
    assert medias.drop("Anómalo")["tasa_abandono_carrito"].idxmax() == "Explorador indeciso"
    assert medias.drop("Anómalo")["frecuencia_compras_mes"].idxmax() == "Leal frecuente"


def test_no_perfectamente_separables(df):
    # Hay solapamiento: algún cazador de ofertas compra con poco descuento.
    caz = df[df["arquetipo_simulado"] == "Cazador de ofertas"]
    assert caz["porcentaje_compras_con_descuento"].min() < 0.6


def test_reproducible():
    assert generar_clientes(n=60, n_anomalos=2, semilla=3).equals(generar_clientes(n=60, n_anomalos=2, semilla=3))


def test_parametros_invalidos():
    with pytest.raises(ValueError):
        generar_clientes(n=10, n_anomalos=10)


def test_iqr_detecta_extremo():
    d = pd.DataFrame({"x": [1, 2, 2, 3, 3, 3, 4, 100]})
    m = detectar_atipicos_iqr(d, ["x"], factor=3.0)
    assert m["x"].tolist() == [False] * 7 + [True]


def test_winsorizar_no_elimina_filas(df):
    t, lim = winsorizar(df, VARIABLES, 0.01, 0.99)
    assert len(t) == len(df)
    for v in VARIABLES:
        assert t[v].max() <= lim.loc[v, "p_sup"] + 1e-9
        assert t[v].min() >= lim.loc[v, "p_inf"] - 1e-9


def test_nombrar_segmentos_asigna_perfil_correcto():
    cols = VARIABLES
    filas = []
    for nombre in PERFILES:
        filas.append(pd.Series(PERFILES[nombre]).reindex(cols).fillna(0.0))
    medias_z = pd.DataFrame(filas[::-1]).reset_index(drop=True)
    nombres = nombrar_segmentos(medias_z)
    assert list(nombres.values()) == list(PERFILES)[::-1]


def test_nombrar_con_clusters_sobrantes():
    medias_z = pd.DataFrame(np.zeros((7, len(VARIABLES))), columns=VARIABLES)
    nombres = nombrar_segmentos(medias_z)
    assert sum(n.startswith("Segmento mixto") for n in nombres.values()) == 2


def test_estrategia_por_perfil():
    assert set(ESTRATEGIAS) == set(PERFILES)
    for texto in ESTRATEGIAS.values():
        assert texto.count(".") <= 3  # máximo tres frases


def test_rasgos_principales():
    s = pd.Series({"a": 0.1, "b": -2.0, "c": 1.5})
    assert rasgos_principales(s, n=2).startswith("b bajo")
