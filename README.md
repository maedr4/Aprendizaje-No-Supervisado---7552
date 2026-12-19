# Tarea 2 · Aprendizaje no supervisado: segmentación de clientes de e-commerce

Base de Conocimiento · Ingeniería de Software · 7.º semestre · ESPOCH

Genero 500 clientes a partir de 5 arquetipos con ruido realista y 12 clientes anómalos, trato los
valores extremos, elijo k con el codo y el Silhouette, segmento con K-Means, detecto anomalías con
DBSCAN y propongo una estrategia de marketing por segmento.

## Estructura

```
tarea2-no-supervisado/
├─ notebooks/tarea2_no_supervisado.ipynb   notebook principal, ya ejecutado
├─ src/datos.py                            generador con arquetipos y anómalos
├─ src/analisis.py                         atípicos (IQR), winsorización, nombres y estrategias
├─ datos/clientes.csv                      dataset generado (semilla 42)
├─ resultados/                             figuras (.png) y tablas (.csv)
├─ tests/                                  pruebas automáticas (pytest)
└─ requirements.txt
```

## Instalación y ejecución

Requisitos: Python 3.11.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

| Qué | Comando |
|---|---|
| Abrir el notebook | `jupyter notebook notebooks/tarea2_no_supervisado.ipynb` → *Run All* |
| Ejecutarlo sin abrirlo | `jupyter nbconvert --to notebook --execute --inplace notebooks/tarea2_no_supervisado.ipynb` |
| Regenerar solo el dataset | `python -m src.datos` |
| Pruebas | `python -m pytest -q` |

## Gráficos generados

Pair plot · curva del codo · Silhouette · heatmap de centroides · clusters en PCA · DBSCAN con
anomalías (además: atípicos antes y después, gráfico k-distancia).

## Resultados principales

- k = 5 (Silhouette máximo 0.363; k = 6 queda segundo con 0.347).
- PCA de 2 componentes: 54.8 % de la varianza.
- K-Means estandarizado recupera los arquetipos con ARI = 0.93; sin estandarizar, ARI = 0.35.
- DBSCAN (eps = 1.6, min_samples = 6): 4 clusters y 34 puntos de ruido, entre ellos los 12 anómalos simulados.
