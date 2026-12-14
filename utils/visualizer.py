import altair as alt
import pandas as pd

def grafico_por_pais(df):
    df = df.copy()

    if "pais" in df.columns:
        df["pais"] = df["pais"].fillna("Desconocido")

    return (
        alt.Chart(df)
        .mark_bar()
        .encode(
            x=alt.X("pais:N", sort="-y"),
            y="count()",
            color="pais"
        )
        .properties(title="Cantidad de reportes por país")
    )


def grafico_por_derecho(df):
    df = df.copy()

    if "derecho" in df.columns:
        df["derecho"] = df["derecho"].fillna("No especificado")

    return (
        alt.Chart(df)
        .mark_bar()
        .encode(
            x=alt.X("derecho:N", sort="-y"),
            y="count()",
            color="derecho"
        )
        .properties(title="Distribución por tipo de derecho")
    )
