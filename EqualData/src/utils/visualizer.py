import pandas as pd
import altair as alt

def grafico_por_pais(df):
    chart = alt.Chart(df).mark_bar().encode(
        x='pais:O',
        y='count():Q',
        color='derecho:N'
    ).properties(
        title='Distribución de Derechos por País'
    )
    return chart

def grafico_por_derecho(df):
    chart = alt.Chart(df).mark_bar().encode(
        x='derecho:O',
        y='count():Q',
        color='pais:N'
    ).properties(
        title='Distribución de Derechos por Derecho'
    )
    return chart