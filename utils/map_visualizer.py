import plotly.express as px
import pycountry
import unicodedata

def country_to_iso(country_name):
    if not country_name or str(country_name).strip() == "":
        return None

    name = str(country_name).strip()
    name = unicodedata.normalize("NFC", name)

    try:
        return pycountry.countries.lookup(name).alpha_3
    except Exception:
        try:
            from unidecode import unidecode
            name_ascii = unidecode(name)
            return pycountry.countries.lookup(name_ascii).alpha_3
        except Exception:
            return None


def mapa_mundial(df, fecha_inicio=None, fecha_fin=None):
    df = df.copy()

    # --- Normalizar fecha ---
    if "fecha" in df.columns:
        df["fecha"] = df["fecha"].astype(str)

    # --- Filtrar por rango ---
    if fecha_inicio:
        df = df[df["fecha"] >= fecha_inicio]
    if fecha_fin:
        df = df[df["fecha"] <= fecha_fin]

    # --- Convertir país a ISO ---
    df["iso_3"] = df["pais"].apply(country_to_iso)

    # Evitar errores si no hay datos válidos
    df = df.dropna(subset=["iso_3"])

    # --- Agrupar ---
    datos = df.groupby(["iso_3", "pais"]).size().reset_index(name="casos")

    fig = px.choropleth(
        datos,
        locations="iso_3",
        color="casos",
        hover_name="pais",
        color_continuous_scale="Reds",
        title="Mapa Mundial de Violaciones a Derechos Humanos",
    )

    fig.update_layout(
        margin={"r":0,"t":50,"l":0,"b":0},
        height=550,
    )

    return fig
