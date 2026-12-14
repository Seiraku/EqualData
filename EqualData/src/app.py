import streamlit as st
import pandas as pd
from utils.data_loader import init_db, cargar_csv, obtener_datos
from utils.visualizer import grafico_por_pais, grafico_por_derecho
from utils.gemini_service import GeminiClient
from classifier import categorize_text

st.set_page_config(page_title="EQUALDATA", layout="wide")
st.title("🌐 EQUALDATA - Observatorio de Derechos Humanos")

# Inicializar base de datos
init_db()

# Sección lateral
st.sidebar.header("Opciones")
accion = st.sidebar.selectbox("Selecciona una acción:", ["Ver datos", "Cargar CSV", "Categorizar texto"])

if accion == "Cargar CSV":
    st.sidebar.info("Carga de datos locales")
    archivo = st.file_uploader("Seleccionar archivo CSV", type=["csv"])
    if archivo:
        df = pd.read_csv(archivo)
        df.to_csv("data/example_data.csv", index=False)
        cargar_csv("data/example_data.csv")
        st.success("Datos cargados correctamente.")

elif accion == "Categorizar texto":
    st.sidebar.info("Introduce el texto para categorizar")
    input_text = st.text_area("Texto a categorizar")
    if st.sidebar.button("Categorizar"):
        categories = categorize_text(input_text)
        st.subheader("Categorías encontradas")
        st.write(categories)

# Gemini options
st.sidebar.header("Gemini (sorting) options")
use_gemini = st.sidebar.checkbox("Enable Gemini sorting UI", value=False)
gemini_remote = st.sidebar.checkbox("Attempt remote Gemini call if credentials present", value=False)

# Mostrar datos
df = obtener_datos()
st.subheader("📋 Datos recopilados")
st.dataframe(df)

if use_gemini:
    gemini_client = GeminiClient()
    st.sidebar.subheader("Quick sort")
    cols = list(df.columns)
    sort_by = st.sidebar.multiselect("Columns to sort by", cols)
    order = st.sidebar.selectbox("Order", ["ascending", "descending"])
    limit = st.sidebar.number_input("Limit rows (0 = no limit)", min_value=0, value=0, step=1)

    st.sidebar.subheader("Advanced (JSON) - optional")
    advanced = st.sidebar.text_area("JSON params", value="{}", height=120)
    try:
        advanced_params = {} if not advanced.strip() else pd.io.json.loads(advanced)
    except Exception:
        advanced_params = {}
        st.sidebar.error("Advanced JSON not valid")

    if st.sidebar.button("Sort with Gemini"):
        params = dict(advanced_params)
        if sort_by:
            params["sort_by"] = sort_by
            params["ascending"] = True if order == "ascending" else False
        if limit and limit > 0:
            params["limit"] = int(limit)
        sorted_df = gemini_client.sort_data(df, params)
        st.subheader("🔎 Datos ordenados (Gemini)")
        st.dataframe(sorted_df)
        col1, col2 = st.columns(2)
        with col1:
            st.altair_chart(grafico_por_pais(sorted_df), use_container_width=True)
        with col2:
            st.altair_chart(grafico_por_derecho(sorted_df), use_container_width=True)

# Visualizaciones
st.subheader("📊 Visualización de indicadores")
col1, col2 = st.columns(2)
with col1:
    st.altair_chart(grafico_por_pais(df), use_container_width=True)
with col2:
    st.altair_chart(grafico_por_derecho(df), use_container_width=True)

# Exportar
st.download_button("Descargar datos en CSV", df.to_csv(index=False), "equaldata_export.csv", "text/csv")

st.markdown("---")
st.caption("Versión prototipo - Proyecto EQUALDATA © 2025")