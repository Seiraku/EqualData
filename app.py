import streamlit as st
import pandas as pd
from utils.map_visualizer import mapa_mundial
from utils.data_loader import init_db, cargar_csv, obtener_datos
from utils.visualizer import grafico_por_pais, grafico_por_derecho
from utils.classifier import ArticleClassifier
from utils.semantic_classifier import SemanticClassifier
import pycountry
import hashlib

import importlib

try:
    module = importlib.import_module("utils.gemini_service")
    GeminiClient = getattr(module, "GeminiClient")
except Exception:
    import os

    class GeminiClient:
        def __init__(self, api_key=None, api_secret=None):
            self.api_key = api_key or os.getenv("GEMINI_API_KEY")
            self.api_secret = api_secret or os.getenv("GEMINI_API_SECRET")
            self.remote = bool(self.api_key and self.api_secret)

        def sort_data(self, df, params):
            if df is None or df.empty:
                return df
            df_out = df.copy()
            try:
                sort_by = params.get("sort_by")
                ascending = params.get("ascending", True)
                limit = int(params.get("limit", 0)) if params.get("limit") is not None else 0
                if sort_by:
                    df_out = df_out.sort_values(by=sort_by, ascending=ascending)
                if limit and limit > 0:
                    df_out = df_out.head(limit)
            except Exception:
                return df
            return df_out

def safe_rerun():
    """Intentar reiniciar la app; si no es posible, pedir recarga manual."""
    try:
        # intento directo (versiones antiguas)
        st.experimental_rerun()
    except Exception:
        try:
            # fallback: reescribir los query-params para forzar un rerun en muchas versiones
            st.stop()
        except Exception:
            st.warning("No se pudo reiniciar automáticamente. Por favor recarga la página (F5).")
            st.stop()

st.set_page_config(page_title="EQUALDATA", layout="wide")
st.title("🌐 EQUALDATA - Observatorio de Derechos Humanos")

# Inicializar base de datos
init_db()

# Cargar datos una vez
df = obtener_datos()

# Navegación en la barra lateral: una "pestaña" por funcionalidad
st.sidebar.title("Navegación")
page = st.sidebar.radio("Ir a:", ["Mapa y visualizaciones", "Clasificación (DUDH)", "Datos recopilados", "Pruebas"])

# --- Página: Mapa y visualizaciones ---
if page == "Mapa y visualizaciones":
    st.header("Mapa y visualizaciones")
    st.subheader("📊 Visualización de indicadores")
    col1, col2 = st.columns(2)
    with col1:
        st.altair_chart(grafico_por_pais(df), use_container_width=True)
    with col2:
        st.altair_chart(grafico_por_derecho(df), use_container_width=True)

    st.subheader("🗺️ Mapa mundial de reportes")
    col1, col2 = st.columns(2)
    with col1:
        fecha_inicio = st.date_input("Fecha inicio", value=None)
    with col2:
        fecha_fin = st.date_input("Fecha fin", value=None)

    fecha_inicio_str = str(fecha_inicio) if fecha_inicio else None
    fecha_fin_str = str(fecha_fin) if fecha_fin else None

    fig = mapa_mundial(df, fecha_inicio_str, fecha_fin_str)
    st.plotly_chart(fig, use_container_width=True)

# --- Página: Clasificación (DUDH) ---
elif page == "Clasificación (DUDH)":
    import datetime
    import unicodedata
    from pathlib import Path

    st.header("Clasificador semántico por artículos (DUDH)")

    try:
        # no instanciamos el modelo aún (lazy load en el botón)
        sem_clf = None
    except Exception:
        sem_clf = None

    query = st.text_area("Ingresa el texto a clasificar (consulta):", height=160)
    show_full = st.checkbox("Mostrar artículos completos", value=False)
    # Umbral oculto usado por el clasificador semántico
    _SEM_UMBRAL = 0.35

    if st.button("Clasificar (semántico)"):
        if not query.strip():
            st.warning("Ingresa texto para clasificar.")
        else:
            try:
                with st.spinner("Cargando modelo semántico (CPU). Esto puede tardar unos segundos..."):
                    sem_clf = SemanticClassifier("data/DUDH.txt", model_name="paraphrase-multilingual-MiniLM-L12-v2", device="cpu")
                    sem_clf.init_model()
            except Exception as e:
                st.error(
                    "No se pudo cargar el modelo semántico en este entorno.\n"
                    "Opciones:\n"
                    "- Instalar sentence-transformers y una versión compatible de torch (CPU) en el venv.\n"
                    "- Usar la clasificación local TF‑IDF (no activa actualmente).\n\n"
                    f"Error técnico: {e}"
                )
            else:
                sem_results = sem_clf.classify(query, threshold=_SEM_UMBRAL, top_k=10)
                if not sem_results:
                    st.info("No se encontraron coincidencias semánticas sobre el umbral.")
                else:
                    st.markdown("#### Resultados semánticos relevantes")
                    for num, title, score, body in sem_results:
                        st.markdown(f"**Artículo {num} — {title}**  \nScore: {score:.3f}")
                        with st.expander("Ver contenido del artículo"):
                            if show_full:
                                st.write(body)
                            else:
                                st.write(body[:1000].replace("\n", " ") + ("..." if len(body) > 1000 else ""))

                    # Después de mostrar resultados, permitir indicar país y guardar en la DB
                    st.markdown("---")
                    existing_countries = []
                    if df is not None and "pais" in df.columns:
                        existing_countries = sorted([str(x).strip() for x in df["pais"].dropna().unique() if str(x).strip()])
                    if existing_countries:
                        pais = st.selectbox("País desde donde se denuncia:", options=["-- otro --"] + existing_countries)
                        if pais == "-- otro --":
                            pais = st.text_input("Especificar país:")
                    else:
                        pais = st.text_input("País desde donde se denuncia:")

                    # Selección / entrada del país (lista mundial) — no auto‑save
                    countries = ["-- seleccionar país --"] + sorted([c.name for c in pycountry.countries])
                    selected = st.selectbox("País desde donde se denuncia:", countries, index=0, key="select_country")

                    # Si el usuario elige "-- seleccionar país --" puede ingresar manualmente
                    custom_country = None
                    if selected == "-- seleccionar país --":
                        custom_country = st.text_input("Especificar país (para opciones no listadas):", key="custom_country")

                    # Guardar solo si hay resultados y país seleccionado
                    country_to_save = None
                    if selected != "-- seleccionar país --":
                        country_to_save = selected
                    elif custom_country and custom_country.strip():
                        country_to_save = custom_country.strip()

                    # Hash para evitar guardar dos veces la misma consulta/resultados
                    results_ids = ",".join(str(r[0]) for r in sem_results)
                    key_hash = hashlib.sha256(f"{query}|{results_ids}".encode("utf-8")).hexdigest()[:10]
                    saved_key = f"saved_{key_hash}"

                    # Mostrar botón permanente para guardar; desactivado si faltan datos o ya guardado
                    save_disabled = (not country_to_save) or (not sem_results) or st.session_state.get(saved_key, False)
                    if st.button("Guardar denuncia en la base de datos", disabled=save_disabled):
                        if not country_to_save:
                            st.warning("Selecciona o escribe un país antes de guardar.")
                        elif not sem_results:
                            st.warning("No hay resultados semánticos para guardar.")
                        else:
                            try:
                                import pandas as pd
                                from pathlib import Path
                                import unicodedata, datetime

                                target_path = Path("data/example_data.csv")
                                if target_path.exists():
                                    try:
                                        df_existing = pd.read_csv(target_path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
                                    except Exception:
                                        df_existing = pd.read_csv(target_path, dtype=str, keep_default_na=False, encoding="latin1")
                                else:
                                    df_existing = pd.DataFrame()

                                rows = []
                                fecha_iso = datetime.date.today().isoformat()
                                pais_norm = unicodedata.normalize("NFC", str(country_to_save).strip())
                                query_norm = unicodedata.normalize("NFC", str(query).strip())
                                for num, title, score, body in sem_results:
                                    articulo_label = f"{num} - {title}"
                                    descripcion = f"{query_norm}\n\nArtículo matched (semántico): {articulo_label}\nScore: {score:.3f}\n\n{body if show_full else body[:1000]}"
                                    descripcion = unicodedata.normalize("NFC", descripcion)
                                    rows.append({
                                        "pais": pais_norm,
                                        "fecha": fecha_iso,
                                        "descripcion": descripcion,
                                        "articulo": articulo_label,
                                        "score": f"{score:.3f}"
                                    })

                                df_new = pd.DataFrame(rows)

                                # Alineación de columnas y concatenación
                                if not df_existing.empty:
                                    for c in df_new.columns:
                                        if c not in df_existing.columns:
                                            df_existing[c] = ""
                                    for c in df_existing.columns:
                                        if c not in df_new.columns:
                                            df_new[c] = ""
                                    df_combined = pd.concat([df_existing, df_new], ignore_index=True, sort=False)
                                else:
                                    df_combined = df_new

                                df_combined = df_combined.drop_duplicates(subset=["pais", "fecha", "descripcion"], keep="last").reset_index(drop=True)
                                df_combined.to_csv(target_path, index=False, encoding="utf-8-sig")

                                # Intentar refrescar la DB interna
                                try:
                                    cargar_csv(str(target_path))
                                except Exception:
                                    pass

                                st.success(f"Denuncia guardada para {pais_norm}. {len(df_new)} filas añadidas.")
                                st.session_state[saved_key] = True
                                # refrescar la página para que la pestaña 'Datos recopilados' muestre la entrada
                                safe_rerun()
                            except Exception as e:
                                st.error(f"Error al guardar la denuncia: {e}")

    # Opcional: modo debug semántico (mostrar scores)
    debug_sem = st.checkbox("Modo debug semántico (ver scores)", value=False)
    if debug_sem and query.strip():
        if st.button("Mostrar scores semánticos (debug)"):
            try:
                # cargar modelo si no cargado
                sem_inspect = SemanticClassifier("data/DUDH.txt", device="cpu")
                sem_inspect.init_model()
                sem_scores = sem_inspect.scores_for(query, top_k=50)
                df_scores = pd.DataFrame(sem_scores, columns=["articulo_num", "titulo", "score"])
                st.dataframe(df_scores)
                if not df_scores.empty:
                    top = df_scores.iloc[0]
                    st.markdown(f"**Top semántico:** Artículo {top['articulo_num']} — {top['titulo']} (score {top['score']:.3f})")
                    top_idx = next((i for i,a in enumerate(sem_inspect.articles) if a[0]==int(top["articulo_num"])), 0)
                    with st.expander("Contenido del top semántico (debug)"):
                        st.write(sem_inspect.articles[top_idx][2])
            except Exception as e:
                st.error("No se pudo ejecutar debug semántico: " + str(e))
# --- Página: Datos recopilados ---
elif page == "Datos recopilados":
    st.header("Datos recopilados")

    # Mostrar tabla rápida sin IDs
    st.subheader("📋 Datos (vista rápida)")
    df_display = df.copy() if df is not None else df
    if df_display is not None:
        # Eliminar cualquier columna que parezca ID
        bad_cols = [c for c in df_display.columns if c.lower() in {"id", "identifier", "registro_id"}]
        df_display = df_display.drop(columns=bad_cols, errors="ignore")
    st.dataframe(df_display)

    # Detectar columna de descripción
    desc_col = None
    for c in ["descripcion", "descripcion_hecho", "detalle", "texto", "descripcion_detalle", "contenido"]:
        if df is not None and c in df.columns:
            desc_col = c
            break

    # Control visual paginado simple
    if "rows_to_show" not in st.session_state:
        st.session_state.rows_to_show = 25

    st.markdown("### Registros (clic para ver detalles)")
    if df is None or df.empty:
        st.info("No hay datos cargados.")
    else:
        n_total = len(df)
        n_show = min(st.session_state.rows_to_show, n_total)
        subset = df.head(n_show)

        for idx, row in subset.iterrows():
            pais = str(row.get("pais", "")).strip()
            fecha = str(row.get("fecha", "")).strip()

            title = f"{pais} — {fecha}" if (pais or fecha) else f"Registro {idx}"
            with st.expander(title):
                meta = {k: row.get(k) for k in ["pais", "fecha", "categoria", "indicador"] if k in row}
                if meta:
                    st.write(meta)

                text = str(row.get(desc_col, "")) if desc_col else str(row.to_dict())
                st.markdown("**Descripción:**")
                st.write(text)

        c1, c2, c3 = st.columns(3)
        with c1:
            if st.button("Mostrar más"):
                st.session_state.rows_to_show = min(n_total, st.session_state.rows_to_show + 25)
        with c2:
            if st.button("Mostrar todo"):
                st.session_state.rows_to_show = n_total
        with c3:
            if st.button("Restablecer"):
                st.session_state.rows_to_show = 25

    st.markdown("---")
    st.subheader("Agregar datos desde CSV")

    archivo = st.file_uploader("Seleccionar archivo CSV", type=["csv"])

    if archivo is not None:
        if st.button("Procesar y agregar al CSV principal"):
            try:
                import pandas as pd
                from pathlib import Path
                from io import BytesIO

                def read_csv_multiple_encodings(uploaded_file):
                    raw = uploaded_file.read()
                    encs = ["utf-8", "utf-8-sig", "latin1", "cp1252", "iso-8859-1"]
                    for e in encs:
                        try:
                            return pd.read_csv(BytesIO(raw), encoding=e, dtype=str, keep_default_na=False), e
                        except:
                            continue
                    raise UnicodeDecodeError("csv", raw, 0, 1, "No se pudo decodificar el CSV")

                target_path = Path("data/example_data.csv")
                if target_path.exists():
                    try:
                        df_existing = pd.read_csv(target_path, dtype=str, encoding="utf-8-sig")
                    except:
                        df_existing = pd.read_csv(target_path, dtype=str, encoding="latin1")
                else:
                    df_existing = pd.DataFrame()

                df_up, used = read_csv_multiple_encodings(archivo)

                # Alinear columnas
                all_cols = sorted(set(df_existing.columns) | set(df_up.columns))
                df_existing = df_existing.reindex(columns=all_cols, fill_value="")
                df_up = df_up.reindex(columns=all_cols, fill_value="")

                df_combined = pd.concat([df_existing, df_up], ignore_index=True)

                # Deduplicar sin ID → por filas completas
                df_combined = df_combined.drop_duplicates().reset_index(drop=True)

                df_combined.to_csv(target_path, index=False, encoding="utf-8-sig")

                # Recargar a la base
                try:
                    cargar_csv(str(target_path))
                except:
                    pass

                st.success(f"CSV añadido correctamente (codificación detectada: {used}). Total de filas: {len(df_combined)}")
                safe_rerun()
            except Exception as e:
                st.error(f"Error procesando CSV: {e}")

# Nueva pestaña: Pruebas
elif page == "Pruebas":
    from pathlib import Path
    from datetime import datetime

    st.header("Pestaña de pruebas / reportes")
    st.write("Pega aquí el error o mensaje y pulsa 'Enviar'. Se guardará en data/errors.log (UTF-8).")

    titulo = st.text_input("Título (opcional):")
    mensaje = st.text_area("Error / Mensaje de prueba:", height=240)

    if st.button("Enviar a pruebas"):
        if not mensaje or not mensaje.strip():
            st.warning("Pega un texto antes de enviar.")
        else:
            log_path = Path("data/errors.log")
            log_path.parent.mkdir(parents=True, exist_ok=True)
            entry_header = f"--- ENTRY {datetime.utcnow().isoformat()} UTC ---\n"
            entry = entry_header + (f"Title: {titulo}\n" if titulo else "") + mensaje.strip() + "\n\n"
            try:
                # append en UTF-8
                with log_path.open("a", encoding="utf-8") as f:
                    f.write(entry)
                st.success("Mensaje guardado en data/errors.log")
            except Exception as e:
                st.error(f"No se pudo guardar el mensaje: {e}")

    st.markdown("---")
    if st.button("Mostrar últimos 20 registros"):
        log_path = Path("data/errors.log")
        if not log_path.exists():
            st.info("No hay registros guardados aún.")
        else:
            try:
                content = log_path.read_text(encoding="utf-8", errors="replace")
                entries = [e.strip() for e in content.split("--- ENTRY ") if e.strip()]
                last = entries[-20:]
                for e in reversed(last):
                    with st.expander(e.splitlines()[0] if e.splitlines() else "Registro", expanded=False):
                        st.text(e)
                st.download_button("Descargar log completo", content, "errors.log", "text/plain")
            except Exception as e:
                st.error(f"No se pudo leer el log: {e}")

