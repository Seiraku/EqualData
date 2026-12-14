import pandas as pd
import sqlite3

DB_PATH = "data/db.sqlite"

def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS reportes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            fuente TEXT,
            pais TEXT,
            derecho TEXT,
            descripcion TEXT,
            fecha TEXT
        )
    """)
    conn.commit()
    conn.close()


def cargar_csv(path="data/example_data.csv"):
    """
    Carga un CSV sin necesidad de columna ID.
    Inserta cada registro y deja que SQLite genere el ID autoincremental.
    """

    df = pd.read_csv(path)

    # Si viene una columna ID del CSV, se elimina
    if "id" in df.columns:
        df = df.drop(columns=["id"])

    conn = sqlite3.connect(DB_PATH)

    for _, row in df.iterrows():
        conn.execute("""
            INSERT INTO reportes (fuente, pais, derecho, descripcion, fecha)
            VALUES (?, ?, ?, ?, ?)
        """, (
            row.get("fuente"),
            row.get("pais"),
            row.get("derecho"),
            row.get("descripcion"),
            row.get("fecha")
        ))

    conn.commit()
    conn.close()


def obtener_datos():
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql("SELECT * FROM reportes", conn)
    conn.close()
    return df
