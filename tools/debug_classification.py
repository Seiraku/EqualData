import sys
from pathlib import Path
project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))

from utils.classifier import ArticleClassifier

# Pega aquí tu texto de prueba
query = (
    "En una pequeña ciudad, la policía detiene a un grupo de manifestantes pacíficos "
    "que protestaban por mejoras laborales. Sin orden judicial ni motivos legales, "
    "los agentes los trasladan a una comisaría donde permanecen incomunicados por más de 48 horas. "
    "Durante ese tiempo, algunos son golpeados y se les niega el acceso a agua y atención médica. "
    "Además, las autoridades confiscan sus teléfonos y les impiden contactar a sus familias o abogados. "
    "Este hecho constituye una grave violación de derechos como la libertad de expresión, "
    "la integridad física y el debido proceso."
)

clf = ArticleClassifier("data/DUDH.txt")
print("Artículos detectados:", clf.article_count())
print("Primeros 6 artículos (num — título):")
for i, a in enumerate(clf.articles[:6]):
    num, title, _ = a
    print(f" {i+1}. {num} — {title[:120]}")

# Scores ordenados
scores = clf.scores_for(query)
print("\nTop 10 scores (artículo_num, título, score):")
for i, (art_num, title, score) in enumerate(scores[:10]):
    print(f"{i+1}. Art {art_num} — {title[:80]} : {score:.4f}")

if not scores:
    print("\nNo hay scores -> revisa que DUDH.txt esté segmentado en artículos.")
else:
    top_num = scores[0][0]
    # buscar índice del artículo top en clf.articles
    top_idx = next((i for i,a in enumerate(clf.articles) if a[0]==top_num), None)
    if top_idx is None:
        top_idx = 0
    _, top_title, top_body = clf.articles[top_idx]
    print(f"\nArtículo top (num {top_num} — {top_title}):\n")
    print(top_body[:1500], "\n---\n")

    # comparar tokens TF-IDF entre query y artículo top
    try:
        vec = clf._vectorizer
        feat = vec.get_feature_names_out()
        q_v = vec.transform([query])
        art_v = clf._tfidf[top_idx]
        q_idx = q_v.nonzero()[1]
        art_idx = art_v.nonzero()[1]
        q_tokens = {feat[i] for i in q_idx}
        art_tokens = {feat[i] for i in art_idx}
        common = q_tokens & art_tokens
        print("Tokens query (top):", sorted(list(q_tokens))[:30])
        print("Tokens article (top):", sorted(list(art_tokens))[:30])
        print("Tokens en común (muestra):", sorted(list(common))[:40])
        if not common:
            print("\n=> No hay tokens en común entre la consulta y el artículo top (TF‑IDF).")
    except Exception as e:
        print("No se pudo comparar tokens TF‑IDF:", e)

    print("\nSugerencias rápidas:")
    print("- Si article_count == 1: la segmentación de DUDH falló (regex).")
    print("- Si top score < ~0.5: baja el umbral (ej. 0.40) o usa clasificación semántica (embeddings/LLM).")
    print("- Comprueba normalización: acentos, stopwords y longitud de la consulta.")