import sys
from pathlib import Path

# Asegurar que el package utils sea importable desde la raíz del proyecto
project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))

from utils.classifier import ArticleClassifier

if __name__ == "__main__":
    clf = ArticleClassifier("data/DUDH.txt")
    print("Artículos detectados:", clf.article_count())
    # Mostrar primeros 5 títulos
    for i, a in enumerate(clf.articles[:5]):
        num, title, body = a
        print(f"{i+1}. Artículo {num} — {title}")

    # Texto de ejemplo (tu caso)
    ejemplo = (
        "En una pequeña ciudad, la policía detiene a un grupo de manifestantes pacíficos "
        "que protestaban por mejoras laborales. Sin orden judicial ni motivos legales, "
        "los agentes los trasladan a una comisaría donde permanecen incomunicados por más de 48 horas. "
        "Durante ese tiempo, algunos son golpeados y se les niega el acceso a agua y atención médica. "
        "Además, las autoridades confiscan sus teléfonos y les impiden contactar a sus familias o abogados. "
        "Este hecho constituye una grave violación de derechos como la libertad de expresión, "
        "la integridad física y el debido proceso."
    )

    print("\nScores ordenados (top 10):")
    scores = clf.scores_for(ejemplo)[:10]
    for art_num, titulo, score in scores:
        print(f"Artículo {art_num} — {titulo} : {score:.4f}")

    print("\nResultados con umbral 0.50:")
    results = clf.classify(ejemplo, top_k=None, full=False, threshold=0.50, min_results=0)
    if not results:
        print("No se encontraron coincidencias por encima del umbral 0.50")
    else:
        for num, title, score, excerpt in results:
            print(f"\nArtículo {num} — {title} (score={score:.4f})\n{excerpt[:300]}...")