import re
import unicodedata
from typing import List, Tuple, Optional
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel


class ArticleClassifier:
    def __init__(self, dudh_path: str = "data/DUDH.txt"):
        self.path = Path(dudh_path)
        self.articles: List[Tuple[int, str, str]] = []  # (num, title, body)
        self._vectorizer: Optional[TfidfVectorizer] = None
        self._tfidf = None
        self._load_and_index()

    def _load_and_index(self):
        if not self.path.exists():
            raise FileNotFoundError(f"DUDH file no encontrado: {self.path}")

        raw = self.path.read_text(encoding="utf-8", errors="replace")
        text = unicodedata.normalize("NFC", raw)

        # Regex tolerante para "Artículo N" (con/sin acento, mayúsc/minúsc)
        pattern = re.compile(r"(?mi)^\s*Art(?:í|i)culo\s+(\d+)\b")
        matches = list(pattern.finditer(text))

        # fallback adicional si no se encontraron coincidencias
        if not matches:
            pattern2 = re.compile(r"(?mi)^\s*ART[IÍ]CULO\s+(\d+)\b")
            matches = list(pattern2.finditer(text))

        if not matches:
            # todo como un único documento
            self.articles = [(0, "DUDH", text.strip())]
        else:
            pieces = []
            for i, m in enumerate(matches):
                start = m.start()
                num = int(m.group(1))
                end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
                body = text[start:end].strip()
                title = body.splitlines()[0].strip() if body.splitlines() else f"Artículo {num}"
                pieces.append((num, title, body))
            self.articles = pieces

        # Preparar documentos para TF-IDF
        docs = [a[2] for a in self.articles]
        if not docs:
            docs = [""]

        # intentar obtener stopwords en español, fallback a lista corta
        spanish_stop = None
        try:
            from stop_words import get_stop_words

            sw = get_stop_words("spanish")
            if isinstance(sw, (list, tuple, set)):
                spanish_stop = list(sw)
        except Exception:
            spanish_stop = None

        if spanish_stop is None:
            spanish_stop = [
                "y", "de", "la", "el", "que", "en", "a", "los", "del", "se",
                "las", "por", "un", "para", "con", "no", "una", "su", "al", "es",
                "como", "más", "o", "pero", "sus", "le", "ya", "este"
            ]

        self._vectorizer = TfidfVectorizer(stop_words=spanish_stop)
        self._tfidf = self._vectorizer.fit_transform(docs)

    def classify(
        self,
        query: str,
        top_k: Optional[int] = None,
        full: bool = False,
        threshold: Optional[float] = 0.1,
        min_results: int = 1,
    ) -> List[Tuple[int, str, float, str]]:
        """
        Devuelve (article_number, title, score(float), excerpt_or_full).
        - Si top_k se pasa, devuelve los top_k.
        - Si top_k es None, selecciona todos con score >= threshold. Si ninguno y min_results>0,
          devuelve hasta min_results mejores como fallback.
        """
        if not query or not query.strip():
            return []

        q_vec = self._vectorizer.transform([query])
        sims = linear_kernel(q_vec, self._tfidf).flatten()
        ranked = sims.argsort()[::-1]

        if top_k is not None:
            sel_idx = ranked[: max(0, int(top_k))]
        else:
            if threshold is None:
                threshold = 0.0
            sel_idx = [int(i) for i in ranked if float(sims[i]) >= float(threshold)]
            if not sel_idx and min_results and min_results > 0:
                sel_idx = list(ranked[:min_results])

        results: List[Tuple[int, str, float, str]] = []
        for idx in sel_idx:
            score = float(sims[int(idx)])  # garantizar Python float
            num, title, body = self.articles[int(idx)]
            if full:
                content = body.replace("\r\n", "\n")
            else:
                content = body[:1000].replace("\n", " ") + ("..." if len(body) > 1000 else "")
            results.append((int(num), str(title), score, str(content)))
        return results

    def scores_for(self, query: str) -> List[Tuple[int, str, float]]:
        """
        Devuelve lista ordenada de (article_number, title, score(float)).
        Útil para debug/diagnóstico.
        """
        if not query or not query.strip():
            return []
        q_vec = self._vectorizer.transform([query])
        sims = linear_kernel(q_vec, self._tfidf).flatten()
        ranked_idx = sims.argsort()[::-1]
        return [(int(self.articles[i][0]), str(self.articles[i][1]), float(sims[i])) for i in ranked_idx]

    def article_count(self) -> int:
        return len(self.articles)