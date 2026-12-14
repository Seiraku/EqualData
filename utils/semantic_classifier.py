from typing import List, Tuple
from pathlib import Path
import unicodedata
import re
import numpy as np

# sentence-transformers se importará sólo cuando sea posible (evitar error en import global)
try:
    from sentence_transformers import SentenceTransformer
except Exception:
    SentenceTransformer = None

class SemanticClassifier:
    """
    Carga artículos (texto completo) y calcula embeddings con sentence-transformers.
    classify(query, threshold=0.6) devuelve artículos con similitud >= threshold.
    """
    def __init__(self, dudh_path: str = "data/DUDH.txt", model_name: str = "paraphrase-multilingual-MiniLM-L12-v2", device: str = "cpu"):
        self.path = Path(dudh_path)
        self.model_name = model_name
        self.device = device
        self.model = None
        self.articles = []
        self._emb = None
        self._load_articles()
        # No cargar el modelo automáticamente aquí; llamada explícita a .init_model() hará la carga.
    
    def _load_articles(self):
        if not self.path.exists():
            raise FileNotFoundError(self.path)
        raw = self.path.read_text(encoding="utf-8", errors="replace")
        raw = unicodedata.normalize("NFC", raw)
        pattern = re.compile(r"(?mi)^\s*Art(?:í|i)culo\s+(\d+)\b")
        matches = list(pattern.finditer(raw))
        if not matches:
            self.articles = [(0, "DUDH", raw.strip())]
        else:
            pieces = []
            for i, m in enumerate(matches):
                start = m.start()
                num = int(m.group(1))
                end = matches[i+1].start() if i+1 < len(matches) else len(raw)
                body = raw[start:end].strip()
                title = body.splitlines()[0].strip() if body.splitlines() else f"Artículo {num}"
                pieces.append((num, title, body))
            self.articles = pieces

    def init_model(self):
        """Cargar modelo (puede fallar en entornos sin torch compatible)."""
        if self.model is not None:
            return
        if SentenceTransformer is None:
            raise RuntimeError("sentence-transformers no está instalado o no puede importarse.")
        # Forzar device explícito (p. ej. 'cpu') para evitar movimientos problemáticos
        try:
            self.model = SentenceTransformer(self.model_name, device=self.device)
        except Exception as e:
            # no dejar traceback crudo en la UI; propagar para manejo por el caller
            raise RuntimeError(f"Error cargando SentenceTransformer en device={self.device}: {e}") from e
        # calcular embeddings (normalizados) — puede consumir RAM
        docs = [a[2] for a in self.articles]
        if docs:
            self._emb = self.model.encode(docs, convert_to_numpy=True, normalize_embeddings=True)
        else:
            self._emb = np.zeros((0,1), dtype=float)

    def classify(self, query: str, threshold: float = 0.60, top_k: int = 5) -> List[Tuple[int, str, float, str]]:
        if self.model is None or self._emb is None:
            raise RuntimeError("Modelo no inicializado. Llama a init_model() antes de classify().")
        q = unicodedata.normalize("NFC", str(query))
        q_emb = self.model.encode([q], convert_to_numpy=True, normalize_embeddings=True)[0]
        sims = np.dot(self._emb, q_emb)
        idxs = np.argsort(sims)[::-1]
        results = []
        for i in idxs[:top_k]:
            score = float(sims[i])
            if score >= threshold:
                num, title, body = self.articles[i]
                results.append((num, title, score, body))
        return results

    def scores_for(self, query: str, top_k: int = 10):
        if self.model is None or self._emb is None:
            raise RuntimeError("Modelo no inicializado. Llama a init_model() antes de scores_for().")
        q = unicodedata.normalize("NFC", str(query))
        q_emb = self.model.encode([q], convert_to_numpy=True, normalize_embeddings=True)[0]
        sims = np.dot(self._emb, q_emb)
        idxs = np.argsort(sims)[::-1][:top_k]
        return [(self.articles[i][0], self.articles[i][1], float(sims[i])) for i in idxs]