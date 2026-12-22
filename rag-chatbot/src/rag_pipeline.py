from pathlib import Path
import re
import uuid

from src.llm import generate_answer
from src.retriever import ChromaRetriever


class DummyEmbedder:
    def embed(self, texts, is_query=False):
        # Запасной эмбеддер, если используется только keyword/metadata поиск
        return [[0.0] * 8 for _ in texts]


def _load_embedder():
    for module_name, attr_name in [
        ("src.embedder", "Embedder"),
        ("src.embeddings", "TextEmbedder"),
        ("src.embeddings", "Embedder"),
    ]:
        try:
            mod = __import__(module_name, fromlist=[attr_name])
            cls = getattr(mod, attr_name, None)
            if cls is not None:
                return cls()
        except Exception:
            continue
    try:
        from sentence_transformers import SentenceTransformer

        class STEmbedder:
            def __init__(self):
                self.model = SentenceTransformer("intfloat/multilingual-e5-small")

            def embed(self, texts, is_query=False):
                prefix = "query: " if is_query else "passage: "
                prepared = [f"{prefix}{t}" for t in texts]
                vecs = self.model.encode(prepared, normalize_embeddings=True)
                return vecs.tolist()

        return STEmbedder()
    except Exception:
        return DummyEmbedder()


def _parse_chunks(md_path: Path):
    if not md_path.exists():
        return []
    raw = md_path.read_text(encoding="utf-8")
    parts = re.split(r"(?=^##\s+)", raw, flags=re.MULTILINE)
    chunks = []
    for i, part in enumerate(parts):
        text = part.strip()
        if not text.startswith("## "):
            continue
        chunks.append({
            "id": f"game_{i}",
            "text": text,
            "source": md_path.name,
        })
    return chunks


class RAGPipeline:
    def __init__(self, persist_dir: str | None = None, collection_name: str = "board_games"):
        base_dir = Path(__file__).resolve().parent.parent
        md_path = base_dir / "data" / "raw" / "board_games.md"
        db_path = Path(persist_dir) if persist_dir else (base_dir / "vectorstore" / f"chroma_db_{uuid.uuid4().hex[:6]}")
        db_path.mkdir(parents=True, exist_ok=True)

        self.embedder = _load_embedder()
        self.retriever = ChromaRetriever(
            persist_dir=str(db_path),
            collection_name=collection_name,
            embedder=self.embedder,
        )
        chunks = _parse_chunks(md_path)
        if chunks:
            self.retriever.index_chunks(chunks)

    def ask(self, query: str, top_k: int = 3):
        contexts = self.retriever.retrieve(query, top_k=top_k)
        answer = generate_answer(query, contexts)
        return answer, contexts
