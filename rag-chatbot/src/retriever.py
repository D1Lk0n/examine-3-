import re
import chromadb


class ChromaRetriever:
    def __init__(self, persist_dir: str, collection_name: str, embedder):
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.collection = self.client.get_or_create_collection(name=collection_name)
        self.embedder = embedder

    def index_chunks(self, chunks):
        # Берем только карточки игр (начинаются с "## ")
        game_chunks = [c for c in chunks if c["text"].lstrip().startswith("## ")]
        if not game_chunks:
            game_chunks = chunks

        existing = self.collection.count()
        if existing > 0:
            ids = self.collection.get()["ids"]
            if ids:
                self.collection.delete(ids=ids)

        self.collection.add(
            ids=[c["id"] for c in game_chunks],
            documents=[c["text"] for c in game_chunks],
            metadatas=[{"source": c["source"]} for c in game_chunks],
            embeddings=self.embedder.embed([c["text"] for c in game_chunks], is_query=False),
        )

    @staticmethod
    def _detect_difficulty(q: str):
        if re.search(r"(висок\w*|складн\w*|хардкор\w*|гік\w*|важк\w*|не\s+новач\w*)", q):
            return "висока"
        if re.search(r"(середн\w*|мідл\w*)", q):
            return "середня"
        if re.search(r"(низьк\w*|легк\w*|новач\w*|прост\w*|вечірк\w*)", q):
            return "низька"
        return None

    @staticmethod
    def _detect_players(q: str):
        word_map = {
            "один": 1, "одна": 1, "соло": 1,
            "удвох": 2, "вдвох": 2, "двоє": 2, "два": 2,
            "втрьох": 3, "троє": 3, "три": 3,
            "учотирьох": 4, "четверо": 4, "чотири": 4,
            "п'ятеро": 5, "пять": 5, "п'ять": 5,
        }
        for k, v in word_map.items():
            if re.search(rf"\b{k}\b", q):
                return v
        m = re.search(r"\b([1-8])\s*(?:грав\w*|чол\w*|люд\w*)?", q)
        return int(m.group(1)) if m else None

    @staticmethod
    def _matches_players(text: str, players: int) -> bool:
        m = re.search(r"Гравці:\s*(\d+)[–-](\d+)", text)
        if not m:
            return False
        return int(m.group(1)) <= players <= int(m.group(2))

    @staticmethod
    def _keyword_score(text: str, q: str) -> int:
        tokens = [t for t in re.findall(r"[a-zа-яіїєґ0-9]+", q.lower()) if len(t) >= 3]
        low = text.lower()
        return sum(1 for t in tokens if t in low)

    def retrieve(self, query: str, top_k: int = 3):
        q = query.strip().lower()
        all_items = self.collection.get(include=["documents", "metadatas"])
        docs = all_items.get("documents", [])
        metas = all_items.get("metadatas", [])
        candidates = [
            {"text": d, "source": (m or {}).get("source", "board_games.md")}
            for d, m in zip(docs, metas)
            if d and d.lstrip().startswith("## ")
        ]

        diff = self._detect_difficulty(q)
        players = self._detect_players(q)

        # 1. Жёсткий приоритет по ключам (сложность + игроки)
        pool = candidates
        if diff:
            diff_pool = [c for c in pool if f"складність: {diff}" in c["text"].lower()]
            if diff_pool:
                pool = diff_pool
        if players is not None:
            player_pool = [c for c in pool if self._matches_players(c["text"], players)]
            if player_pool:
                pool = player_pool

        # 2. Ранжируем по совпадению ключей
        scored = sorted(
            pool,
            key=lambda c: self._keyword_score(c["text"], q),
            reverse=True,
        )

        # Если искали конкретную сложность или число игроков — возвращаем строго из отфильтрованного пула
        if diff or players is not None:
            return scored[:top_k]

        # 3. Иначе — векторный поиск ChromaDB
        q_emb = self.embedder.embed([query], is_query=True)
        res = self.collection.query(query_embeddings=q_emb, n_results=top_k)
        q_docs = res.get("documents", [[]])[0]
        q_metas = res.get("metadatas", [[]])[0]
        return [
            {"text": d, "source": (m or {}).get("source", "board_games.md")}
            for d, m in zip(q_docs, q_metas)
            if d and d.lstrip().startswith("## ")
        ]
