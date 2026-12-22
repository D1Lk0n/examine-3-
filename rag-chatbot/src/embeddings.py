from sentence_transformers import SentenceTransformer

class LocalEmbedder:
    # Мультимовна модель краще працює з українськими запитами
    def __init__(self, model_name: str = "intfloat/multilingual-e5-small"):
        self.model = SentenceTransformer(model_name)

    def embed(self, texts, is_query: bool = False):
        prefix = "query: " if is_query else "passage: "
        prefixed = [prefix + t for t in texts]
        return self.model.encode(prefixed, normalize_embeddings=True).tolist()
