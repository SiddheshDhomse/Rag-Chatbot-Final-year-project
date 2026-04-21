from sentence_transformers import SentenceTransformer


class Embedder:
    def __init__(self, model_name="sentence-transformers/all-MiniLM-L6-v2"):
        """
        model_name: sentence-transformers embedding model loaded from local cache
        """
        try:
            self.model = SentenceTransformer(model_name, local_files_only=True)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load embedding model '{model_name}' from local cache. "
                "Make sure the MiniLM model is already downloaded locally. "
                f"Original error: {exc}"
            ) from exc

    def embed_text(self, text):
        """
        Embed a single text string.
        """
        return self.model.encode(text).tolist()

    def embed_documents(self, documents):
        """
        Input: list of {text, metadata}
        Output: list of embeddings + original documents
        """
        texts = [doc["text"] for doc in documents]
        embeddings = self.model.encode(texts)

        embedded_docs = []

        for doc, emb in zip(documents, embeddings):
            embedded_docs.append({
                "text": doc["text"],
                "embedding": emb.tolist(),
                "metadata": doc["metadata"]
            })

        return embedded_docs
