import uuid
import re
from difflib import SequenceMatcher

import chromadb


class VectorDB:
    def __init__(self, persist_directory="./chroma_db"):
        """
        Initialize ChromaDB with persistence.
        """
        self.client = chromadb.PersistentClient(path=persist_directory)
        self.collection = self.client.get_or_create_collection(name="documents")

    def add_documents(self, embedded_docs):
        """
        Store embedded documents in ChromaDB.
        """
        ids = []
        documents = []
        embeddings = []
        metadatas = []

        for doc in embedded_docs:
            ids.append(str(uuid.uuid4()))
            documents.append(doc["text"])
            embeddings.append(doc["embedding"])
            metadatas.append(doc["metadata"])

        self.collection.add(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas
        )

        print(f"Stored {len(ids)} documents in ChromaDB")

    def similarity_search(self, query_embedding, k=3):
        """
        Retrieve top-k similar documents.
        """
        fetch_k = max(k * 2, k)
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=fetch_k
        )

        retrieved_docs = []
        candidate_docs = []

        for i in range(len(results["documents"][0])):
            candidate_docs.append({
                "text": results["documents"][0][i],
                "metadata": results["metadatas"][0][i],
                "distance": results["distances"][0][i]
            })

        for doc in candidate_docs:
            if self._is_duplicate_chunk(doc["text"], retrieved_docs):
                continue

            retrieved_docs.append(doc)
            if len(retrieved_docs) >= k:
                break

        return retrieved_docs

    def _normalize_text(self, text):
        normalized = re.sub(r"\s+", " ", text.strip().lower())
        return normalized

    def _is_duplicate_chunk(self, text, existing_docs):
        normalized_text = self._normalize_text(text)
        prefix_text = normalized_text[:200]

        for existing_doc in existing_docs:
            existing_normalized = self._normalize_text(existing_doc["text"])
            existing_prefix = existing_normalized[:200]

            if normalized_text == existing_normalized:
                return True
            if prefix_text and prefix_text == existing_prefix:
                return True

            similarity = SequenceMatcher(None, normalized_text, existing_normalized).ratio()
            if similarity >= 0.9:
                return True

        return False

    def reset_collection(self):
        self.client.delete_collection("documents")
        self.collection = self.client.get_or_create_collection(name="documents")
