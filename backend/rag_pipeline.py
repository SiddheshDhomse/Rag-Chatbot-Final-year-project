from backend.chunker import TextChunker
from backend.embedder import Embedder
from backend.loader import DocumentLoader
from backend.vectordb import VectorDB

import ollama


class RAGPipeline:
    def __init__(
        self,
        vectordb=None,
        embedder=None,
        chunker=None,
        loader=None,
        model_name="llama3.1:8b",
        retrieval_k=3,
        max_context_chars=2200
    ):
        self.loader = loader or DocumentLoader()
        self.chunker = chunker or TextChunker()
        self.embedder = embedder or Embedder()
        self.vectordb = vectordb or VectorDB()
        self.model_name = model_name
        self.retrieval_k = retrieval_k
        self.max_context_chars = max_context_chars

    def ingest_document(self, file_path):
        """
        Load a file, split it into chunks, embed the chunks, and store them.
        """
        documents = self.loader.load_document(file_path)
        chunked_documents = self.chunker.chunk_documents(documents)
        embedded_documents = self.embedder.embed_documents(chunked_documents)
        self.vectordb.add_documents(embedded_documents)
        return embedded_documents

    def retrieve(self, query, k=None):
        """
        Retrieve the top-k most similar chunks for a query.
        """
        k = k or self.retrieval_k
        query_embedding = self.embedder.embed_text(query)
        return self.vectordb.similarity_search(query_embedding, k=k)

    def generate_answer(self, query, retrieved_docs, model=None):
        """
        Generate an answer from the retrieved context using Ollama.
        """
        if not retrieved_docs:
            return "I don't know"

        model = model or self.model_name
        context = self._build_context(retrieved_docs)
        prompt = self._build_prompt(query, context)

        try:
            response = ollama.chat(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                options={
                    "temperature": 0.2,
                    "num_predict": 320
                }
            )
        except Exception as exc:
            raise RuntimeError(
                f"Ollama request failed for model '{model}'. "
                f"Make sure the model is installed and Ollama is running. Original error: {exc}"
            ) from exc

        return self._clean_answer(response["message"]["content"])

    def query(self, query, k=None, model=None):
        """
        Retrieve relevant chunks and generate a final answer.
        """
        retrieved_docs = self.retrieve(query, k=k)
        answer = self.generate_answer(query, retrieved_docs, model=model)
        return {
            "answer": answer,
            "sources": retrieved_docs
        }

    def _build_context(self, retrieved_docs):
        context_parts = []
        total_chars = 0

        for index, doc in enumerate(retrieved_docs, start=1):
            chunk_text = doc["text"].strip()
            if not chunk_text:
                continue

            entry = f"Chunk {index}:\n{chunk_text}"
            entry_length = len(entry) + 2

            if total_chars + entry_length > self.max_context_chars:
                remaining_chars = self.max_context_chars - total_chars
                if remaining_chars > 50:
                    available = max(0, remaining_chars - len(f"Chunk {index}:\n") - 3)
                    trimmed_text = chunk_text[:available].rstrip()
                    if trimmed_text:
                        context_parts.append(f"Chunk {index}:\n{trimmed_text}...")
                break

            context_parts.append(entry)
            total_chars += entry_length

        return "\n\n".join(context_parts)

    def _build_prompt(self, query, context):
        return (
            "ROLE\n"
            "You are a precise and helpful question-answering assistant for a retrieval-augmented system.\n\n"
            "RULES\n"
            "- Answer ONLY using the information provided in CONTEXT.\n"
            "- Do NOT mention the words context or sources.\n"
            "- Do NOT repeat text or ideas.\n"
            "- Keep the answer clear, meaningful, and well-formatted.\n"
            "- Give a slightly fuller answer when the information is available, not just a one-line reply.\n"
            "- Use short paragraphs for direct answers.\n"
            "- Use bullet points ONLY if listing items, names, projects, skills, achievements, or multiple details.\n"
            "- If useful, start with a short lead sentence and then present the key points.\n"
            "- If the answer is not found, say exactly: I don't know\n\n"
            "CONTEXT\n"
            f"{context}\n\n"
            "QUESTION\n"
            f"{query}\n\n"
            "ANSWER\n"
        )

    def _clean_answer(self, answer):
        cleaned_lines = [line.strip() for line in answer.strip().splitlines() if line.strip()]
        cleaned = "\n".join(cleaned_lines)

        if not cleaned:
            return "I don't know"

        cleaned = cleaned.replace("* ", "- ")

        disallowed_phrases = [
            "based on the provided context",
            "based on the context",
            "from the provided context",
            "according to the context",
            "according to the provided context",
            "here is the answer",
            "here's the answer",
        ]
        for phrase in disallowed_phrases:
            cleaned = cleaned.replace(phrase, "")
            cleaned = cleaned.replace(phrase.capitalize(), "")

        normalized_lines = []
        for line in cleaned.splitlines():
            compact_line = " ".join(line.split())
            if not compact_line:
                continue
            if compact_line.startswith("- "):
                normalized_lines.append(compact_line)
            elif compact_line.endswith(":") and len(compact_line.split()) <= 6:
                normalized_lines.append(compact_line)
            else:
                normalized_lines.append(compact_line.strip(" -"))

        cleaned = "\n".join(normalized_lines).strip()

        if not cleaned:
            return "I don't know"

        if "I don't know" in cleaned and cleaned.lower() != "i don't know":
            cleaned = cleaned.replace("(I don't know)", "").replace("I don't know", "").strip(" -\n")

        if cleaned.lower() == "i don't know":
            return "I don't know"

        return cleaned
