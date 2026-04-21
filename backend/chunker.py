class TextChunker:
    def __init__(self, chunk_size=500, overlap=100):
        if overlap >= chunk_size:
            raise ValueError("overlap must be smaller than chunk_size")

        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk_text(self, text):
        chunks = []
        start = 0
        text_length = len(text)

        while start < text_length:
            end = start + self.chunk_size
            chunk = text[start:end]
            chunks.append(chunk)

            start += self.chunk_size - self.overlap

        return chunks

    def chunk_documents(self, documents):
        """
        Input: list of {text, metadata}
        Output: list of chunked {text, metadata}
        """
        chunked_docs = []

        for doc in documents:
            text = doc["text"]
            metadata = doc["metadata"]

            chunks = self.chunk_text(text)

            for i, chunk in enumerate(chunks):
                chunked_docs.append({
                    "text": chunk,
                    "metadata": {
                        **metadata,
                        "chunk_id": i
                    }
                })

        return chunked_docs

