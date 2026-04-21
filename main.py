from backend.rag_pipeline import RAGPipeline


def main():
    file_path = "C:/Users/User/Downloads/Siddhesh_Dhomse_Resume icertis final.docx"
    query = "What projects has Siddhesh worked on?"

    rag = RAGPipeline(model_name="llama3.1:8b", retrieval_k=3)
    rag.vectordb.reset_collection()
    rag.ingest_document(file_path)

    result = rag.query(query, k=3)

    print("\nAnswer:\n")
    print(result["answer"])

    print("\nSources:\n")
    for src in result["sources"]:
        print(src["metadata"])
        print()


if __name__ == "__main__":
    main()
