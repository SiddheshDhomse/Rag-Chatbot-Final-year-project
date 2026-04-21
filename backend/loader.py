import pandas as pd
import fitz  # PyMuPDF
from docx import Document
import os

class DocumentLoader:
    def __init__(self):
        pass

    # ---------------- PDF LOADER ----------------
    def load_pdf(self, file_path):
        documents = []

        doc = fitz.open(file_path)
        for page_num, page in enumerate(doc):
            text = page.get_text()
            if text.strip():
                documents.append({
                    "text": text,
                    "metadata": {
                        "source": os.path.basename(file_path),
                        "type": "pdf",
                        "page": page_num + 1
                    }
                })

        return documents

    # ---------------- DOCX LOADER ----------------
    def load_docx(self, file_path):
        documents = []

        doc = Document(file_path)
        full_text = []

        for para in doc.paragraphs:
            if para.text.strip():
                full_text.append(para.text)

        text = "\n".join(full_text)

        if text:
            documents.append({
                "text": text,
                "metadata": {
                    "source": os.path.basename(file_path),
                    "type": "docx"
                }
            })

        return documents

    # ---------------- EXCEL LOADER ----------------
    def load_excel(self, file_path):
        documents = []

        df = pd.read_excel(file_path)

        # Clean data
        df = df.dropna(how="all")
        df.columns = df.columns.astype(str).str.strip()

        # Add dataset context
        context = f"This dataset contains columns: {', '.join(df.columns)}."
        documents.append({
            "text": context,
            "metadata": {
                "source": os.path.basename(file_path),
                "type": "excel",
                "row": "context"
            }
        })

        # Convert rows to text
        for i, row in df.iterrows():
            text_parts = []

            for col in df.columns:
                value = row[col]
                if pd.notna(value):
                    text_parts.append(f"{col} is {value}")

            row_text = ", ".join(text_parts) + "."

            documents.append({
                "text": row_text,
                "metadata": {
                    "source": os.path.basename(file_path),
                    "type": "excel",
                    "row": int(i)
                }
            })

        return documents

    # ---------------- MAIN ROUTER ----------------
    def load_document(self, file_path):
        ext = file_path.split(".")[-1].lower()

        if ext == "pdf":
            return self.load_pdf(file_path)
        if ext == "docx":
            return self.load_docx(file_path)
        if ext in ["xlsx", "xls"]:
            return self.load_excel(file_path)

        raise ValueError(f"Unsupported file type: {ext}")
