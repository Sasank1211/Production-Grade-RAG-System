from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader

def load_documents(data_path):
    documents = []
    for pdf_file in Path(data_path).glob("*.pdf"):
        loader = PyPDFLoader(str(pdf_file))
        docs = loader.load()

        for doc in docs:
            doc.metadata["source"] = str(pdf_file)

        documents.extend(docs)
    return documents    


