from src.ingestion import load_documents
from src.chunking import create_chunks
documents = load_documents("data/raw")
chunks = create_chunks(documents)

print("Number of chunks:", len(chunks))
