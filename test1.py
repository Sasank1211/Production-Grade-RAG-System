from vector_store import create_vector_store
from ingestion import load_documents
from chunking import create_chunks
documents = load_documents("data/raw")
chunks = create_chunks(documents)

vector_store = create_vector_store(chunks)

query = "What is the leave policy?"

results = vector_store.similarity_search(
    query,
    k=5
)

for i, result in enumerate(results, start=1):

    print(f"\n--- Result {i} ---")

    print("Source:", result.metadata.get("source"))
    print("Page:", result.metadata.get("page"))

    print(result.page_content[:500])