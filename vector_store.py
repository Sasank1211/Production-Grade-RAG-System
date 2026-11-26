from langchain_chroma import Chroma
from embeddings import create_embeddings
from ingestion import load_documents
from chunking import create_chunks

def create_vector_store(chunks):

    embeddings = create_embeddings()
    

    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory="chroma_db",
        collection_name="company_documents"
    )

    return vector_store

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