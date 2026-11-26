from vector_store import vector_store
def create_retriever(vector_store):

    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={
            "k": 5
        }
    )

    return retriever

retriever = create_retriever(vector_store)

query = "What is the leave policy?"

results = retriever.invoke(query)

for result in results:

    print(result.page_content[:500])
    print(result.metadata)
    print("-" * 50)