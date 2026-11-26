from langchain_community.retrievers import BM25Retriever
from vector_store import vector_store

def reciprocal_rank_fusion(
    vector_docs,
    bm25_docs,
    k=60
):
    scores = {}
    documents = {}
    for result_list in [vector_docs, bm25_docs]:
        # avoid duplicates by using a set to track seen documents
        seen_in_list = set()
        for rank, doc in enumerate(result_list):

            # normalize content
            key = " ".join(doc.page_content.split()).strip()
            if not key or key in seen_in_list:
                continue

            seen_in_list.add(key)
            
            # calculate RRF Score
            scores[key] = scores.get(key, 0) + (
                1 / (rank + 1)
            )

            documents[key] = doc

    ranked_keys = sorted(
        scores,
        key=scores.get,
        reverse=True
    )        

    return [documents[key] for key in ranked_keys]

def hybrid_search(question, chunks):

    # vector search 
    vectorstore = vector_store()

    vector_docs = vectorstore.similarity_search(
        question,
        k=5
    )

    # key word search 
    bm25 = BM25Retriever(
        chunks,
        k=5
    )

    bm25_docs = bm25.invoke(question)

    print("\nVector Search Results:")
    for doc in vector_docs:
        print(doc.page_content[:100])

    print("\nBM25 Search Results:")
    for doc in bm25_docs:
        print(doc.page_content[:100])

    # Hybrid fusion
    hybrid_docs = reciprocal_rank_fusion(
        vector_docs,
        bm25_docs
    )

    print("\nHybrid Search Results:")
    for i, doc in enumerate(hybrid_docs, 1):
        print(f"\nDocument {i}:")
        print(doc.page_content[:150])

    return hybrid_docs[:5]
