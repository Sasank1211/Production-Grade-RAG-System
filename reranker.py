from sentence_transformers import CrossEncoder

def rerank_documents(question,documents):
    # Load cross encoder
    reranker=CrossEncoder(
        "cross-encoder/ms-marco-MiniLM-L-6-v2"
    )

    # create question-document pairs
    pairs=[
        (question, doc.page_content)
        for doc in documents
    ]

    # Calculate relevance scores
    scores = reranker.predict(pairs)

    # sort documents by scores
    ranked_documents = sorted(
        zip(documents, scores),
        key=lambda x: x[1],
        reverse=True
    )

    # select top 3 documents
    top_documents = [doc for doc, score in ranked_documents[:3]]

    print("\nReranked Documents:")

    for doc, score in ranked_documents[:3]:
        print(f"\nScore: {float(score):.4f}")
        print(doc.page_content[:150])

    return top_documents    