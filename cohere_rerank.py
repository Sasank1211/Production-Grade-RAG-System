import os
import cohere
from dotenv import load_dotenv

load_dotenv()

co = cohere.ClientV2(
    api_key=os.getenv("COHERE_API_KEY")
)

def cohere_rerank(question, documents):
    # Prepare the input for the reranker
    texts = [
        doc.page_content
        for doc in documents
    ]

    # Call the Cohere Rerank API
    response = co.rerank(
        query=question,
        model="rerank-v5.0-fast",
        documents=texts,
        top_n=3
    )

    ranked_documents = []

    for result in response.results:

        doc = documents[result.index]
        ranked_documents.append(doc)

    print("Relevance Score:",result.relevance_score)

    return ranked_documents    
    

