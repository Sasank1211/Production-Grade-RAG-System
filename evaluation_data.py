import json
from hybrid_retriever import hybrid_search
from reranker import rerank_documents
from generator import generate_answer

def create_evaluation_data(chunks):

    with open(
        "evaluation_data.json", 
        "r", 
        encoding="utf-8"
    ) as file:
        test_data = json.load(file)

    questions = []
    answers = []
    contexts = []
    ground_truths = []

    for item in test_data:
        question = item["question"]

        # hybrid retrievel
        documents=hybrid_search(
            question,
            chunks
        )

        #reranking
        documents=rerank_documents(
            question,
            documents

        )

        # Genarate answer
        answer = generate_answer(
            question,
            documents
        )

        # collect results
        questions.append(question)
        answers.append(answer)

        contexts.append([
            doc.page_content
            for doc in documents
        ])

        ground_truths.append([
            item["ground_truth"]
        ])

        return{
            "question":questions,
            "answer":answers,
            "contexts":contexts,
            "ground_truth":ground_truths
        }

