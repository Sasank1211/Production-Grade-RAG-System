from datasets import Dataset, load_dataset
from deepeval import evaluate
from deepeval.metrics import FaithfulnessMetric
from deepeval.test_case import LLMTestCase


from deepeval.metrics import (
    FaithfulnessMetric,
    AnswerRelevancyMetric,
)

from evaluation_data import create_evaluation_data

def evaluate_rag(chunks):

    # genarate evaluation dataset
    data = create_evaluation_data(chunks)

    dataset = Dataset.from_dict(data)

    # Evaluate RAg
    results=evaluate(
        dataset,
        metrics=[
            FaithfulnessMetric(threshold=0.5),
            AnswerRelevancyMetric(),
        ]
    )
    print("\nRAG Evaluation Results:")
    print(results)

    #save results
    results_df = results.to_pandas()
    results_df.to_csv("rag_evaluation_results.csv", index=False)

    print("\nEvaluation results saved")

    return results