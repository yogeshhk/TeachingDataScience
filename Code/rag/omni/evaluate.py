"""
Ragas evaluation of the Omni-RAG pipeline (faithfulness, answer relevancy, context precision).

Both the answering LLM and the judge LLM are the configured OpenAI-compatible server (LM Studio by default, see
agent.py). A small local model is a weak judge; for serious scores point LLM_BASE_URL and LLM_MODEL at a larger one.

    python evaluate.py      # needs a document ingested through app.py first
"""
from agent import make_llm

QUESTIONS = [
    "What is the total revenue in Q3 according to the table?",
    "List the safety protocols defined in the safety section.",
]
REFERENCES = [
    "The total revenue in Q3 was $1.5M.",
    "Wear helmets, safety goggles, and steel-toed boots.",
]


def build_samples(retriever, llm, questions=QUESTIONS, references=REFERENCES):
    """Run the pipeline and return Ragas samples (user_input, response, retrieved_contexts, reference)."""
    samples = []
    for query, reference in zip(questions, references):
        contexts = [doc.page_content for doc in retriever.invoke(query)]
        prompt = f"Context: {' '.join(contexts)}\n\nQuestion: {query}"
        samples.append({
            "user_input": query,
            "response": llm.invoke(prompt).content,
            "retrieved_contexts": contexts,
            "reference": reference,
        })
    return samples


def run_evaluation():
    from langchain_huggingface import HuggingFaceEmbeddings
    from ragas import EvaluationDataset, evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import answer_relevancy, context_precision, faithfulness

    from backend import OmniIngestor

    llm = make_llm()
    samples = build_samples(OmniIngestor().get_retriever(), llm)
    results = evaluate(
        dataset=EvaluationDataset.from_list(samples),
        metrics=[faithfulness, answer_relevancy, context_precision],
        llm=LangchainLLMWrapper(llm),
        embeddings=LangchainEmbeddingsWrapper(HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")),
    )
    print("\n--- Evaluation Results ---")
    print(results)
    return results


if __name__ == "__main__":
    run_evaluation()
