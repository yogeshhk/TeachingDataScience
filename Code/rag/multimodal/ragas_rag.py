"""
RAG evaluation with Ragas.

Loads the question and answer pairs in data/testsuite.csv, runs the LangChain RAG in langchain_rag.py on each question
and scores the answers with faithfulness, answer relevancy, context recall and context precision.

The judge LLM is the same OpenAI-compatible server as the RAG (LM Studio by default, see llm_config.py). A small local
model is a weak judge; point LLM_BASE_URL and LLM_MODEL at a larger model for meaningful scores.

    python ragas_rag.py
"""
import logging
from pathlib import Path
from typing import List, Tuple

import pandas as pd

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

HERE = Path(__file__).resolve().parent
BENCHMARK_FILE = HERE / "data" / "testsuite.csv"
DOCUMENT_PATH = HERE / "data" / "SampleReport.pdf"


def get_rag_response_and_context(rag_pipeline, question: str) -> Tuple[str, List[str]]:
    """Return (answer, retrieved contexts) for one question; a placeholder pair if the pipeline fails."""
    try:
        retrieved_docs = rag_pipeline.rag_system.retriever.invoke(question)
        contexts = [doc.page_content for doc in retrieved_docs]
        return rag_pipeline.query_document(question), contexts
    except Exception as e:
        logger.error(f"Error during RAG execution for question '{question}': {e}")
        return "RAG system execution failed.", ["No context: execution failed."]


def build_samples(df: pd.DataFrame, answer_fn) -> List[dict]:
    """Turn the benchmark rows into Ragas samples. `answer_fn(question)` returns (answer, contexts)."""
    samples = []
    for question, reference in zip(df["Question"], df["Answer"]):
        answer, contexts = answer_fn(question)
        samples.append({"user_input": question, "response": answer,
                        "retrieved_contexts": contexts, "reference": reference})
    return samples


def run_ragas_evaluation():
    from langchain_huggingface import HuggingFaceEmbeddings
    from ragas import EvaluationDataset, evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import answer_relevancy, context_precision, context_recall, faithfulness

    from langchain_rag import CHUNKS_CACHE_PATH, RAGPipeline
    from llm_config import make_chat_llm

    df = pd.read_csv(BENCHMARK_FILE)
    logger.info(f"Loaded {len(df)} questions from {BENCHMARK_FILE.name}.")

    pipeline = RAGPipeline()
    if not (DOCUMENT_PATH.exists() or CHUNKS_CACHE_PATH.exists()):
        logger.error(f"Cannot run RAG: {DOCUMENT_PATH} and the chunk cache are both missing.")
        return None
    pipeline.process_document(str(DOCUMENT_PATH))

    samples = build_samples(df, lambda q: get_rag_response_and_context(pipeline, q))
    result = evaluate(
        dataset=EvaluationDataset.from_list(samples),
        metrics=[faithfulness, answer_relevancy, context_recall, context_precision],
        llm=LangchainLLMWrapper(make_chat_llm(temperature=0, max_tokens=2000)),
        embeddings=LangchainEmbeddingsWrapper(HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")),
        raise_exceptions=False,
    )
    print("\n" + "=" * 50)
    print("RAGAS EVALUATION RESULTS")
    print("=" * 50)
    print(result)
    out = HERE / "ragas_evaluation_details.csv"
    result.to_pandas().to_csv(out, index=False)
    print(f"Detailed results per question saved to {out.name}")
    return result


if __name__ == "__main__":
    run_ragas_evaluation()
