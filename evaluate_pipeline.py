import argparse
import logging
import os
import json
from dotenv import load_dotenv

from pipeline.retriever import Retriever
from evaluation.evaluator import Evaluator

import google.generativeai as genai

# Load environment variables
load_dotenv()

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def generate_answer(query: str, contexts: list[str], model_name: str = "gemini-1.5-flash") -> str:
    """Generates an answer using Gemini given the query and retrieved contexts."""
    context_str = "\n\n".join(contexts)
    prompt = f"""Use the following pieces of retrieved context to answer the question.
If you don't know the answer, just say that you don't know.

Context:
{context_str}

Question: {query}
Answer:"""

    try:
        model = genai.GenerativeModel(model_name)
        response = model.generate_content(prompt)
        return response.text
    except Exception as e:
        logger.error(f"Error generating answer: {e}")
        return "Failed to generate answer."

def main():
    parser = argparse.ArgumentParser(description="Evaluate the RAG pipeline.")
    parser.add_argument("--query", type=str, default="What is the main topic of the documents?", help="Test query for evaluation.")
    parser.add_argument("--ground-truth", type=str, default="The documents discuss various topics.", help="Ground truth answer for the query.")
    args = parser.parse_args()

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        logger.error("GEMINI_API_KEY environment variable is required.")
        return

    genai.configure(api_key=api_key)

    try:
        from pipeline.embedder import Embedder
        embedder = Embedder()
        retriever = Retriever()
        evaluator = Evaluator()

        query = args.query
        query_embedding = embedder.embed_query(query)

        results = {}

        for strategy in ["fixed", "semantic"]:
            logger.info(f"Evaluating strategy: {strategy}")

            # 1. Retrieve
            top_chunks = retriever.retrieve(query_embedding, strategy=strategy, top_k=3)
            contexts = [chunk["content"] for chunk in top_chunks]

            if not contexts:
                logger.warning(f"No contexts retrieved for strategy {strategy}. Skipping evaluation.")
                continue

            # 2. Generate
            answer = generate_answer(query, contexts)
            logger.info(f"Generated answer: {answer[:100]}...")

            # 3. Evaluate
            eval_data = [{
                "question": query,
                "answer": answer,
                "contexts": contexts,
                "ground_truth": args.ground_truth
            }]

            metrics = evaluator.evaluate(eval_data)

            results[strategy] = {
                "context_recall": metrics.get("context_recall", 0.0),
                "faithfulness": metrics.get("faithfulness", 0.0),
                "sample_q": query,
                "sample_a": answer,
                "sample_c": contexts
            }

        if results:
            with open("eval_results.json", "w") as f:
                json.dump(results, f, indent=4)
            logger.info("Saved evaluation results to eval_results.json.")

    except Exception as e:
        logger.error(f"Evaluation pipeline failed: {e}")

if __name__ == "__main__":
    main()
