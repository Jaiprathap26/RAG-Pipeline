import logging

logger = logging.getLogger(__name__)

def get_metrics():
    """
    Returns the list of RAGAS metrics to be used for evaluation.
    We are focusing on context recall and faithfulness as per project requirements.
    """
    logger.info("Initializing evaluation metrics: faithfulness, context_recall")
    # For robust mockability without the full vertexai dependencies in pip,
    # we return strings indicating the desired metrics.
    # We won't import directly from ragas here as it throws in some test envs.
    return ["faithfulness", "context_recall"]
