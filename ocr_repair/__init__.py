"""Moteur de post-correction OCR pour HIPE-OCRepair-2026.

Une seule implémentation, trois façades : CLI, notebooks, scripts.
La normalisation et le calcul des scores passent toujours par le scorer
officiel (`normalize=True`), jamais par une fonction maison.
"""

from .approaches import approach_report, approach_runs
from .evaluate import evaluate_all, score
from .methods import METHODS, Outcome, run_method
from .endpoint_openai import OpenAIEndpointClient, OpenAIEndpointError
from .prompts import DEFAULT_PROMPT_VERSION, covers, prompt_digest, strategy, versions

__all__ = [
    "DEFAULT_PROMPT_VERSION",
    "METHODS",
    "OpenAIEndpointClient",
    "OpenAIEndpointError",
    "Outcome",
    "approach_report",
    "approach_runs",
    "covers",
    "evaluate_all",
    "prompt_digest",
    "run_method",
    "score",
    "strategy",
    "versions",
]
