"""Moteur de post-correction OCR pour HIPE-OCRepair-2026.

Une seule implémentation, trois façades : CLI, notebooks, scripts.
La normalisation et le calcul des scores passent toujours par le scorer
officiel (`normalize=True`), jamais par une fonction maison.
"""

from .evaluate import evaluate_all, score
from .methods import METHODS, Outcome, run_method
from .omniroute import OmniRouteClient, OmniRouteError
from .prompts import DEFAULT_PROMPT_VERSION, prompt_digest

__all__ = [
    "DEFAULT_PROMPT_VERSION",
    "METHODS",
    "OmniRouteClient",
    "OmniRouteError",
    "Outcome",
    "evaluate_all",
    "prompt_digest",
    "run_method",
    "score",
]
