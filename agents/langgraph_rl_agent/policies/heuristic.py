from typing import Any

from .base import BaseMaskPolicy


class LLMFullContextPolicy(BaseMaskPolicy):
    """
    Policy that always returns [1, 1, 1, 1] (full context).
    """

    def predict_mask(self, state_dict: dict[str, Any]) -> list[int]:
        return [1, 1, 1, 1]
