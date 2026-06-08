from abc import ABC, abstractmethod
from typing import Any


class BaseMaskPolicy(ABC):
    """
    Abstract interface for mask policies. Adheres to LSP (Liskov Substitution),
    ensuring any policy can be injected into the planning loop.
    """

    @abstractmethod
    def predict_mask(self, state_dict: dict[str, Any]) -> list[int]:
        """
        Predicts the 4-bit binary context mask list (e.g. [1, 0, 1, 1]) for a state.
        """
        pass
