"""gtseg : segmentation d'images par équilibre de Nash d'un jeu entre pixels."""

from .game import PixelLabelingGame
from .dynamics import best_response_dynamics, replicator_dynamics
from .segment import METHODS, segment
from .metrics import scores

__all__ = ["PixelLabelingGame", "best_response_dynamics", "replicator_dynamics",
           "segment", "scores", "METHODS"]
__version__ = "1.0.0"
