"""Public API for portable language-model tree construction."""

from .api import TreeLimitError, TreeResult, build_tree
from .backends import DemoBackend, HuggingFaceBackend, TokenBackend
from .config import TreeConfig

__version__ = "0.1.0"
__all__ = ["build_tree", "TreeConfig", "TreeResult", "TreeLimitError",
           "TokenBackend", "DemoBackend", "HuggingFaceBackend"]
