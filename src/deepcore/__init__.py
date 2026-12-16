"""DeepCore: a small, correctness-first neural network graph compiler."""

from .builder import GraphBuilder
from .compiler import compile_graph
from .ir import DType, Graph, GraphValidationError, Node, Op, TensorType

__all__ = [
    "DType",
    "Graph",
    "GraphBuilder",
    "GraphValidationError",
    "Node",
    "Op",
    "TensorType",
    "compile_graph",
]

__version__ = "0.1.0"
