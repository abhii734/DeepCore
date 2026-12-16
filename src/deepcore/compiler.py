"""Public compilation entry point with optional backends."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Protocol

from .ir import Graph
from .memory import MemoryPlan
from .passes import optimize_graph


class Backend(Protocol):
    graph: Graph
    memory_plan: MemoryPlan

    def run(self, inputs: Mapping[str, Any]) -> dict[str, Any]: ...


def compile_graph(
    graph: Graph,
    backend: str = "numpy",
    optimize: bool = True,
    *,
    matmul_mode: str = "cublas",
) -> Backend:
    """Validate, optimize, and bind a graph to an execution backend."""

    selected = backend.lower()
    executable_graph = optimize_graph(graph) if optimize else graph
    if selected == "numpy":
        from .backends.numpy import NumPyBackend

        return NumPyBackend(executable_graph)
    if selected == "cuda":
        from .backends.cuda import CudaBackend

        return CudaBackend(executable_graph, matmul_mode=matmul_mode)
    raise ValueError(f"Unknown backend {backend!r}; choose 'numpy' or 'cuda'")
