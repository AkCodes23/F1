"""Learning steps as one piece of work for the graphics card.

A learning step of networks this small is thousands of tiny operations, and handing them over one by one takes longer than doing
them. Here the card records them once (a CUDA graph) and repeats them on one call. The sums stay the same.

What is recorded must always do the same operations on tensors that stay where they are in memory. So everything that changes from
call to call goes in as an argument, with the same shape every time, and nothing in it may ask for a number (`item`).
"""
from __future__ import annotations

import torch
from torch import Tensor

WARM = 2    # calls that run as usual first: optimisers set up their memory in the first one


class Recorded:
    """`function(*tensors)`, recorded once for every set of shapes. What it returns is overwritten by the next call.

    On the processor it is the plain function."""

    def __init__(self, function, on: bool):
        self._function, self._on = function, on
        self._calls: dict[tuple, int] = {}
        self._kept: dict[tuple, tuple] = {}

    def __call__(self, *given: Tensor):
        if not self._on:
            return self._function(*given)
        shapes = tuple(tuple(t.shape) for t in given)
        if shapes not in self._kept:
            self._calls[shapes] = self._calls.get(shapes, 0) + 1
            if self._calls[shapes] <= WARM:
                return self._function(*given)
            self._kept[shapes] = self._record(given)
        graph, places, answer = self._kept[shapes]
        for place, tensor in zip(places, given):
            place.copy_(tensor)
        graph.replay()
        return answer

    def _record(self, given: tuple[Tensor, ...]) -> tuple:
        places = tuple(t.detach().clone() for t in given)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):       # writes down what is done, and does none of it
            answer = self._function(*places)
        return graph, places, answer


def ready(optimiser: torch.optim.Optimizer, device) -> None:
    """Adam and AdamW keep their step count and learning rate on the card, or neither would move when a recording repeats."""
    for group in optimiser.param_groups:
        group |= {"capturable": True, "fused": True, "foreach": False, "lr": torch.as_tensor(group["lr"], dtype=torch.float32, device=device).clone()}
    for state in optimiser.state.values():
        state["step"] = torch.as_tensor(state["step"], dtype=torch.float32, device=device)


def set_rate(optimiser: torch.optim.Optimizer, rate: float) -> None:
    for group in optimiser.param_groups:
        if isinstance(group["lr"], Tensor):
            group["lr"].fill_(rate)
        else:
            group["lr"] = rate
