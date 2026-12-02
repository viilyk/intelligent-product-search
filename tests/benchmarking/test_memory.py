from dataclasses import dataclass
from sys import getsizeof
from weakref import ref

import numpy as np

from intelligent_product_search.benchmarking.memory import (
    array_memory_bytes,
    estimate_object_memory_bytes,
)


def test_array_payload_counts_distinct_arrays_by_identity():
    base = np.arange(6, dtype=np.int32)
    view = base[::2]
    copy = view.copy()
    assert array_memory_bytes(iter([base, view, base, copy, view])) == 48
    assert array_memory_bytes([]) == 0


def test_array_payload_keeps_generated_arrays_alive_until_counting_finishes():
    def fresh_arrays():
        array = np.empty(8, dtype=np.int32)
        first = ref(array)
        yield array
        del array
        yield np.empty(8, dtype=np.int32)
        assert first() is not None
        yield np.empty(8, dtype=np.int32)

    assert array_memory_bytes(fresh_arrays()) == 3 * 8 * np.dtype(np.int32).itemsize


def test_object_estimate_walks_supported_containers_and_counts_shared_base_once():
    @dataclass
    class State:
        views: list
        shared: tuple

    base = np.arange(8, dtype=np.int32)
    views = [base[::2], base[1::2]]
    key = "data"
    marker = "leaf"
    members = {marker}
    frozen = frozenset({marker})
    mapping = {key: views}
    shared = (mapping, base, members, frozen, views)
    state = State(views, shared)
    graph = [state, state]
    graph.append(graph)

    nodes = [graph, state, views, *views, base, shared, mapping, key, members, frozen, marker]
    assert estimate_object_memory_bytes(graph) == sum(map(getsizeof, nodes))
