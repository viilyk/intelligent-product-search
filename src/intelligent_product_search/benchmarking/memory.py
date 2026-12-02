import sys
from collections.abc import Iterable
from dataclasses import fields, is_dataclass

import numpy as np

def array_memory_bytes(
    arrays: Iterable[np.ndarray],
) -> int:
    """Return the total payload size of distinct arrays."""

    # Keep counted arrays alive so a later array cannot reuse their IDs.
    seen: dict[int, np.ndarray] = {}
    total = 0

    for array in arrays:
        object_id = id(array)

        if object_id in seen:
            continue

        seen[object_id] = array
        total += array.nbytes

    return total


def estimate_object_memory_bytes(obj: object) -> int:
    """Estimate memory of supported Python object structures."""

    seen = set()

    def visit(value: object) -> int:
        object_id = id(value)

        if object_id in seen:
            return 0

        seen.add(object_id)

        size = sys.getsizeof(value)

        if isinstance(value, np.ndarray):
            if value.base is not None:
                size += visit(value.base)

        elif isinstance(value, dict):
            for key, item in value.items():
                size += visit(key)
                size += visit(item)

        elif isinstance(value, (list, tuple, set, frozenset)):
            size += sum(visit(item) for item in value)

        elif is_dataclass(value) and not isinstance(value, type):
            for field in fields(value):
                size += visit(getattr(value, field.name))

        return size

    return visit(obj)


