import json
from pathlib import Path

from intelligent_product_search.benchmarking.environment import (
    collect_environment,
)


environment = collect_environment(Path.cwd())

print(
    json.dumps(
        environment,
        indent=4,
        ensure_ascii=False,
    )
)

assert environment["software"]["python"]
assert environment["software"]["numpy"]
assert environment["software"]["pandas"]
assert environment["system"]["os"]

assert environment["git"]["commit"] is not None

print("Environment smoke test passed.")