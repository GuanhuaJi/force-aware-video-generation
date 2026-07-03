"""Generic model-worker host: runs INSIDE a foreign conda env.

    python -m favg.host favg.models.sam2

Protocol (JSON lines over stdio):
    child -> parent   {"status": "ready"}                 after load() completes
    parent -> child   {"method": "segment", "params": {...}}
    child -> parent   {"result": ...} | {"error": "...", "traceback": "..."}
    parent closes stdin -> child exits

The worker module must define:
    load() -> state                      called once at startup
    HANDLERS = {"method_name": fn}       fn(state, **params) -> JSON-serializable

stdout is reserved for the protocol: we dup the real stdout away and point
fd 1 at stderr, so stray prints from model libraries can't corrupt it.
"""

import importlib
import json
import os
import sys
import traceback


def main():
    module_name = sys.argv[1]

    # Reserve the real stdout for the protocol; everything else (including
    # C-level writes to fd 1 from model libraries) goes to stderr.
    proto = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr

    module = importlib.import_module(module_name)
    state = module.load()
    proto.write(json.dumps({"status": "ready"}) + "\n")

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            handler = module.HANDLERS[req["method"]]
            result = handler(state, **req.get("params", {}))
            resp = {"result": result}
        except Exception as e:
            resp = {"error": str(e), "traceback": traceback.format_exc()}
        proto.write(json.dumps(resp) + "\n")


if __name__ == "__main__":
    main()
