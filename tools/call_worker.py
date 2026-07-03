#!/usr/bin/env python3
"""Debug tool: call any model worker directly, without running the pipeline.

    python tools/call_worker.py molmopoint point \
        '{"image_path": "/abs/frame.png", "prompt": "point to the towel"}'

    python tools/call_worker.py gripper detect '{"image_path": "/abs/frame.png"}'

Spawns the worker in its conda env (model load included), sends one request,
prints the JSON result, and shuts the worker down. Worker names/methods:
see favg/pool.py WORKERS and the HANDLERS dict of each favg/models/*.py.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from favg.pool import WorkerPool


def main():
    if len(sys.argv) != 4:
        print(__doc__)
        sys.exit(1)
    worker, method, params = sys.argv[1], sys.argv[2], json.loads(sys.argv[3])
    pool = WorkerPool()
    try:
        result = pool.call(worker, method, **params)
        print(json.dumps(result, indent=2))
    finally:
        pool.stop_all()


if __name__ == "__main__":
    main()
