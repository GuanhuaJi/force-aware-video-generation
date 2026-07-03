"""favg — orchestration package for the force-aware video generation pipeline.

Layout:
    config.py   ports, URLs, conda env names, tunable constants
    layout.py   CaptureLayout: every file the pipeline reads/writes
    net.py      JSON-over-HTTP client + port helpers
    server.py   shared boilerplate for the model servers
    clients.py  typed wrappers for server calls and worker subprocesses
    steps.py    the 13 pipeline steps + driver
"""


def log(msg):
    print(f"[pipeline] {msg}", flush=True)
