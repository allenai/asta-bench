import os
import subprocess
import sys
from pathlib import Path


def test_registry_import_without_model_keys():
    # Other tests can leave the modules imported by the registry in sys.modules.
    env = {
        key: value
        for key, value in os.environ.items()
        if not any(token in key.upper() for token in ("KEY", "TOKEN", "SECRET"))
    }
    subprocess.run(
        [sys.executable, "-c", "import astabench.evals._registry"],
        cwd=Path(__file__).resolve().parents[1],
        env=env,
        check=True,
    )
