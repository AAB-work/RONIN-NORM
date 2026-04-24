from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_project_env() -> None:
    custom_env = os.getenv("RONIN_NORM_ENV_FILE")
    if custom_env:
        load_dotenv(Path(custom_env).expanduser(), override=True)
        return

    load_dotenv(PROJECT_ROOT / ".env", override=False)
    load_dotenv(PROJECT_ROOT / ".env.local", override=True)
