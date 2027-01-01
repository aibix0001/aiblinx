"""docker-compose.yml hands the documented settings to the app."""

import re
from pathlib import Path

from discover_app.config import Settings

ROOT = Path(__file__).resolve().parents[2]


def test_compose_passes_every_setting_of_the_env_example():
    """Compose passes only what it lists: a setting left out there is
    ignored in ``.env`` without a word."""
    example = (ROOT / ".env.example").read_text()
    compose = (ROOT / "docker-compose.yml").read_text()
    documented = set(re.findall(r"^#? ?([A-Z_]+)=", example, re.M))
    passed = set(re.findall(r"^      ([A-Z_]+): \$\{", compose, re.M))
    settings = {name.upper() for name in Settings.model_fields}

    assert (documented & settings) - passed == set()
