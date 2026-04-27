"""Backward-compatible wrapper for the intent report generator."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

def main() -> None:
    """Delegate to the new intent report entrypoint."""
    from scripts.generate_intent_report import main as intent_main

    intent_main()


if __name__ == "__main__":
    main()
