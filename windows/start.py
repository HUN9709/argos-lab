"""The controller uses the same Python sources and digests as the CLI."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from argos_research_lab.cli import main

if __name__ == "__main__":
    if len(sys.argv) == 1:
        sys.argv.append("ui")
    elif sys.argv[-1] == "--tray" and sys.argv[-2] != "ui":
        sys.argv.insert(-1, "ui")
    raise SystemExit(main())
