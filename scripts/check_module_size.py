"""Python モジュールの物理行数を検査する。"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MAX_LINES = 600


def main() -> int:
    status = 0
    for directory in (ROOT / "scripts", ROOT / "src"):
        for path in sorted(directory.rglob("*.py")):
            with path.open(encoding="utf-8") as source:
                lines = sum(1 for _ in source)
            if lines > MAX_LINES:
                print(
                    f"{path.relative_to(ROOT)}: {lines} 行（上限 {MAX_LINES} 行）。"
                    "責務ごとに分割してください。",
                    file=sys.stderr,
                )
                status = 1
    return status


if __name__ == "__main__":
    raise SystemExit(main())
