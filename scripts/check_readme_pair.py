"""日英 README の構成とコード例を比較する。翻訳の内容はレビューで確認する。"""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def structure(path: Path) -> dict[str, object]:
    headings: list[int] = []
    table_rows = items = 0
    blocks: list[tuple[str, list[str]]] = []
    body: list[str] = []
    fence = ""

    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        # コード例の中のコメントやコマンド引数を見出し・箇条書きとして数えない。
        marker = re.match(r"^ {0,3}(`{3,}|~{3,})(.*)$", line)
        if fence:
            if marker and marker[1].startswith(fence) and not marker[2].strip():
                fence = ""
            else:
                body.append(line)
        elif marker:
            fence, language = marker.groups()
            opening_line = number
            body = []
            blocks.append((language.strip(), body))
        elif match := re.match(r"^ {0,3}(#{1,6})(?:\s|$)", line):
            headings.append(len(match[1]))
        elif line.lstrip().startswith("|"):
            table_rows += 1
        elif re.match(r"^\s*(?:[-+*]|\d+[.)])\s", line):
            items += 1

    if fence:
        raise ValueError(f"{path.name}:{opening_line}: コードブロックが閉じていません")
    return {
        "見出しの階層": headings,
        "表の行数": table_rows,
        "箇条書きの項目数": items,
        "コードブロック": blocks,
    }


def main() -> int:
    try:
        english = structure(ROOT / "README.md")
        japanese = structure(ROOT / "README.ja.md")
    except (OSError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1

    status = 0
    for label, value in english.items():
        if value != japanese[label]:
            print(f"README.md と README.ja.md で{label}が一致しません。", file=sys.stderr)
            status = 1
    return status


if __name__ == "__main__":
    raise SystemExit(main())
