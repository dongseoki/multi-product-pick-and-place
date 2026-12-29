"""Check the static onboarding guide and selected Archify file pairs."""

import argparse
import json
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit


TYPES = {
    "architecture": "architecture",
    "launch": "workflow",
    "action": "dataflow",
    "behavior": "workflow",
    "sequence": "sequence",
    "lifecycle": "lifecycle",
}


class Page(HTMLParser):
    def __init__(self, content):
        super().__init__()
        self.links = set()
        self.has_svg = False
        self.feed(content)
        self.close()

    def handle_starttag(self, tag, attrs):
        if tag == "svg":
            self.has_svg = True
        if tag == "a":
            url = urlsplit(dict(attrs).get("href") or "")
            if url.path and not url.scheme and not url.netloc:
                self.links.add(unquote(url.path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("unofficial-docs/visualizations"))
    parser.add_argument("names", nargs="*", default=list(TYPES), help="확장자를 뺀 그림 이름")
    args = parser.parse_args()
    root = args.directory.resolve()
    errors = []

    def read(name):
        try:
            content = (root / name).read_text(encoding="utf-8")
        except (OSError, UnicodeError) as exc:
            errors.append(f"{name} 읽기 실패 — {exc}")
            return ""
        if not content.strip():
            errors.append(f"{name} 파일이 비어 있습니다.")
        return content

    index = Page(read("index.html"))
    links = {(root / path).resolve() for path in index.links}
    for target in links:
        if not target.is_file() or not target.stat().st_size:
            errors.append(f"목차 링크 대상이 없거나 비어 있습니다 — {target}")
    for doc in ("README.md", "traceability.md"):
        read(doc)

    for name in args.names:
        html = f"{name}.html"
        if (root / html).resolve() not in links:
            errors.append(f"index.html에 {html} 직접 링크가 없습니다.")
        content = read(html)
        if content.strip() and not Page(content).has_svg:
            errors.append(f"{html}에 SVG 그림이 없습니다.")
        source = read(f"{name}.json")
        if not source.strip():
            continue
        try:
            spec = json.loads(source)
        except json.JSONDecodeError as exc:
            errors.append(f"{name}.json 구문 오류 — {exc}")
            continue
        expected = "sequence" if name.startswith("sequence-") else TYPES.get(name)
        kind = spec.get("diagram_type") if isinstance(spec, dict) else None
        if not kind or not spec.get("schema_version"):
            errors.append(f"{name}.json에 Archify 유형 또는 스키마 버전이 없습니다.")
        elif expected and kind != expected:
            errors.append(f"{name}.json 유형은 {kind}입니다. 기대 유형은 {expected}입니다.")

    if errors:
        raise SystemExit("\n".join(errors))
    print(f"정적 검사 통과 — 목차 로컬 링크 {len(links)}개, 문서 2개, 그림 {len(args.names)}쌍")


if __name__ == "__main__":
    main()
