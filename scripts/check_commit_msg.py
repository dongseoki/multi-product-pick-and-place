#!/usr/bin/env python3
"""유다시티(Udacity) 기반 한국어 커밋 메시지 규칙을 검사하는 스크립트."""

from __future__ import annotations

from pathlib import Path
import re
import sys

# 유다시티(Udacity) 커밋 컨벤션 기본 7종 타입(소문자)
ALLOWED_TYPES: tuple[str, ...] = (
    "feat",
    "fix",
    "docs",
    "style",
    "refactor",
    "test",
    "chore",
)

# 커밋 제목(타입과 ': ' 뒤의 설명) 최대 글자 수(AGENTS.md 기준)
MAX_SUBJECT_CHARS: int = 50

# Git이 자동으로 만드는 특수 커밋 접두사(검사 예외)
BYPASS_PREFIXES: tuple[str, ...] = (
    "Merge ",
    "Revert ",
    "fixup! ",
    "squash! ",
    "amend! ",
)

# Git 편집기가 verbose 모드에서 diff 본문을 구분할 때 넣는 절취선 접두사
SCISSOR_PREFIX: str = "# ------------------------ >8 ------------------------"

HEADER_PATTERN: re.Pattern[str] = re.compile(r"^([a-z]+): (.+)$")
HANGUL_PATTERN: re.Pattern[str] = re.compile(r"[가-힣]")


def _extract_effective_lines(raw_text: str) -> list[str]:
    """커밋 메시지 원문에서 주석과 절취선 아래 내용을 제거한 줄 목록을 뽑는다.

    Args:
        raw_text: Git이 넘겨준 커밋 메시지 파일 전체 문자열.
            예: `"feat: 충돌 장면 생성\\n# 주석\\n"`.

    Returns:
        주석 줄과 앞뒤 빈 줄을 정리한 내용 줄 목록.
        예: `["feat: 충돌 장면 생성"]`.
    """
    effective_lines: list[str] = []
    for line in raw_text.splitlines():
        if line.startswith(SCISSOR_PREFIX):
            break
        if line.startswith("#"):
            continue
        effective_lines.append(line.rstrip())

    while effective_lines and effective_lines[0] == "":
        effective_lines.pop(0)
    while effective_lines and effective_lines[-1] == "":
        effective_lines.pop()

    return effective_lines


def _is_bypass_header(header: str) -> bool:
    """병합·되돌리기처럼 Git이 자동 생성하는 예외 커밋 제목인지 확인한다.

    Args:
        header: 커밋 메시지의 첫 번째 내용 줄.
            예: `"Merge branch 'main' into feat/init"`.

    Returns:
        규칙 검사를 건너뛰어야 하면 `True`, 아니면 `False`.
        예: `"Merge branch 'main'"`이면 `True`.
    """
    return header.startswith(BYPASS_PREFIXES)


def validate_commit_message(raw_text: str) -> list[str]:
    """커밋 메시지가 AGENTS.md의 한국어 유다시티 규칙을 지키는지 검사한다.

    Args:
        raw_text: 커밋 메시지 전체 문자열.
            예: `"feat: 카메라 추정 결과로 MoveIt 충돌 장면 생성\\n"`.

    Returns:
        규칙 위반 사유 목록. 모든 규칙을 통과하면 빈 리스트 `[]`를 돌려준다.
        예: 끝 마침표가 있으면 `["제목 끝에 마침표('.')를 붙이지 마세요."]`가 포함된다.
    """
    # 1단계: 주석과 절취선 아래를 빼고 실제 커밋 내용만 추린다.
    lines = _extract_effective_lines(raw_text)
    if not lines:
        return ["커밋 메시지가 비어 있습니다."]

    header = lines[0]
    if _is_bypass_header(header):
        return []

    # 2단계: '<type>: <제목>' 기본 형식과 허용 타입(7종)을 확인한다.
    match = HEADER_PATTERN.match(header)
    if match is None:
        allowed_text = ", ".join(ALLOWED_TYPES)
        return [
            f"첫 줄은 '<type>: <한국어 제목>' 형식이어야 합니다. (허용 타입: {allowed_text})"
        ]

    commit_type, subject = match.group(1), match.group(2)
    errors: list[str] = []

    if commit_type not in ALLOWED_TYPES:
        allowed_text = ", ".join(ALLOWED_TYPES)
        errors.append(
            f"허용되지 않은 타입 '{commit_type}'입니다. 허용 타입: {allowed_text}"
        )

    # 3단계: 제목의 공백·길이·마침표·한국어 포함 여부를 확인한다.
    if subject != subject.strip():
        errors.append("콜론 뒤 공백은 한 칸만 두고, 제목 앞뒤 여분 공백을 없애세요.")

    subject_trimmed = subject.strip()
    if len(subject_trimmed) > MAX_SUBJECT_CHARS:
        errors.append(
            f"제목은 {MAX_SUBJECT_CHARS}자 이내여야 합니다. (현재 {len(subject_trimmed)}자)"
        )
    if subject_trimmed.endswith("."):
        errors.append("제목 끝에 마침표('.')를 붙이지 마세요.")
    if not HANGUL_PATTERN.search(subject_trimmed):
        errors.append("제목 설명은 한국어로 작성하세요.")

    # 4단계: 본문이 있다면 제목과 빈 줄 하나로 구분했는지 확인한다.
    if len(lines) >= 2 and lines[1] != "":
        errors.append("제목과 본문 사이는 빈 줄 하나로 구분하세요.")

    return errors


def main(argv: list[str]) -> int:
    """커밋 메시지 파일 경로를 받아 규칙 검사 결과를 출력하고 종료 코드를 반환한다.

    Args:
        argv: 명령줄 인자 목록(`sys.argv[1:]`). 첫 번째 원소는 커밋 메시지 파일 경로다.
            예: `[".git/COMMIT_EDITMSG"]`.

    Returns:
        통과 시 `0`, 실패하거나 인자가 잘못된 경우 `1`.
    """
    if len(argv) != 1:
        print("사용법: check_commit_msg.py <commit-msg-file>", file=sys.stderr)
        return 1

    msg_path = Path(argv[0])
    raw_text = msg_path.read_text(encoding="utf-8")
    errors = validate_commit_message(raw_text)
    if not errors:
        return 0

    lines = _extract_effective_lines(raw_text)
    first_line = lines[0] if lines else "(비어 있음)"
    print("[commit-msg] 커밋 메시지 규칙을 위반했습니다.", file=sys.stderr)
    print(f"입력된 제목: {first_line}", file=sys.stderr)
    for reason in errors:
        print(f"  - {reason}", file=sys.stderr)
    print(
        "올바른 예시: feat: 카메라 추정 결과로 MoveIt 충돌 장면 생성",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
