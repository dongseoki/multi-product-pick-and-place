#!/usr/bin/env python3
"""Codex·Claude Code·Antigravity(Orca 포함) 공통 턴 토큰·한도 리포트 훅."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any
import unicodedata

# 한국 표준시(UTC+9) — 5시간 한도 초기화 시각 표시에 사용
KST: timezone = timezone(timedelta(hours=9))

# 5시간 사용 한도 진행 막대의 전체 칸 수(1칸 = 5%)
PROGRESS_BAR_WIDTH: int = 20

# --watch 실시간 모니터의 파일 변경 확인 주기(초)
WATCH_POLL_INTERVAL_S: float = 0.5

# --watch 화면 하단에 표시할 최근 턴 이력 최대 개수
MAX_HISTORY_DISPLAY: int = 5

# 도구별 리포트 제목 표시 이름
AGENT_LABELS: dict[str, str] = {
    "codex": "Codex",
    "claude": "Claude Code",
    "antigravity": "Antigravity",
}


@dataclass(frozen=True)
class TokenUsage:
    """누적 또는 턴 증가분 토큰 사용량을 담는 값 객체.

    Attributes:
        input_tokens: 캐시 재사용을 포함한 전체 입력 토큰 수. 예: `808302`.
        cached_input_tokens: 입력 토큰 중 프롬프트 캐시에서 재사용한 토큰 수.
            예: `752249`.
        output_tokens: 모델이 생성한 출력 토큰 수. 예: `8070`.
    """

    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        """입력과 출력을 합한 총 토큰 수를 돌려준다.

        Returns:
            총 토큰 수. 예: 입력 `808302`, 출력 `8070`이면 `816372`.
        """
        return self.input_tokens + self.output_tokens

    @property
    def non_cached_tokens(self) -> int:
        """총 토큰에서 캐시 재사용 토큰을 뺀 실질 처리 토큰 수를 돌려준다.

        Returns:
            캐시 제외 토큰 수(최소 0). 예: 총 `816372`, 캐시 `752249`이면 `64123`.
        """
        return max(0, self.total_tokens - self.cached_input_tokens)

    def delta_from(self, baseline: TokenUsage) -> TokenUsage:
        """이전 기준 시점 대비 늘어난 토큰 사용량을 계산한다.

        Args:
            baseline: 턴 시작 시점의 누적 토큰 사용량.
                예: `TokenUsage(1000, 800, 50)`.

        Returns:
            현재 값에서 기준 값을 뺀 증가분(각 항목 최소 0).
            예: 현재가 `(1500, 1100, 90)`이면 `TokenUsage(500, 300, 40)`.
        """
        return TokenUsage(
            input_tokens=max(0, self.input_tokens - baseline.input_tokens),
            cached_input_tokens=max(
                0, self.cached_input_tokens - baseline.cached_input_tokens
            ),
            output_tokens=max(0, self.output_tokens - baseline.output_tokens),
        )


@dataclass(frozen=True)
class RateLimitInfo:
    """5시간 사용 한도(%)와 초기화 시각을 담는 값 객체.

    Attributes:
        session_start_percent: 세션 첫 기록의 5시간 한도 사용률(%). 예: `6.0`.
        turn_start_percent: 이번 턴 시작 시점의 5시간 한도 사용률(%). 예: `10.0`.
        current_percent: 현재 5시간 한도 사용률(%). 예: `12.0`.
        resets_at_epoch_s: 한도가 초기화되는 Unix 시각(초). 없으면 `None`.
            예: `1798870934`.
    """

    session_start_percent: float
    turn_start_percent: float
    current_percent: float
    resets_at_epoch_s: int | None = None


@dataclass(frozen=True)
class SessionMetrics:
    """세션 로그에서 추출한 누적 토큰·한도·마지막 응답 상태를 담는다.

    Attributes:
        cumulative_tokens: 세션 전체 누적 토큰 사용량.
            예: `TokenUsage(808302, 752249, 8070)`.
        session_start_limit_percent: 세션 첫 5시간 한도 사용률(%). 미제공 시 `None`.
            예: `6.0`.
        current_limit_percent: 현재 5시간 한도 사용률(%). 미제공 시 `None`.
            예: `12.0`.
        resets_at_epoch_s: 5시간 한도 초기화 Unix 시각(초). 미제공 시 `None`.
            예: `1798870934`.
        last_step_index: 마지막 모델 응답의 단계 번호(중복 출력 방지용).
            예: `6`.
        is_turn_final: 모델이 도구 호출 없이 최종 답변을 마쳤는지 여부.
            예: `True`.
    """

    cumulative_tokens: TokenUsage
    session_start_limit_percent: float | None = None
    current_limit_percent: float | None = None
    resets_at_epoch_s: int | None = None
    last_step_index: int = -1
    is_turn_final: bool = True


def _safe_int(value: Any) -> int:
    """임의의 값을 정수로 안전하게 바꾼다.

    Args:
        value: JSON에서 읽은 숫자 또는 알 수 없는 값. 예: `123` 또는 `None`.

    Returns:
        정수 변환 결과. 바꿀 수 없으면 `0`. 예: `None`이면 `0`.
    """
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _safe_float(value: Any) -> float | None:
    """임의의 값을 실수로 안전하게 바꾼다.

    Args:
        value: JSON에서 읽은 백분율 등 숫자 값. 예: `12.5` 또는 `None`.

    Returns:
        실수 변환 결과. 바꿀 수 없으면 `None`. 예: `"6.0"`이면 `6.0`.
    """
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _iter_jsonl_dicts(path: Path) -> list[dict[str, Any]]:
    """JSONL 파일을 줄 단위로 읽어 딕셔너리 목록으로 반환한다.

    Args:
        path: 읽을 JSONL 로그 파일 경로. 예: `Path("/tmp/session.jsonl")`.

    Returns:
        정상 파싱된 JSON 객체 목록. 파일이 없거나 깨진 줄은 건너뛴다.
        예: `[{"type": "event_msg", ...}]`.
    """
    if not path.is_file():
        return []
    records: list[dict[str, Any]] = []
    for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            records.append(parsed)
    return records


def _resolve_git_dir(cwd_text: str | None) -> Path:
    """상태 파일과 최신 리포트를 저장할 `.git` 디렉터리 경로를 찾는다.

    Args:
        cwd_text: 훅이 전달한 작업 디렉터리 문자열. 없으면 `None`.
            예: `"/home/dslee/workspace/multi-product-pick-and-place"`.

    Returns:
        `.git` 디렉터리 절대 경로. Git 저장소 밖이면 시스템 임시 폴더 아래 경로를 돌려준다.
        예: `Path("/repo/.git")`.
    """
    cwd = Path(cwd_text) if cwd_text else Path.cwd()
    result = subprocess.run(
        ["git", "rev-parse", "--git-dir"],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode == 0 and result.stdout.strip():
        git_dir = Path(result.stdout.strip())
        if not git_dir.is_absolute():
            git_dir = (cwd / git_dir).resolve()
        return git_dir
    return Path(tempfile.gettempdir()) / "ai-usage-report"


def _find_codex_session_path(
    payload: dict[str, Any],
    sessions_root: Path | None = None,
) -> Path | None:
    """Codex 훅 입력에서 현재 세션의 JSONL 로그 파일 경로를 찾는다.

    Args:
        payload: Codex가 훅 표준 입력으로 넘긴 JSON 딕셔너리.
            예: `{"session_id": "abc123", "cwd": "/repo"}`.
        sessions_root: 세션 폴더 루트 경로(테스트 시 주입). 생략하면 `~/.codex/sessions`.
            예: `Path("/home/user/.codex/sessions")`.

    Returns:
        찾은 세션 JSONL 경로. 찾지 못하면 `None`.
        예: `Path("/home/user/.codex/sessions/2027/01/02/rollout-...jsonl")`.
    """
    direct = payload.get("transcript_path") or payload.get("transcriptPath")
    if isinstance(direct, str) and Path(direct).is_file():
        return Path(direct)

    root = sessions_root or (Path.home() / ".codex" / "sessions")
    if not root.is_dir():
        return None

    session_id = payload.get("session_id") or payload.get("sessionId")
    candidates = sorted(
        root.rglob("*.jsonl"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if isinstance(session_id, str) and session_id:
        for path in candidates:
            if session_id in path.name:
                return path
    return candidates[0] if candidates else None


def parse_codex_metrics(transcript_path: Path) -> SessionMetrics:
    """Codex 세션 JSONL에서 누적 토큰과 5시간 한도 정보를 추출한다.

    Args:
        transcript_path: Codex 세션 `.jsonl` 파일 경로.
            예: `Path("~/.codex/sessions/2027/01/02/rollout.jsonl")`.

    Returns:
        세션 누적 토큰과 시작/현재 5시간 한도가 담긴 `SessionMetrics`.
        예: `SessionMetrics(TokenUsage(808302, 752249, 8070), 6.0, 12.0, 1798870934)`.
    """
    cumulative = TokenUsage()
    first_limit: float | None = None
    current_limit: float | None = None
    resets_at: int | None = None
    last_ordinal = -1

    for idx, record in enumerate(_iter_jsonl_dicts(transcript_path)):
        if record.get("type") != "event_msg":
            continue
        inner = record.get("payload")
        if not isinstance(inner, dict) or inner.get("type") != "token_count":
            continue

        # 누적 토큰 정보 갱신
        info = inner.get("info")
        if isinstance(info, dict):
            total = info.get("total_token_usage")
            if isinstance(total, dict):
                cumulative = TokenUsage(
                    input_tokens=_safe_int(total.get("input_tokens")),
                    cached_input_tokens=_safe_int(total.get("cached_input_tokens")),
                    output_tokens=_safe_int(total.get("output_tokens")),
                )
                last_ordinal = _safe_int(record.get("ordinal")) or idx

        # 5시간 한도(primary) 시작값과 최신값 갱신
        rate_limits = inner.get("rate_limits")
        primary = rate_limits.get("primary") if isinstance(rate_limits, dict) else None
        if isinstance(primary, dict):
            pct = _safe_float(primary.get("used_percent"))
            if pct is not None:
                if first_limit is None:
                    first_limit = pct
                current_limit = pct
            reset_raw = primary.get("resets_at")
            if reset_raw is not None:
                resets_at = _safe_int(reset_raw)

    return SessionMetrics(
        cumulative_tokens=cumulative,
        session_start_limit_percent=first_limit,
        current_limit_percent=current_limit,
        resets_at_epoch_s=resets_at,
        last_step_index=last_ordinal,
        is_turn_final=True,
    )


def parse_claude_metrics(transcript_path: Path) -> SessionMetrics:
    """Claude Code 세션 JSONL에서 누적 토큰 사용량을 추출한다.

    스트리밍 중 같은 `message.id`가 여러 줄에 반복 기록될 수 있어 메시지 ID별로
    마지막 usage만 반영해 중복 합산을 막는다.

    Args:
        transcript_path: Claude Code 세션 `.jsonl` 파일 경로.
            예: `Path("~/.claude/projects/demo/session.jsonl")`.

    Returns:
        누적 토큰 사용량이 담긴 `SessionMetrics`.
        예: `SessionMetrics(TokenUsage(66512, 10935, 646))`.
    """
    usage_by_key: dict[str, TokenUsage] = {}
    last_idx = -1

    for idx, record in enumerate(_iter_jsonl_dicts(transcript_path)):
        message = record.get("message")
        if not isinstance(message, dict):
            continue
        usage = message.get("usage")
        if not isinstance(usage, dict):
            continue

        # Anthropic API는 input_tokens에 캐시 생성/읽기를 포함하지 않으므로 합산한다.
        uncached_input = _safe_int(usage.get("input_tokens"))
        cache_create = _safe_int(usage.get("cache_creation_input_tokens"))
        cache_read = _safe_int(usage.get("cache_read_input_tokens"))
        output = _safe_int(usage.get("output_tokens"))

        msg_id = message.get("id")
        key = str(msg_id) if msg_id else f"row-{idx}"
        usage_by_key[key] = TokenUsage(
            input_tokens=uncached_input + cache_create + cache_read,
            cached_input_tokens=cache_read,
            output_tokens=output,
        )
        last_idx = idx

    total_input = sum(u.input_tokens for u in usage_by_key.values())
    total_cached = sum(u.cached_input_tokens for u in usage_by_key.values())
    total_output = sum(u.output_tokens for u in usage_by_key.values())

    return SessionMetrics(
        cumulative_tokens=TokenUsage(total_input, total_cached, total_output),
        last_step_index=last_idx,
        is_turn_final=True,
    )


def parse_antigravity_metrics(transcript_path: Path) -> SessionMetrics:
    """Antigravity 세션 JSONL에서 누적 토큰과 최종 응답 여부를 추출한다.

    Args:
        transcript_path: Antigravity `transcript.jsonl` 파일 경로.
            예: `Path("/home/user/.orca/.../transcript.jsonl")`.

    Returns:
        누적 토큰과 마지막 `PLANNER_RESPONSE`의 단계 번호·최종 응답 여부를 담은 객체.
        예: `SessionMetrics(TokenUsage(41000, 33716, 2644), last_step_index=6, is_turn_final=True)`.
    """
    total_input = 0
    total_cached = 0
    total_output = 0
    last_step_index = -1
    is_turn_final = False

    for record in _iter_jsonl_dicts(transcript_path):
        if record.get("type") != "PLANNER_RESPONSE":
            continue
        # Antigravity는 input_tokens(캐시 미적중)과 cache_read_tokens를 분리 기록한다.
        uncached_input = _safe_int(record.get("input_tokens"))
        cache_read = _safe_int(record.get("cache_read_tokens"))
        output = _safe_int(record.get("output_tokens"))

        total_input += uncached_input + cache_read
        total_cached += cache_read
        total_output += output
        last_step_index = _safe_int(record.get("step_index"))
        tool_calls = record.get("tool_calls")
        is_turn_final = not (isinstance(tool_calls, list) and len(tool_calls) > 0)

    return SessionMetrics(
        cumulative_tokens=TokenUsage(total_input, total_cached, total_output),
        last_step_index=last_step_index,
        is_turn_final=is_turn_final,
    )


def _claude_rate_cache_path(git_dir: Path, session_id: str | None) -> Path:
    """Claude Code `statusLine`에서 받은 5시간 한도를 저장할 캐시 파일 경로를 만든다.

    Args:
        git_dir: 저장소의 `.git` 디렉터리 경로. 예: `Path("/repo/.git")`.
        session_id: Claude 세션 ID. 없으면 공통 최신 파일 경로를 반환한다.
            예: `"a08949b6-9bff-40ef-9bf6-1633442e4a22"`.

    Returns:
        캐시 JSON 파일 경로. 예: `Path("/repo/.git/ai-usage-state/claude-limit-latest.json")`.
    """
    state_dir = git_dir / "ai-usage-state"
    state_dir.mkdir(parents=True, exist_ok=True)
    if session_id:
        digest = hashlib.sha256(session_id.encode("utf-8")).hexdigest()[:12]
        return state_dir / f"claude-limit-{digest}.json"
    return state_dir / "claude-limit-latest.json"


def _forward_to_orca_claude_statusline(raw_stdin: str) -> None:
    """Orca 환경일 때 기존 Orca Claude statusLine 스크립트에 입력을 그대로 중계한다.

    Args:
        raw_stdin: Claude Code가 `statusLine`으로 보낸 원본 JSON 문자열.
            예: `'{"rate_limits":{"five_hour":{"used_percentage":12.0}}}'`.
    """
    if not (os.environ.get("ORCA_PANE_KEY") or os.environ.get("ORCA_AGENT_PANE")):
        return
    orca_script = Path.home() / ".orca" / "agent-hooks" / "claude-statusline.sh"
    if not (orca_script.is_file() and os.access(orca_script, os.X_OK)):
        return
    subprocess.run(
        ["/bin/sh", str(orca_script)],
        input=raw_stdin,
        text=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        timeout=2,
        check=False,
    )


def handle_claude_statusline(
    raw_stdin: str,
    payload: dict[str, Any],
    git_dir: Path | None = None,
    forward_to_orca: bool = True,
) -> None:
    """Claude Code `statusLine` 입력에서 5시간 한도를 캐시하고 필요 시 Orca로 중계한다.

    Args:
        raw_stdin: `statusLine`으로 전달된 원본 문자열. 예: `'{"rate_limits": ...}'`.
        payload: 파싱된 JSON 딕셔너리.
            예: `{"session_id": "s1", "rate_limits": {"five_hour": {"used_percentage": 15.0}}}`.
        git_dir: 캐시 저장용 `.git` 경로(테스트용). 생략 시 자동 탐색.
        forward_to_orca: Orca 환경에서 기존 Orca 스크립트로 중계할지 여부. 예: `True`.
    """
    rate_limits = payload.get("rate_limits")
    five_hour = (
        rate_limits.get("five_hour") if isinstance(rate_limits, dict) else None
    )
    if isinstance(five_hour, dict):
        pct = _safe_float(
            five_hour.get("used_percentage")
            if "used_percentage" in five_hour
            else five_hour.get("used_percent")
        )
        reset_raw = five_hour.get("resets_at")
        resets_at = _safe_int(reset_raw) if reset_raw is not None else None

        if pct is not None:
            resolved_git_dir = git_dir or _resolve_git_dir(payload.get("cwd"))
            session_id = payload.get("session_id")
            sid_str = session_id if isinstance(session_id, str) and session_id else None

            for cache_path in (
                _claude_rate_cache_path(resolved_git_dir, sid_str),
                _claude_rate_cache_path(resolved_git_dir, None),
            ):
                existing = _load_state(cache_path)
                first_pct = _safe_float(existing.get("session_start_limit_percent"))
                if first_pct is None:
                    first_pct = pct
                _save_state(
                    cache_path,
                    {
                        "session_start_limit_percent": first_pct,
                        "current_limit_percent": pct,
                        "resets_at_epoch_s": resets_at,
                    },
                )

    if forward_to_orca and raw_stdin:
        try:
            _forward_to_orca_claude_statusline(raw_stdin)
        except Exception:
            pass


def _attach_claude_cached_limit(
    metrics: SessionMetrics,
    git_dir: Path,
    session_id: str | None,
) -> SessionMetrics:
    """Claude Code 지표에 `statusLine`에서 캐시해 둔 5시간 한도를 덧붙인다.

    Args:
        metrics: 트랜스크립트에서 읽은 기본 Claude 지표. 예: `SessionMetrics(TokenUsage(1000, 0, 50))`.
        git_dir: 저장소의 `.git` 디렉터리 경로. 예: `Path("/repo/.git")`.
        session_id: Claude 세션 ID. 예: `"sess-1"`.

    Returns:
        캐시된 5시간 한도가 있으면 반영한 새 `SessionMetrics`, 없으면 원본 그대로.
    """
    cached: dict[str, Any] = {}
    if session_id:
        cached = _load_state(_claude_rate_cache_path(git_dir, session_id))
    if not cached:
        cached = _load_state(_claude_rate_cache_path(git_dir, None))

    current_pct = _safe_float(cached.get("current_limit_percent"))
    if current_pct is None:
        return metrics

    session_start_pct = _safe_float(cached.get("session_start_limit_percent"))
    reset_raw = cached.get("resets_at_epoch_s")
    resets_at = _safe_int(reset_raw) if reset_raw is not None else None
    return SessionMetrics(
        cumulative_tokens=metrics.cumulative_tokens,
        session_start_limit_percent=(
            session_start_pct if session_start_pct is not None else current_pct
        ),
        current_limit_percent=current_pct,
        resets_at_epoch_s=resets_at,
        last_step_index=metrics.last_step_index,
        is_turn_final=metrics.is_turn_final,
    )


def format_progress_bar(percent: float, width: int = PROGRESS_BAR_WIDTH) -> str:
    """백분율 값을 블록 문자(`█`, `░`) 진행 막대로 변환한다.

    Args:
        percent: 0~100 사이의 사용률(%). 예: `12.0`.
        width: 막대의 총 칸 수. 예: `20`.

    Returns:
        고정 길이 진행 막대 문자열. 예: `12.0`이면 `"██░░░░░░░░░░░░░░░░░░"`.
    """
    clamped = max(0.0, min(100.0, percent))
    filled = int(round((clamped / 100.0) * width))
    filled = max(0, min(width, filled))
    return ("█" * filled) + ("░" * (width - filled))


def format_reset_time_kst(
    resets_at_epoch_s: int | None,
    now: datetime | None = None,
) -> str:
    """초기화 시각(Unix 초)을 한국어 시간 문자열(KST)로 바꾼다.

    Args:
        resets_at_epoch_s: 초기화 Unix 타임스탬프(초). 없으면 `None`.
            예: `1798870934`.
        now: '오늘'/'내일' 판별 기준 현재 시각(테스트용). 생략하면 현재 KST 시각.
            예: `datetime(2027, 1, 2, 13, 0, tzinfo=KST)`.

    Returns:
        읽기 쉬운 한국어 시각 문자열. 예: `"오늘 오후 3시 22분"`.
    """
    if resets_at_epoch_s is None:
        return "알 수 없음"

    current = now.astimezone(KST) if now is not None else datetime.now(KST)
    target = datetime.fromtimestamp(resets_at_epoch_s, tz=KST)
    day_diff = (target.date() - current.date()).days

    if day_diff == 0:
        day_label = "오늘"
    elif day_diff == 1:
        day_label = "내일"
    else:
        day_label = f"{target.month}월 {target.day}일"

    period = "오전" if target.hour < 12 else "오후"
    hour_12 = target.hour % 12 or 12
    return f"{day_label} {period} {hour_12}시 {target.minute:02d}분"


def _format_percent_int(value: float) -> str:
    """백분율을 소수점 없이 반올림한 정수 문자열로 만든다.

    Args:
        value: 백분율 실수. 예: `12.0`.

    Returns:
        반올림한 백분율 문자열. 예: `"12%"`.
    """
    return f"{round(value):.0f}%"


def _build_limit_lines(
    rate_limit: RateLimitInfo | None,
    now: datetime | None = None,
) -> list[str]:
    """5시간 사용 한도 섹션의 본문 줄 목록을 만든다.

    Args:
        rate_limit: 5시간 한도 정보. 도구가 제공하지 않으면 `None`.
            예: `RateLimitInfo(6.0, 10.0, 12.0, 1798870934)`.
        now: 초기화 시각 표시 기준 현재 시각(테스트용). 생략 가능.

    Returns:
        진행 막대와 증가량·남은 한도·초기화 예정 줄 목록.
        예: `["세션 시작   6%  █░░...", ...]`.
    """
    if rate_limit is None:
        return ["해당 도구에서 5시간 한도 데이터를 제공하지 않습니다."]

    turn_delta = max(0.0, rate_limit.current_percent - rate_limit.turn_start_percent)
    session_delta = max(
        0.0, rate_limit.current_percent - rate_limit.session_start_percent
    )
    remaining = max(0.0, 100.0 - rate_limit.current_percent)
    reset_text = format_reset_time_kst(rate_limit.resets_at_epoch_s, now=now)

    return [
        f"세션 시작 {_format_percent_int(rate_limit.session_start_percent):>4}  "
        f"{format_progress_bar(rate_limit.session_start_percent)}",
        f"턴 시작   {_format_percent_int(rate_limit.turn_start_percent):>4}  "
        f"{format_progress_bar(rate_limit.turn_start_percent)}",
        f"현재      {_format_percent_int(rate_limit.current_percent):>4}  "
        f"{format_progress_bar(rate_limit.current_percent)}",
        f"증가량    이번 턴 약 {round(turn_delta):.0f}%p · 세션 누적 약 {round(session_delta):.0f}%p",
        f"남은 한도 {_format_percent_int(remaining)}",
        f"초기화    {reset_text}",
    ]


def render_markdown_report(
    agent: str,
    turn_usage: TokenUsage,
    session_usage: TokenUsage,
    rate_limit: RateLimitInfo | None,
    now: datetime | None = None,
) -> str:
    """마크다운 UI 및 `.git/ai-usage-last.md` 저장용 사용량 리포트를 만든다.

    Args:
        agent: 도구 식별자(`"codex"`, `"claude"`, `"antigravity"`). 예: `"antigravity"`.
        turn_usage: 이번 프롬프트(1턴) 토큰 증가분. 예: `TokenUsage(5000, 3000, 400)`.
        session_usage: 세션 전체 누적 토큰 사용량. 예: `TokenUsage(808302, 752249, 8070)`.
        rate_limit: 5시간 한도 정보. 미제공 도구는 `None`.
        now: 초기화 시각 표시 기준 현재 시각(테스트용). 생략 가능.

    Returns:
        표와 진행 막대가 포함된 마크다운 문자열.
    """
    label = AGENT_LABELS.get(agent, agent)
    rows = [
        ("입력 토큰", turn_usage.input_tokens, session_usage.input_tokens),
        (
            "입력 중 캐시 재사용",
            turn_usage.cached_input_tokens,
            session_usage.cached_input_tokens,
        ),
        ("출력 토큰", turn_usage.output_tokens, session_usage.output_tokens),
        ("총 토큰", turn_usage.total_tokens, session_usage.total_tokens),
        (
            "캐시 제외 토큰",
            turn_usage.non_cached_tokens,
            session_usage.non_cached_tokens,
        ),
    ]
    lines = [
        f"### 토큰 사용량 ({label})",
        "",
        "| 항목 | 이번 턴 | 세션 누적 |",
        "| :--- | ---: | ---: |",
    ]
    for name, turn_val, sess_val in rows:
        lines.append(f"| {name} | {turn_val:,} | {sess_val:,} |")

    lines.extend(["", "#### 5시간 사용 한도"])
    limit_lines = _build_limit_lines(rate_limit, now=now)
    if rate_limit is None:
        lines.append(limit_lines[0])
    else:
        lines.append("```text")
        lines.extend(limit_lines)
        lines.append("```")
    return "\n".join(lines)


def _pad_display_width(text: str, target_width: int, align: str = "left") -> str:
    """한글(2칸)·영문(1칸) 폭을 고려해 터미널 표 칸을 정확히 맞춘다.

    Args:
        text: 정렬할 문자열. 예: `"입력 토큰"`.
        target_width: 맞출 화면 칸 수. 예: `14`.
        align: 정렬 방향(`"left"` 또는 `"right"`). 예: `"left"`.

    Returns:
        공백으로 채워진 문자열. 예: `"입력 토큰     "`.
    """
    display_width = sum(
        2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1 for ch in text
    )
    pad = max(0, target_width - display_width)
    return (" " * pad + text) if align == "right" else (text + " " * pad)


def render_plain_report(
    agent: str,
    turn_usage: TokenUsage,
    session_usage: TokenUsage,
    rate_limit: RateLimitInfo | None,
    now: datetime | None = None,
) -> str:
    """터미널 TUI(Codex·Claude Code) 및 `--watch`용 평문 사용량 리포트를 만든다.

    Args:
        agent: 도구 식별자(`"codex"`, `"claude"`, `"antigravity"`). 예: `"codex"`.
        turn_usage: 이번 프롬프트(1턴) 토큰 증가분. 예: `TokenUsage(5000, 3000, 400)`.
        session_usage: 세션 전체 누적 토큰 사용량. 예: `TokenUsage(808302, 752249, 8070)`.
        rate_limit: 5시간 한도 정보. 미제공 도구는 `None`.
        now: 초기화 시각 표시 기준 현재 시각(테스트용). 생략 가능.

    Returns:
        줄바꿈과 칸 맞춤이 정리된 평문 문자열.
    """
    label = AGENT_LABELS.get(agent, agent)
    rows = [
        ("입력 토큰", turn_usage.input_tokens, session_usage.input_tokens),
        (
            "캐시 재사용",
            turn_usage.cached_input_tokens,
            session_usage.cached_input_tokens,
        ),
        ("출력 토큰", turn_usage.output_tokens, session_usage.output_tokens),
        ("총 토큰", turn_usage.total_tokens, session_usage.total_tokens),
        (
            "캐시 제외",
            turn_usage.non_cached_tokens,
            session_usage.non_cached_tokens,
        ),
    ]
    lines = [
        f"[토큰 사용량 · {label}]",
        f"{_pad_display_width('항목', 12)} | "
        f"{_pad_display_width('이번 턴', 10, 'right')} | "
        f"{_pad_display_width('세션 누적', 10, 'right')}",
        "-" * 38,
    ]
    for name, turn_val, sess_val in rows:
        lines.append(
            f"{_pad_display_width(name, 12)} | {turn_val:>10,} | {sess_val:>10,}"
        )

    lines.append("")
    lines.append("[5시간 사용 한도]")
    lines.extend(_build_limit_lines(rate_limit, now=now))
    return "\n".join(lines)


def _state_file_path(git_dir: Path, agent: str, session_key: str) -> Path:
    """세션별 턴 시작 스냅샷을 저장할 JSON 파일 경로를 계산한다.

    Args:
        git_dir: 저장소의 `.git` 디렉터리 경로. 예: `Path("/repo/.git")`.
        agent: 도구 이름. 예: `"codex"`.
        session_key: 세션을 구분하는 고유 문자열(세션 ID 또는 파일 경로).
            예: `"/tmp/transcript.jsonl"`.

    Returns:
        스냅샷 JSON 파일 경로. 예: `Path("/repo/.git/ai-usage-state/codex-a1b2c3d4.json")`.
    """
    digest = hashlib.sha256(f"{agent}:{session_key}".encode("utf-8")).hexdigest()[:12]
    state_dir = git_dir / "ai-usage-state"
    state_dir.mkdir(parents=True, exist_ok=True)
    return state_dir / f"{agent}-{digest}.json"


def _load_state(path: Path) -> dict[str, Any]:
    """저장된 JSON 상태 파일을 불러온다.

    Args:
        path: 상태 파일 경로. 예: `Path("/repo/.git/ai-usage-state/codex-123.json")`.

    Returns:
        저장된 상태 딕셔너리. 없거나 손상됐으면 빈 딕셔너리 `{}`.
    """
    if not path.is_file():
        return {}
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
        return parsed if isinstance(parsed, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _save_state(path: Path, state: dict[str, Any]) -> None:
    """상태 딕셔너리를 JSON 파일로 저장한다.

    Args:
        path: 저장할 파일 경로. 예: `Path("/repo/.git/ai-usage-state/codex-123.json")`.
        state: 저장할 상태 딕셔너리. 예: `{"reported_step": 6}`.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")


def _extract_metrics_for_agent(
    agent: str,
    payload: dict[str, Any],
    git_dir: Path,
    codex_sessions_root: Path | None = None,
) -> tuple[SessionMetrics | None, str]:
    """도구별 훅 입력에서 로그 경로를 찾아 세션 지표와 세션 식별 키를 반환한다.

    Args:
        agent: 도구 식별자(`"codex"`, `"claude"`, `"antigravity"`). 예: `"claude"`.
        payload: 훅이 stdin으로 받은 JSON 딕셔너리.
            예: `{"transcript_path": "/tmp/claude.jsonl"}`.
        git_dir: 캐시 파일을 찾을 `.git` 디렉터리 경로. 예: `Path("/repo/.git")`.
        codex_sessions_root: Codex 세션 폴더 경로(테스트용). 생략 가능.

    Returns:
        `(SessionMetrics 또는 None, 세션 식별 키 문자열)` 튜플.
        예: `(SessionMetrics(...), "/tmp/claude.jsonl")`.
    """
    if agent == "codex":
        path = _find_codex_session_path(payload, sessions_root=codex_sessions_root)
        if path is None:
            return None, ""
        return parse_codex_metrics(path), str(path)

    raw_path = payload.get("transcript_path") or payload.get("transcriptPath")
    if not isinstance(raw_path, str) or not raw_path:
        return None, ""
    path = Path(raw_path)
    if agent == "claude":
        session_id = payload.get("session_id")
        sid_str = session_id if isinstance(session_id, str) and session_id else None
        metrics = parse_claude_metrics(path)
        return _attach_claude_cached_limit(metrics, git_dir, sid_str), str(path)
    if agent == "antigravity":
        return parse_antigravity_metrics(path), str(path)
    return None, ""


def _restore_baseline_tokens(state: dict[str, Any]) -> TokenUsage:
    """저장된 상태 딕셔너리에서 턴 시작 시점의 누적 토큰을 복원한다.

    Args:
        state: 스냅샷 파일에서 불러온 상태 딕셔너리.
            예: `{"turn_start_tokens": {"input_tokens": 1000, "cached_input_tokens": 800, "output_tokens": 50}}`.

    Returns:
        복원된 기준 `TokenUsage`. 저장값이 없으면 모두 `0`인 `TokenUsage()`.
    """
    raw_baseline = state.get("turn_start_tokens")
    if not isinstance(raw_baseline, dict):
        return TokenUsage()
    return TokenUsage(
        input_tokens=_safe_int(raw_baseline.get("input_tokens")),
        cached_input_tokens=_safe_int(raw_baseline.get("cached_input_tokens")),
        output_tokens=_safe_int(raw_baseline.get("output_tokens")),
    )


def _build_rate_limit_info(
    metrics: SessionMetrics,
    state: dict[str, Any],
) -> RateLimitInfo | None:
    """세션 지표와 턴 시작 스냅샷을 합쳐 5시간 한도 요약 객체를 만든다.

    Args:
        metrics: 로그에서 읽은 최신 세션 지표.
            예: `SessionMetrics(TokenUsage(), 6.0, 12.0, 1798870934)`.
        state: 턴 시작 시점에 저장해 둔 상태 딕셔너리.
            예: `{"turn_start_limit_percent": 10.0}`.

    Returns:
        5시간 한도 요약 `RateLimitInfo`. 도구가 한도를 제공하지 않으면 `None`.
    """
    if metrics.current_limit_percent is None:
        return None
    turn_start_pct = _safe_float(state.get("turn_start_limit_percent"))
    if turn_start_pct is None:
        turn_start_pct = (
            metrics.session_start_limit_percent
            if metrics.session_start_limit_percent is not None
            else metrics.current_limit_percent
        )
    session_start_pct = (
        metrics.session_start_limit_percent
        if metrics.session_start_limit_percent is not None
        else turn_start_pct
    )
    return RateLimitInfo(
        session_start_percent=session_start_pct,
        turn_start_percent=turn_start_pct,
        current_percent=metrics.current_limit_percent,
        resets_at_epoch_s=metrics.resets_at_epoch_s,
    )


def _record_report_files(
    git_dir: Path,
    agent: str,
    markdown_report: str,
    plain_report: str,
    turn_usage: TokenUsage,
    session_usage: TokenUsage,
    rate_limit: RateLimitInfo | None,
    now: datetime | None = None,
) -> None:
    """최신 마크다운·평문 리포트와 최근 턴 이력 JSONL을 `.git/` 아래에 저장한다.

    Args:
        git_dir: 저장소의 `.git` 디렉터리 경로. 예: `Path("/repo/.git")`.
        agent: 도구 식별자. 예: `"codex"`.
        markdown_report: 마크다운 리포트 문자열.
        plain_report: 평문 리포트 문자열.
        turn_usage: 이번 턴 토큰 사용량.
        session_usage: 세션 누적 토큰 사용량.
        rate_limit: 5시간 한도 요약. 없으면 `None`.
        now: 기록 기준 시각(테스트용). 생략 시 현재 KST 시각.
    """
    timestamp = (now.astimezone(KST) if now is not None else datetime.now(KST)).strftime(
        "%H:%M:%S"
    )
    (git_dir / "ai-usage-last.md").write_text(markdown_report + "\n", encoding="utf-8")
    (git_dir / "ai-usage-last.txt").write_text(plain_report + "\n", encoding="utf-8")

    entry = {
        "time": timestamp,
        "agent": AGENT_LABELS.get(agent, agent),
        "turn_total": turn_usage.total_tokens,
        "turn_non_cached": turn_usage.non_cached_tokens,
        "session_total": session_usage.total_tokens,
        "limit_percent": rate_limit.current_percent if rate_limit is not None else None,
    }
    history_path = git_dir / "ai-usage-history.jsonl"
    with history_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, ensure_ascii=False) + "\n")


def handle_hook_event(
    agent: str,
    event: str,
    payload: dict[str, Any],
    git_dir: Path | None = None,
    codex_sessions_root: Path | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """훅 이벤트(`start`/`stop`)를 처리하고 도구 스키마에 맞는 JSON 응답을 돌려준다.

    Args:
        agent: 도구 식별자(`"codex"`, `"claude"`, `"antigravity"`). 예: `"codex"`.
        event: 처리할 단계(`"start"` 또는 `"stop"`). 예: `"stop"`.
        payload: 훅 표준 입력으로 전달된 JSON 딕셔너리. 예: `{"cwd": "/repo"}`.
        git_dir: 상태·리포트 저장용 `.git` 경로(테스트용). 생략 시 자동 탐색.
        codex_sessions_root: Codex 세션 폴더 경로(테스트용). 생략 가능.
        now: 현재 시각(테스트용). 생략 시 실제 시각 사용.

    Returns:
        도구의 훅 표준 출력 규격에 맞는 JSON 딕셔너리.
        예: Codex 종료 시 `{"systemMessage": "..."}`.
    """
    # 1단계: Antigravity PreInvocation은 턴의 첫 호출(invocationNum == 0)에만 스냅샷 저장
    if agent == "antigravity" and event == "start":
        if _safe_int(payload.get("invocationNum")) != 0:
            return {}

    resolved_git_dir = git_dir or _resolve_git_dir(payload.get("cwd"))
    metrics, session_key = _extract_metrics_for_agent(
        agent,
        payload,
        git_dir=resolved_git_dir,
        codex_sessions_root=codex_sessions_root,
    )
    if metrics is None or not session_key:
        return {}

    state_path = _state_file_path(resolved_git_dir, agent, session_key)
    state = _load_state(state_path)

    # 2단계: 턴 시작 이벤트에서는 기준 토큰과 5시간 한도를 저장하고 종료
    if event == "start":
        state["turn_start_tokens"] = asdict(metrics.cumulative_tokens)
        state["turn_start_limit_percent"] = metrics.current_limit_percent
        _save_state(state_path, state)
        return {}

    # 3단계: Antigravity PostInvocation은 도구 호출이 없는 최종 응답일 때만 1회 출력
    if agent == "antigravity":
        reported_step = (
            _safe_int(state["reported_step"]) if "reported_step" in state else -1
        )
        if not metrics.is_turn_final or metrics.last_step_index <= reported_step:
            return {}

    # 4단계: 턴 증가분과 5시간 한도를 계산하고 공통 파일·이력에 기록
    turn_usage = metrics.cumulative_tokens.delta_from(_restore_baseline_tokens(state))
    rate_limit = _build_rate_limit_info(metrics, state)
    markdown_report = render_markdown_report(
        agent, turn_usage, metrics.cumulative_tokens, rate_limit, now=now
    )
    plain_report = render_plain_report(
        agent, turn_usage, metrics.cumulative_tokens, rate_limit, now=now
    )
    _record_report_files(
        resolved_git_dir,
        agent,
        markdown_report,
        plain_report,
        turn_usage,
        metrics.cumulative_tokens,
        rate_limit,
        now=now,
    )
    state["reported_step"] = metrics.last_step_index
    _save_state(state_path, state)

    # 5단계: 도구별 UI 응답 스키마로 반환
    if agent == "antigravity":
        return {
            "injectSteps": [
                {
                    "systemMessage": {
                        "systemMessage": "",
                        "metadata": {"user_markdown": markdown_report},
                    }
                }
            ]
        }
    return {"systemMessage": plain_report}


def render_watch_snapshot(git_dir: Path) -> str:
    """`--watch` 모니터 화면에 출력할 최신 리포트와 최근 턴 이력을 조합한다.

    Args:
        git_dir: 리포트 파일이 저장된 `.git` 디렉터리 경로. 예: `Path("/repo/.git")`.

    Returns:
        터미널에 그대로 출력할 전체 화면 문자열.
    """
    txt_path = git_dir / "ai-usage-last.txt"
    history_path = git_dir / "ai-usage-history.jsonl"

    lines = ["=== AI 토큰·한도 실시간 모니터 (Ctrl+C 종료) ===", ""]
    if txt_path.is_file():
        lines.append(txt_path.read_text(encoding="utf-8").rstrip())
    else:
        lines.append("아직 기록된 턴이 없습니다. Codex·Claude·Antigravity에서 질문해 보세요.")

    recent = _iter_jsonl_dicts(history_path)[-MAX_HISTORY_DISPLAY:]
    if recent:
        lines.extend(["", "[최근 기록]"])
        for row in reversed(recent):
            limit_val = row.get("limit_percent")
            limit_text = (
                f" | 5h {round(float(limit_val)):.0f}%"
                if limit_val is not None
                else ""
            )
            lines.append(
                f"- {row.get('time', '--:--:--')} [{row.get('agent', '?')}] "
                f"턴 {_safe_int(row.get('turn_total')):,} "
                f"(캐시제외 {_safe_int(row.get('turn_non_cached')):,}) / "
                f"누적 {_safe_int(row.get('session_total')):,}{limit_text}"
            )
    return "\n".join(lines)


def run_watch_loop(git_dir: Path) -> int:
    """리포트 파일이 바뀔 때마다 화면을 새로 그리는 실시간 모니터를 실행한다.

    Args:
        git_dir: 리포트 파일이 저장된 `.git` 디렉터리 경로. 예: `Path("/repo/.git")`.

    Returns:
        정상 종료(Ctrl+C 포함) 시 `0`.
    """
    txt_path = git_dir / "ai-usage-last.txt"
    last_mtime = -1.0
    try:
        while True:
            current_mtime = txt_path.stat().st_mtime if txt_path.is_file() else 0.0
            if current_mtime != last_mtime:
                last_mtime = current_mtime
                sys.stdout.write("\033[2J\033[H")
                sys.stdout.write(render_watch_snapshot(git_dir) + "\n")
                sys.stdout.flush()
            time.sleep(WATCH_POLL_INTERVAL_S)
    except KeyboardInterrupt:
        return 0


def main(argv: list[str]) -> int:
    """CLI 인자와 stdin JSON을 읽어 훅 또는 실시간 모니터를 실행한다.

    훅 실행 중 어떤 예외가 발생해도 에이전트 동작을 막지 않도록 fail-open(종료 코드 `0`)으로 처리한다.

    Args:
        argv: 명령줄 인자 목록(`sys.argv[1:]`).
            예: `["--agent", "codex", "--event", "stop"]` 또는 `["--watch"]`.

    Returns:
        항상 `0`.
    """
    parser = argparse.ArgumentParser(description="AI 에이전트 토큰·한도 리포트 훅")
    parser.add_argument("--watch", action="store_true", help="실시간 모니터 실행")
    parser.add_argument(
        "--once", action="store_true", help="최신 리포트 1회 출력 후 종료"
    )
    parser.add_argument("--agent", choices=("codex", "claude", "antigravity"))
    parser.add_argument("--event", choices=("start", "stop", "statusline"))
    args = parser.parse_args(argv)

    if args.watch:
        return run_watch_loop(_resolve_git_dir(None))
    if args.once:
        print(render_watch_snapshot(_resolve_git_dir(None)))
        return 0

    if not args.agent or not args.event:
        return 0

    raw_stdin = ""
    try:
        raw_stdin = sys.stdin.read()
        stripped = raw_stdin.strip()
        payload = json.loads(stripped) if stripped else {}
        if not isinstance(payload, dict):
            raise ValueError("payload must be a JSON object")
    except Exception:
        if args.event != "statusline":
            print("{}")
        return 0

    if args.agent == "claude" and args.event == "statusline":
        try:
            handle_claude_statusline(raw_stdin, payload)
        except Exception:
            pass
        return 0

    try:
        response = handle_hook_event(args.agent, args.event, payload)
    except Exception:
        response = {}

    print(json.dumps(response, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
