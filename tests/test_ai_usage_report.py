"""AI 에이전트 공통 토큰·한도 리포트 훅(scripts/ai_usage_report.py) 단위 테스트."""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys

from ai_usage_report import (
    KST,
    format_progress_bar,
    format_reset_time_kst,
    handle_claude_statusline,
    handle_hook_event,
    render_watch_snapshot,
)


def _write_jsonl(path: Path, records: list[dict[str, object]]) -> None:
    """딕셔너리 목록을 JSONL 파일로 저장한다."""
    text = "\n".join(json.dumps(item, ensure_ascii=False) for item in records) + "\n"
    path.write_text(text, encoding="utf-8")


def test_codex_turn_and_session_with_five_hour_limit(tmp_path: Path) -> None:
    """Codex 훅이 세션 누적·이번 턴 증가분 토큰과 5시간 한도를 정확히 계산하는지 검증한다."""
    # Given: 세션 시작(6%) -> 턴 시작(10%) -> 턴 종료(12%) 기록을 담은 Codex JSONL 준비
    sessions_root = tmp_path / "codex_sessions" / "2027" / "01" / "02"
    sessions_root.mkdir(parents=True)
    session_file = sessions_root / "rollout-2027-01-02-sess01.jsonl"
    reset_epoch = int(datetime(2027, 1, 2, 15, 22, tzinfo=KST).timestamp())
    now = datetime(2027, 1, 2, 13, 30, tzinfo=KST)
    git_dir = tmp_path / ".git"
    git_dir.mkdir()

    records_before = [
        {
            "type": "event_msg",
            "ordinal": 10,
            "payload": {
                "type": "token_count",
                "info": {
                    "total_token_usage": {
                        "input_tokens": 100_000,
                        "cached_input_tokens": 80_000,
                        "output_tokens": 1_000,
                    }
                },
                "rate_limits": {
                    "primary": {"used_percent": 6.0, "resets_at": reset_epoch}
                },
            },
        },
        {
            "type": "event_msg",
            "ordinal": 20,
            "payload": {
                "type": "token_count",
                "info": {
                    "total_token_usage": {
                        "input_tokens": 700_000,
                        "cached_input_tokens": 650_000,
                        "output_tokens": 6_000,
                    }
                },
                "rate_limits": {
                    "primary": {"used_percent": 10.0, "resets_at": reset_epoch}
                },
            },
        },
    ]
    _write_jsonl(session_file, records_before)

    # When: 턴 시작 훅 실행 후 새 토큰 기록을 추가하고 종료 훅 실행
    start_res = handle_hook_event(
        "codex",
        "start",
        {"session_id": "sess01"},
        git_dir=git_dir,
        codex_sessions_root=tmp_path / "codex_sessions",
        now=now,
    )
    records_after = records_before + [
        {
            "type": "event_msg",
            "ordinal": 30,
            "payload": {
                "type": "token_count",
                "info": {
                    "total_token_usage": {
                        "input_tokens": 808_302,
                        "cached_input_tokens": 752_249,
                        "output_tokens": 8_070,
                    }
                },
                "rate_limits": {
                    "primary": {"used_percent": 12.0, "resets_at": reset_epoch}
                },
            },
        }
    ]
    _write_jsonl(session_file, records_after)
    stop_res = handle_hook_event(
        "codex",
        "stop",
        {"session_id": "sess01"},
        git_dir=git_dir,
        codex_sessions_root=tmp_path / "codex_sessions",
        now=now,
    )

    # Then: systemMessage와 .git/ai-usage-last.md에 턴/세션 토큰 및 5시간 한도가 모두 반영된다
    assert start_res == {}
    msg = stop_res["systemMessage"]
    assert "108,302" in msg
    assert "808,302" in msg
    assert "64,123" in msg
    assert "세션 시작   6%  █░░░░░░░░░░░░░░░░░░░" in msg
    assert "턴 시작    10%  ██░░░░░░░░░░░░░░░░░░" in msg
    assert "현재       12%  ██░░░░░░░░░░░░░░░░░░" in msg
    assert "이번 턴 약 2%p · 세션 누적 약 6%p" in msg
    assert "남은 한도 88%" in msg
    assert "오늘 오후 3시 22분" in msg
    saved_md = (git_dir / "ai-usage-last.md").read_text(encoding="utf-8")
    assert "| 총 토큰 | 110,372 | 816,372 |" in saved_md


def test_claude_code_deduplicates_streamed_messages_and_marks_limit_na(
    tmp_path: Path,
) -> None:
    """Claude Code 훅이 동일 message.id 중복 합산을 막고 5시간 한도 미제공을 표시하는지 검증한다."""
    # Given: 이전 턴 1건과 이번 턴의 스트리밍 중복 2건이 들어 있는 Claude JSONL 준비
    transcript = tmp_path / "claude_session.jsonl"
    git_dir = tmp_path / ".git"
    git_dir.mkdir()
    before_records = [
        {
            "message": {
                "id": "msg_01",
                "usage": {
                    "input_tokens": 100,
                    "cache_creation_input_tokens": 1_000,
                    "cache_read_input_tokens": 500,
                    "output_tokens": 200,
                },
            }
        }
    ]
    _write_jsonl(transcript, before_records)

    # When: start 훅 후 동일 id(msg_02)의 중간/최종 스트리밍 로그를 추가하고 stop 훅 실행
    handle_hook_event(
        "claude", "start", {"transcript_path": str(transcript)}, git_dir=git_dir
    )
    after_records = before_records + [
        {
            "message": {
                "id": "msg_02",
                "usage": {
                    "input_tokens": 50,
                    "cache_creation_input_tokens": 0,
                    "cache_read_input_tokens": 2_000,
                    "output_tokens": 100,
                },
            }
        },
        {
            "message": {
                "id": "msg_02",
                "usage": {
                    "input_tokens": 50,
                    "cache_creation_input_tokens": 0,
                    "cache_read_input_tokens": 2_000,
                    "output_tokens": 300,
                },
            }
        },
    ]
    _write_jsonl(transcript, after_records)
    stop_res = handle_hook_event(
        "claude", "stop", {"transcript_path": str(transcript)}, git_dir=git_dir
    )

    # Then: msg_02는 최종 usage(출력 300)만 1회 반영되고 5시간 한도 미제공 안내가 포함된다
    msg = stop_res["systemMessage"]
    assert "Claude Code" in msg
    assert "2,050" in msg
    assert "3,650" in msg
    assert "300" in msg
    assert "500" in msg
    assert "5시간 한도 데이터를 제공하지 않습니다" in msg


def test_antigravity_skips_tool_call_steps_and_deduplicates_final_step(
    tmp_path: Path,
) -> None:
    """Antigravity 훅이 도구 호출 중간 단계를 건너뛰고 최종 응답에만 user_markdown을 1회 반환하는지 검증한다."""
    # Given: 이전 턴 완료 상태의 Antigravity transcript.jsonl 준비
    transcript = tmp_path / "transcript.jsonl"
    git_dir = tmp_path / ".git"
    git_dir.mkdir()
    records: list[dict[str, object]] = [
        {
            "step_index": 1,
            "type": "PLANNER_RESPONSE",
            "input_tokens": 1_000,
            "cache_read_tokens": 0,
            "output_tokens": 200,
        }
    ]
    _write_jsonl(transcript, records)

    # When: invocationNum=0 start -> tool_calls가 있는 중간 stop -> invocationNum=1 start -> 최종 stop -> 재호출
    handle_hook_event(
        "antigravity",
        "start",
        {"transcriptPath": str(transcript), "invocationNum": 0},
        git_dir=git_dir,
    )
    records.append(
        {
            "step_index": 3,
            "type": "PLANNER_RESPONSE",
            "input_tokens": 500,
            "cache_read_tokens": 1_200,
            "output_tokens": 100,
            "tool_calls": [{"name": "run_command"}],
        }
    )
    _write_jsonl(transcript, records)
    mid_res = handle_hook_event(
        "antigravity",
        "stop",
        {"transcriptPath": str(transcript), "invocationNum": 0},
        git_dir=git_dir,
    )
    handle_hook_event(
        "antigravity",
        "start",
        {"transcriptPath": str(transcript), "invocationNum": 1},
        git_dir=git_dir,
    )
    records.append(
        {
            "step_index": 5,
            "type": "PLANNER_RESPONSE",
            "input_tokens": 300,
            "cache_read_tokens": 1_800,
            "output_tokens": 400,
        }
    )
    _write_jsonl(transcript, records)
    final_res = handle_hook_event(
        "antigravity",
        "stop",
        {"transcriptPath": str(transcript), "invocationNum": 1},
        git_dir=git_dir,
    )
    dup_res = handle_hook_event(
        "antigravity",
        "stop",
        {"transcriptPath": str(transcript), "invocationNum": 1},
        git_dir=git_dir,
    )

    # Then: 중간 단계와 중복 호출은 빈 딕셔너리이고, 최종 단계만 user_markdown에 턴/세션 합계를 출력한다
    assert mid_res == {}
    assert dup_res == {}
    user_md = final_res["injectSteps"][0]["systemMessage"]["metadata"]["user_markdown"]
    assert "### 토큰 사용량 (Antigravity)" in user_md
    assert "| 입력 토큰 | 3,800 | 4,800 |" in user_md
    assert "| 입력 중 캐시 재사용 | 3,000 | 3,000 |" in user_md
    assert "| 출력 토큰 | 500 | 700 |" in user_md
    assert "| 캐시 제외 토큰 | 1,300 | 2,500 |" in user_md


def test_progress_bar_reset_time_and_cli_fail_open() -> None:
    """진행 막대·KST 시각 포맷과 잘못된 stdin 입력 시 fail-open(종료 코드 0)을 검증한다."""
    # Given: 경계값 백분율, 내일 초기화 시각, 깨진 JSON 표준 입력 준비
    now = datetime(2027, 1, 2, 23, 0, tzinfo=KST)
    tomorrow_epoch = int(datetime(2027, 1, 3, 1, 5, tzinfo=KST).timestamp())
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "ai_usage_report.py"

    # When: 포맷 함수와 CLI(깨진 JSON 입력)를 실행
    bar_6 = format_progress_bar(6.0)
    bar_100 = format_progress_bar(120.0)
    reset_str = format_reset_time_kst(tomorrow_epoch, now=now)
    cli = subprocess.run(
        [sys.executable, str(script_path), "--agent", "codex", "--event", "stop"],
        input="{broken json",
        capture_output=True,
        text=True,
        check=False,
    )

    # Then: 포맷이 정확하고 CLI는 예외 없이 '{}'과 종료 코드 0을 반환한다
    assert bar_6 == "█░░░░░░░░░░░░░░░░░░░"
    assert bar_100 == "████████████████████"
    assert reset_str == "내일 오전 1시 05분"
    assert cli.returncode == 0
    assert cli.stdout.strip() == "{}"


def test_claude_statusline_caches_five_hour_limit_and_watch_renders_history(
    tmp_path: Path,
) -> None:
    """Claude statusLine 캐시로 5시간 한도가 표시되고 --watch 화면에 최근 이력이 출력되는지 검증한다."""
    # Given: Claude 트랜스크립트와 세션 시작(15%) -> 종료(20%) statusLine 페이로드 준비
    transcript = tmp_path / "claude_limit.jsonl"
    git_dir = tmp_path / ".git"
    git_dir.mkdir()
    now = datetime(2027, 1, 2, 13, 40, tzinfo=KST)
    reset_epoch = int(datetime(2027, 1, 2, 17, 10, tzinfo=KST).timestamp())
    _write_jsonl(
        transcript,
        [
            {
                "message": {
                    "id": "m1",
                    "usage": {
                        "input_tokens": 100,
                        "cache_creation_input_tokens": 0,
                        "cache_read_input_tokens": 400,
                        "output_tokens": 50,
                    },
                }
            }
        ],
    )
    status_start = {
        "session_id": "claude-sess-1",
        "rate_limits": {"five_hour": {"used_percentage": 15.0, "resets_at": reset_epoch}},
    }
    status_end = {
        "session_id": "claude-sess-1",
        "rate_limits": {"five_hour": {"used_percentage": 20.0, "resets_at": reset_epoch}},
    }
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "ai_usage_report.py"

    # When: statusLine 시작 -> start 훅 -> statusLine 갱신 -> stop 훅 -> watch 스냅샷 및 CLI statusline 실행
    handle_claude_statusline(
        json.dumps(status_start), status_start, git_dir=git_dir, forward_to_orca=False
    )
    handle_hook_event(
        "claude",
        "start",
        {"session_id": "claude-sess-1", "transcript_path": str(transcript)},
        git_dir=git_dir,
        now=now,
    )
    handle_claude_statusline(
        json.dumps(status_end), status_end, git_dir=git_dir, forward_to_orca=False
    )
    stop_res = handle_hook_event(
        "claude",
        "stop",
        {"session_id": "claude-sess-1", "transcript_path": str(transcript)},
        git_dir=git_dir,
        now=now,
    )
    watch_text = render_watch_snapshot(git_dir)
    status_cli = subprocess.run(
        [sys.executable, str(script_path), "--agent", "claude", "--event", "statusline"],
        input="{}",
        capture_output=True,
        text=True,
        check=False,
    )

    # Then: Claude 5시간 한도와 watch 이력이 표시되고 statusline CLI stdout은 비어 있다
    msg = stop_res["systemMessage"]
    assert "세션 시작  15%  ███░░░░░░░░░░░░░░░░░" in msg
    assert "현재       20%  ████░░░░░░░░░░░░░░░░" in msg
    assert "이번 턴 약 5%p · 세션 누적 약 5%p" in msg
    assert "남은 한도 80%" in msg
    assert "오늘 오후 5시 10분" in msg
    assert "[최근 기록]" in watch_text
    assert "[Claude Code]" in watch_text
    assert "5h 20%" in watch_text
    assert status_cli.returncode == 0
    assert status_cli.stdout == ""
