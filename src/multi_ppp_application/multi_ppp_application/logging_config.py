"""독립 실행 프로그램의 표준 로깅 설정."""

import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path


def setup_logging() -> None:
    """프로그램이 남기는 기록(로그)의 형식과 저장 위치를 정한다.

    프로그램을 시작할 때 한 번 호출한다. 이미 설정된 로그가 있으면 그대로 둔다.
    환경변수 `PPP_LOG_LEVEL`로 남길 기록의 중요도를, `PPP_LOG_FILE`로 저장할 파일을 정한다.

    Raises:
        SystemExit: `PPP_LOG_LEVEL`이 `INFO`나 `DEBUG` 같은 정해진 이름이 아니어서
            프로그램을 끝내는 경우.
    """
    if logging.getLogger().handlers:
        return
    level = os.getenv('PPP_LOG_LEVEL', 'INFO').upper()
    if level not in logging.getLevelNamesMapping():
        raise SystemExit(f'Invalid PPP_LOG_LEVEL: {level}')
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if filename := os.getenv('PPP_LOG_FILE'):
        path = Path(filename)
        path.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(
            RotatingFileHandler(path, maxBytes=10 * 1024 * 1024, backupCount=5, encoding='utf-8')
        )
    logging.basicConfig(
        level=level,
        format='%(asctime)s [%(levelname)s] [%(module)s] %(message)s',
        handlers=handlers,
    )
