"""독립 실행 프로그램의 표준 로깅 설정."""

import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path


def setup_logging() -> None:
    """진입점에서 한 번 호출한다. 외부에서 설정한 핸들러는 그대로 둔다."""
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
