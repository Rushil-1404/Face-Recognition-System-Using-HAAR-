import csv
import os
import time
import logging
from typing import Optional

log = logging.getLogger(__name__)


class EventLogger:
    """Writes recognition/expression/liveness events to CSV."""

    def __init__(self, filepath: str):
        self._filepath = filepath
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        self._file_exists = os.path.isfile(filepath)
        self._fh = open(filepath, 'a', newline='', encoding='utf-8')
        self._writer = csv.DictWriter(self._fh, fieldnames=[
            'timestamp', 'identity', 'confidence', 'expression', 'expression_score', 'liveness'
        ])
        if not self._file_exists:
            self._writer.writeheader()
            self._fh.flush()

    def log(self, identity: str, confidence: float, expression: str = "",
            expression_score: float = 0.0, liveness: Optional[bool] = None):
        row = {
            'timestamp': time.strftime('%Y-%m-%dT%H:%M:%S'),
            'identity': identity,
            'confidence': f'{confidence:.4f}',
            'expression': expression,
            'expression_score': f'{expression_score:.4f}',
            'liveness': '' if liveness is None else ('live' if liveness else 'spoof'),
        }
        try:
            self._writer.writerow(row)
            self._fh.flush()
        except Exception as e:
            log.error("EventLogger write error: %s", e)

    def close(self):
        try:
            self._fh.close()
        except Exception:
            pass
