"""Numerical routines from run_pinn_response_f2.py."""

import json
from pathlib import Path
import time


def read(path):
    return json.loads(Path(path).read_text('utf-8'))


def write(path, value):
    Path(path).write_bytes((json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n').encode('utf-8'))


def utc():
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
