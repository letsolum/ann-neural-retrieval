"""Run unchanged experiment entry points with a neutral machine identifier."""
import platform
import runpy
import socket
import sys
from pathlib import Path

if len(sys.argv) < 2:
    raise SystemExit('Usage: run_neutral.py SCRIPT [ARGS...]')
script = Path(sys.argv[1])
socket.gethostname = lambda: 'research-worker'
platform.node = lambda: 'research-worker'
sys.argv = [str(script), *sys.argv[2:]]
sys.path.insert(0, str(script.resolve().parent))
runpy.run_path(str(script), run_name='__main__')
