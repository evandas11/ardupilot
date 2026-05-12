"""pytest conftest – add Tools/ to sys.path so 'rustpilot' is importable."""
import sys
import os

# Tools/ directory (parent of rustpilot package)
_tools_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if _tools_dir not in sys.path:
    sys.path.insert(0, _tools_dir)
