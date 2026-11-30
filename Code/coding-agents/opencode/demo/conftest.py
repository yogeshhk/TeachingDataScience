# Puts src/ on sys.path so the tests import mychatbot without `pip install -e .` (works from any folder).
import os
import sys

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)
