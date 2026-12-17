"""Start the public app from the pinned Streamlit Cloud entry point."""

from pathlib import Path
from runpy import run_path
import sys

app_dir = Path(__file__).resolve().parents[1] / "app"
sys.path.insert(0, str(app_dir))
run_path(str(app_dir / "app.py"), run_name="__main__")
