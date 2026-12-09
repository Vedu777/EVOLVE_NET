"""Launch the EVOLVE-NET compute worker from the repository root."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.app.worker import run_worker

if __name__ == "__main__":
    run_worker()
