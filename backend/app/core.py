"""Small centralized runtime settings and reproducibility helpers."""
from dataclasses import dataclass
import logging
import os
import random
import torch
from pathlib import Path


def load_env_file(path=".env"):
    """Load simple KEY=VALUE lines without overriding process environment."""
    env_path=Path(path)
    if not env_path.is_file(): return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line=line.strip()
        if not line or line.startswith("#") or "=" not in line: continue
        key,value=line.split("=",1)
        os.environ.setdefault(key.strip(),value.strip().strip("\"'"))


@dataclass(frozen=True)
class Settings:
    artifact_dir: str = "artifacts"
    experiment_dir: str = "experiments"
    device: str = "auto"
    seed: int = 0

    @classmethod
    def from_env(cls):
        load_env_file()
        return cls(artifact_dir=os.getenv("EVOLVE_ARTIFACT_DIR") or None,
                   experiment_dir=os.getenv("EVOLVE_EXPERIMENT_DIR", "experiments"),
                   device=os.getenv("EVOLVE_DEVICE", "auto"),
                   seed=int(os.getenv("EVOLVE_SEED", "0")))


def configure_logging(level=logging.INFO):
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def seed_everything(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
