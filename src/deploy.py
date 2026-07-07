"""Deploy stub: promote model to models/production/ (Week 3 replaces this with a real service)."""
import shutil
from pathlib import Path

PROD_DIR = Path("models/production")


def deploy(model_path: str = "models/model.joblib") -> Path:
    PROD_DIR.mkdir(parents=True, exist_ok=True)
    dest = PROD_DIR / "model.joblib"
    shutil.copy(model_path, dest)
    print(f"Promoted {model_path} -> {dest}")
    return dest


if __name__ == "__main__":
    deploy()
