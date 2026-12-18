from pathlib import Path


def model_directory(model_id: str, revision: str) -> Path:
    return Path(__file__).parent / "weights" / (model_id.replace("/", "--") + "--" + revision[:12])
