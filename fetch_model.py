"""Load local original weights or download a verified public release asset."""
from pathlib import Path
import hashlib
import json
import os
import tempfile
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent


def ensure_model_weights():
    cfg = json.loads((ROOT / "model_source.json").read_text())
    target = ROOT / "distilbert" / "model.safetensors"
    def valid(path):
        if not path.is_file() or path.stat().st_size != cfg["size_bytes"]:
            return False
        with path.open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest() == cfg["sha256"]
    if valid(target):
        return target
    url = os.environ.get("JOBCHECK_MODEL_URL") or cfg["download_url"]
    if not url.startswith("https://"):
        raise RuntimeError("Place the original model.safetensors in distilbert/, or set the HTTPS release asset URL in model_source.json. See README.")
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as out:
            temp = Path(out.name)
            with urlopen(url, timeout=120) as response:
                while chunk := response.read(1024 * 1024):
                    out.write(chunk)
                    if out.tell() > cfg["size_bytes"]:
                        raise RuntimeError("Downloaded file exceeds expected model size.")
        if not valid(temp):
            raise RuntimeError("Model download failed SHA-256 or size verification. Check the release asset URL.")
        temp.replace(target)
        return target
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
