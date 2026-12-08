"""Download NASA's spacecraft 3D models for the dashboard. Run: uv run python dashboard/fetch_models.py

The GLBs (~20 MB) go to dashboard/assets/models/, which is gitignored.
"""
import urllib.request
from pathlib import Path

MODEL_DIR = Path(__file__).resolve().parent / "assets" / "models"

# One model per spacecraft. `credit` and `page` are shown in the spacecraft panel.
MODELS = {
    "SMAP": {
        "file": "SMAP.glb",
        "url": "https://smap.jpl.nasa.gov/rails/active_storage/blobs/redirect/"
               "eyJfcmFpbHMiOnsibWVzc2FnZSI6IkJBaHBBYjg9IiwiZXhwIjpudWxsLCJwdXIiOiJibG9iX2lkIn19"
               "--94e6b5cc7261c226a021c42791d21c520cbdc476/SMAP.glb",
        "credit": "NASA VTAD",
        "page": "https://smap.jpl.nasa.gov/resources/99/smap-3d-model",
    },
    "MSL": {
        "file": "24584_Curiosity_static.glb",
        "url": "https://assets.science.nasa.gov/content/dam/science/psd/mars/resources/gltf_files/"
               "24584_Curiosity_static.glb",
        "credit": "NASA/JPL-Caltech",
        "page": "https://science.nasa.gov/resource/curiosity-rover-3d-model/",
    },
}


def fetch(model, dest_dir=MODEL_DIR):
    """Download one model unless it is already there; check it is a binary glTF."""
    dest = dest_dir / model["file"]
    if dest.exists():
        print(f"have  {dest.name}")
        return dest
    dest_dir.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(model["url"], headers={"User-Agent": "tad-dashboard"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = resp.read()
    if data[:4] != b"glTF":
        raise ValueError(f"{model['url']} did not return a GLB file")
    tmp = dest.with_suffix(".part")
    tmp.write_bytes(data)
    tmp.rename(dest)
    print(f"saved {dest.name}  ({len(data) / 1e6:.1f} MB)")
    return dest


if __name__ == "__main__":
    for spec in MODELS.values():
        fetch(spec)
