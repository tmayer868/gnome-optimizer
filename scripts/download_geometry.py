"""Fetch and verify the original Geo-FNO Airfoil and Pipe arrays using curl."""

import argparse
import hashlib
from pathlib import Path
import subprocess


DATA = Path(__file__).resolve().parents[1] / "experiments" / "data"
# Google Drive IDs and SHA-256 digests of the Geo-FNO files used for these runs.
FILES = [
    ("airfoil/NACA_Cylinder_X.npy", "16EY0obqsccypaDFVY0wlsXX73SlD5TMy",
     "23902420694ba8552e427480aa6b26c08ea4e7e0b2454ee83cd9e1d29060f35f"),
    ("airfoil/NACA_Cylinder_Y.npy", "1rJUPtIhTAsG8TQnqV5mljjgQlyz0NJvJ",
     "710c77e42c3fe49edcfc951b59693511e12f5491f9dcb77a506f395178481155"),
    ("airfoil/NACA_Cylinder_Q.npy", "1AjW0t0YolY680J6xTQJ_g5bqTSJAZDZc",
     "f79dfdaa3be95a5183981531e59b5a372cf3dd69986109f45426b3eb5410c58c"),
    ("pipe/Pipe_X.npy", "1_FS-9Z1eZ3BmlDvANB7Y4-auwxwNnhnY",
     "2ef591a0e3d69a54705a89fc656042bfe2a36abd387de5f24afeebd747527b6b"),
    ("pipe/Pipe_Y.npy", "1ZjB4kEauqViMmz18ZfVaMpiuFhgZtRDX",
     "2d140fb1293bb9f87aaf41424ec857e0e89b7925efbf50382f825602473c3ccb"),
    ("pipe/Pipe_Q.npy", "1Yj1EOYwCYBhlURISNHqvE3atVLDS_Jmp",
     "d1ed4458cfb47e490b3b2487deceb36e516449eca2566d22ef6e8b31492ae223"),
]


def verify(path, expected):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {path}. Check the file and move it aside before retrying.")


def download(path, file_id, checksum):
    if path.exists():
        verify(path, checksum)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".npy.part")
        url = f"https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t"
        subprocess.run(["curl", "--fail", "--location", "--retry", "3", "--continue-at", "-",
                        "--output", str(partial), url], check=True)
        verify(partial, checksum)
        partial.rename(path)
    print(f"Verified {path}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", nargs="?", choices=["airfoil", "pipe", "both"], default="both")
    args = parser.parse_args()
    for name, file_id, checksum in FILES:
        if args.dataset == "both" or Path(name).parent.name == args.dataset:
            download(DATA / name, file_id, checksum)
