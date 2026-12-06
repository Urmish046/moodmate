"""Download large weight files (>100 MB, not stored in Git) from Google Drive."""
import json
from pathlib import Path

import gdown

LINKS = Path("scripts/weights_links.json")


def main():
    links = json.load(open(LINKS))
    for name, info in links.items():
        dst = Path(info["path"])
        if dst.exists():
            print(f"{name}: already present ({dst})")
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        print(f"{name}: downloading ...")
        gdown.download(id=info["drive_id"], output=str(dst), quiet=False)


if __name__ == "__main__":
    main()
