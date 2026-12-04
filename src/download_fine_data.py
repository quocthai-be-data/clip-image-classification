"""
Tải bộ dữ liệu Fine-grained chính thức cho Giai đoạn P3 (CV-09 - Trần Đăng Khoa):
1. Oxford Flowers 102 (VGG Oxford: 102flowers.tgz, imagelabels.mat, setid.mat)
   + Bản chia chuẩn CoOp (split_zhou_OxfordFlowers.json)
2. FGVC-Aircraft 2013b (VGG Oxford: fgvc-aircraft-2013b-annotations.tar.gz & fgvc-aircraft-2013b.tar.gz)

Chạy:
    python src/download_fine_data.py --mode meta
    python src/download_fine_data.py --mode images
    python src/download_fine_data.py --mode all
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path


FLOWERS_URLS = {
    "imagelabels.mat": (
        ["https://www.robots.ox.ac.uk/~vgg/data/flowers/102/imagelabels.mat"],
        "e0620be6f572b9609742df49c70aed4d",
    ),
    "setid.mat": (
        ["https://www.robots.ox.ac.uk/~vgg/data/flowers/102/setid.mat"],
        "a5357ecc9cb78c4bef273ce3793fc85c",
    ),
    "split_zhou_OxfordFlowers.json": (
        [
            "https://drive.google.com/uc?export=download&id=1Pp0sRXzZFZq15zVOzKjKBu4A9i01nozT",
            "https://huggingface.co/datasets/choisw0823/datasets/resolve/main/split_zhou_OxfordFlowers.json",
        ],
        None,
    ),
    "102flowers.tgz": (
        ["https://www.robots.ox.ac.uk/~vgg/data/flowers/102/102flowers.tgz"],
        "52808999861908f626f3c1f4e79d11fa",
    ),
}

AIRCRAFT_URLS = {
    "fgvc-aircraft-2013b-annotations.tar.gz": (
        ["https://www.robots.ox.ac.uk/~vgg/data/fgvc-aircraft/archives/fgvc-aircraft-2013b-annotations.tar.gz"],
        None,
    ),
    "fgvc-aircraft-2013b.tar.gz": (
        ["https://www.robots.ox.ac.uk/~vgg/data/fgvc-aircraft/archives/fgvc-aircraft-2013b.tar.gz"],
        None,
    ),
}


def md5sum(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(urls: list[str], dest: Path, expected_md5: str | None = None) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1000:
        if expected_md5 is None or md5sum(dest) == expected_md5:
            print(f"[SKIP] Đã có {dest} ({dest.stat().st_size:,} bytes)")
            return
        print(f"[WARN] MD5 không khớp cho {dest}, tải lại...")

    curl_bin = shutil.which("curl.exe") or shutil.which("curl")
    last_err = None
    for url in urls:
        print(f"[DOWN] {url} -> {dest}")
        tmp = dest.with_suffix(dest.suffix + ".part")
        try:
            if curl_bin:
                cmd = [
                    curl_bin,
                    "-fL",
                    "--retry",
                    "3",
                    "--retry-delay",
                    "2",
                    "-C",
                    "-",
                    "-o",
                    str(tmp),
                    url,
                ]
                subprocess.run(cmd, check=True)
            else:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as out:
                    shutil.copyfileobj(resp, out)

            if expected_md5 is not None:
                got = md5sum(tmp)
                if got != expected_md5:
                    tmp.unlink(missing_ok=True)
                    raise RuntimeError(f"MD5 sai cho {dest.name}: {got} != {expected_md5}")

            if dest.name.endswith(".json"):
                head = tmp.read_bytes()[:64].lstrip()
                if not head.startswith(b"{"):
                    tmp.unlink(missing_ok=True)
                    raise RuntimeError(f"Nội dung tải từ {url} không phải JSON hợp lệ!")

            tmp.replace(dest)
            print(f"[OK] Hoàn tất {dest} ({dest.stat().st_size:,} bytes)")
            return
        except Exception as e:
            last_err = e
            print(f"[RETRY] Lỗi từ {url}: {e}")

    raise RuntimeError(f"Không thể tải {dest.name}: {last_err}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--mode", choices=["meta", "images", "all"], default="all")
    args = parser.parse_args()

    fl_dir = args.data_dir / "flowers-102"
    ac_dir = args.data_dir / "fgvc-aircraft"

    if args.mode in ("meta", "all"):
        for fname in ("imagelabels.mat", "setid.mat", "split_zhou_OxfordFlowers.json"):
            urls, md5 = FLOWERS_URLS[fname]
            download_file(urls, fl_dir / fname, md5)
        urls, md5 = AIRCRAFT_URLS["fgvc-aircraft-2013b-annotations.tar.gz"]
        download_file(urls, ac_dir / "fgvc-aircraft-2013b-annotations.tar.gz", md5)

    if args.mode in ("images", "all"):
        urls, md5 = FLOWERS_URLS["102flowers.tgz"]
        download_file(urls, fl_dir / "102flowers.tgz", md5)
        urls, md5 = AIRCRAFT_URLS["fgvc-aircraft-2013b.tar.gz"]
        download_file(urls, ac_dir / "fgvc-aircraft-2013b.tar.gz", md5)


if __name__ == "__main__":
    sys.exit(main())
