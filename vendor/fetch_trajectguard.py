"""Baixa o codigo vendorizado do TrajectGuard para vendor/TrajectGuard/.

Nao versionado no git (ver .gitignore) porque e codigo de terceiros sem
licenca declarada no repositorio original -- so vendorizado para reprodução
academica do calculo de risco, nunca modificado. Framework peer-reviewed de avaliacao de risco
de privacidade para Multiple Aspect Trajectories: Gomes, F.O.; Pellungrini,
R.; Monreale, A.; Renso, C.; Martina, M. "TrajectGuard: A Comprehensive
Privacy-Risk Framework for Multiple-Aspects Trajectories." IEEE Access, 2024.

Pin no commit 21b837179df0def02611c8206d1852fd317fe762 (master, sem tags/
releases -- baixa o snapshot exato desse commit via a tarball do GitHub, nao
`git clone`, entao nao fica um .git aninhado dentro deste repositorio).
"""
from __future__ import annotations

import io
import shutil
import tarfile
import urllib.request
from pathlib import Path

REPO = "oliveiragomesphd/TrajectGuard"
COMMIT = "21b837179df0def02611c8206d1852fd317fe762"
URL = f"https://github.com/{REPO}/archive/{COMMIT}.tar.gz"

VENDOR_DIR = Path(__file__).resolve().parent
TARGET = VENDOR_DIR / "TrajectGuard"
MARKER = TARGET / "risk" / "riskassesment.py"


def fetch(force: bool = False) -> None:
    if MARKER.exists() and not force:
        print(f"TrajectGuard ja presente em {TARGET} -- pulando. Use --force para rebaixar.")
        return

    print(f"Baixando TrajectGuard @ {COMMIT[:10]} de {URL} ...")
    request = urllib.request.Request(URL, headers={"User-Agent": "nyc_input_matbuilder-fetch-vendor-script"})
    with urllib.request.urlopen(request, timeout=60) as resp:
        data = resp.read()

    if TARGET.exists():
        shutil.rmtree(TARGET)

    extract_root = f"TrajectGuard-{COMMIT}"
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tf:
        members = [m for m in tf.getmembers() if m.name.startswith(extract_root + "/")]
        tf.extractall(VENDOR_DIR, members=members, filter="data")
    (VENDOR_DIR / extract_root).rename(TARGET)

    if not MARKER.exists():
        raise RuntimeError(
            f"Extraido, mas {MARKER} nao apareceu -- a estrutura do repositorio pode ter mudado."
        )
    print(f"OK: TrajectGuard @ {COMMIT[:10]} em {TARGET}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="rebaixa mesmo se ja presente.")
    args = parser.parse_args()
    fetch(force=args.force)
