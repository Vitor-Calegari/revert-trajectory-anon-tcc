from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import time
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from comum.config import DATASETS_ROOT, PROJECT_ROOT
from comum.config import DOWNLOADS_ROOT as DOWNLOAD_CACHE_DIR

CHUNK_SIZE = 1024 * 1024


@dataclass(frozen=True)
class Dataset:
    name: str
    url: str
    md5: str
    size_bytes: int
    extract_to: Path
    marker: Path
    post_extract: Callable[[], None] | None = None


def _rename_nyc_matbuilder_input() -> None:
    extracted = DATASETS_ROOT / "input"
    target = DATASETS_ROOT / "nyc_matbuilder"
    if not extracted.exists():
        return
    if target.exists():
        shutil.rmtree(target)
    extracted.rename(target)


def _convert_foursquare_nyc() -> None:
    import pandas as pd

    raw_dir = DATASETS_ROOT / "foursquare_nyc" / "_raw"
    txt_path = raw_dir / "dataset_tsmc2014" / "dataset_TSMC2014_NYC.txt"
    out_path = DATASETS_ROOT / "foursquare_nyc" / "checkins_nyc.parquet"

    columns = [
        "user", "venue_id", "venue_category_id", "venue_category",
        "lat", "lon", "timezone_offset_min", "utc_time",
    ]
    df = pd.read_csv(txt_path, sep="\t", header=None, names=columns, encoding="latin-1")
    df["time"] = pd.to_datetime(df["utc_time"], format="%a %b %d %H:%M:%S %z %Y", utc=True)
    df = df.drop(columns=["utc_time"])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    shutil.rmtree(raw_dir, ignore_errors=True)
    print(f"[foursquare_nyc] convertido: {len(df)} check-ins de {df['user'].nunique()} usuarios -> {out_path}")


DATASETS = [
    Dataset(
        name="nyc_matbuilder",
        url="https://zenodo.org/api/records/15658129/files/nyc_input_matbuilder.zip/content",
        md5="30c4288e98425952219acb371c7fe40f",
        size_bytes=1_208_736_431,
        extract_to=DATASETS_ROOT,
        marker=DATASETS_ROOT / "nyc_matbuilder" / "raw_trajectories_nyc_matbuilder.parquet",
        post_extract=_rename_nyc_matbuilder_input,
    ),
    Dataset(
        name="foursquare_nyc",
        url="https://drive.google.com/uc?export=download&id=1VE67jfSN-GV6fkCfuyBEQJzk_qy-SfOk",
        md5="a9534dc06f0495b36f216017d2f47701",
        size_bytes=25_546_284,
        extract_to=DATASETS_ROOT / "foursquare_nyc" / "_raw",
        marker=DATASETS_ROOT / "foursquare_nyc" / "checkins_nyc.parquet",
        post_extract=_convert_foursquare_nyc,
    ),
]


def _human_mb(n: int) -> str:
    return f"{n / (1024 * 1024):.1f} MB"


def _md5sum(path: Path) -> str:
    digest = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


DOWNLOAD_MAX_RETRIES = 5
DOWNLOAD_RETRY_BACKOFF_S = 5


def _download_attempt(ds: Dataset, tmp: Path) -> str:
    digest = hashlib.md5()
    written = 0
    last_pct = -1
    request = urllib.request.Request(ds.url, headers={"User-Agent": "nyc_input_matbuilder-download-script"})
    with urllib.request.urlopen(request, timeout=60) as resp, open(tmp, "wb") as fh:
        while True:
            chunk = resp.read(CHUNK_SIZE)
            if not chunk:
                break
            fh.write(chunk)
            digest.update(chunk)
            written += len(chunk)
            pct = int(written * 100 / ds.size_bytes) if ds.size_bytes else 0
            if pct != last_pct:
                print(f"\r[{ds.name}] baixando... {pct}% ({_human_mb(written)}/{_human_mb(ds.size_bytes)})", end="", flush=True)
                last_pct = pct
    print()
    return digest.hexdigest()


def _download(ds: Dataset, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")

    last_error: Exception | None = None
    for attempt in range(1, DOWNLOAD_MAX_RETRIES + 1):
        try:
            checksum = _download_attempt(ds, tmp)
            break
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, ConnectionError) as e:
            last_error = e
            tmp.unlink(missing_ok=True)
            is_server_side = isinstance(e, urllib.error.HTTPError) and 500 <= e.code < 600
            is_retryable = is_server_side or isinstance(e, (urllib.error.URLError, TimeoutError, ConnectionError))
            if not is_retryable or attempt == DOWNLOAD_MAX_RETRIES:
                raise
            wait_s = DOWNLOAD_RETRY_BACKOFF_S * attempt
            print(f"[{ds.name}] tentativa {attempt}/{DOWNLOAD_MAX_RETRIES} falhou ({e}) -- tentando de novo em {wait_s}s...")
            time.sleep(wait_s)
    else:
        raise RuntimeError(f"[{ds.name}] esgotou {DOWNLOAD_MAX_RETRIES} tentativas") from last_error

    if checksum != ds.md5:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(
            f"[{ds.name}] checksum MD5 nao bate: esperado {ds.md5}, obtido {checksum} "
            f"-- download corrompido ou incompleto, rode de novo."
        )
    tmp.replace(dest)


def ensure_dataset(ds: Dataset, force: bool = False, keep_zip: bool = True) -> None:
    if ds.marker.exists() and not force:
        print(f"[{ds.name}] ja presente ({ds.marker}) -- pulando. Use --force para rebaixar.")
        return

    zip_path = DOWNLOAD_CACHE_DIR / f"{ds.name}.zip"
    need_download = force or not zip_path.exists()
    if not need_download:
        print(f"[{ds.name}] verificando zip em cache ({zip_path})...")
        need_download = _md5sum(zip_path) != ds.md5
        if need_download:
            print(f"[{ds.name}] zip em cache invalido/incompleto, rebaixando...")

    if need_download:
        print(f"[{ds.name}] baixando de {ds.url} ({_human_mb(ds.size_bytes)})...")
        _download(ds, zip_path)
    else:
        print(f"[{ds.name}] usando zip em cache (checksum OK).")

    print(f"[{ds.name}] extraindo para {ds.extract_to}...")
    ds.extract_to.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(ds.extract_to)

    if ds.post_extract is not None:
        ds.post_extract()

    if not keep_zip:
        zip_path.unlink(missing_ok=True)

    if not ds.marker.exists():
        raise RuntimeError(
            f"[{ds.name}] extraido, mas o arquivo esperado {ds.marker} nao apareceu -- "
            "a estrutura do zip pode ter mudado."
        )
    print(f"[{ds.name}] OK.")


KAGGLE_CREDS_PATH = PROJECT_ROOT / "kaggle.json"


ALL_DATASET_NAMES = [d.name for d in DATASETS] + ["porto_taxi", "sumo"]


PORTO_TAXI_DIR = DATASETS_ROOT / "porto_taxi"
PORTO_TAXI_MARKER = PORTO_TAXI_DIR / "raw_trajectories_porto_taxi.parquet"
PORTO_TAXI_KAGGLE_SLUG = "crailtap/taxi-trajectory"


def _convert_porto_taxi() -> None:
    import duckdb

    src_csv = str(PORTO_TAXI_DIR / "_raw" / "train.csv")
    con = duckdb.connect()
    con.execute("SET memory_limit='20GB'")
    con.execute("SET preserve_insertion_order=false")
    con.execute(f"""
        COPY (
            SELECT
                TAXI_ID AS "user",
                TRIP_ID AS traj_id,
                to_timestamp(TIMESTAMP + (u.idx - 1) * 15) AS time,
                u.point[1] AS lon,
                u.point[2] AS lat
            FROM read_csv('{src_csv}', header=true, columns={{
                'TRIP_ID':'VARCHAR','CALL_TYPE':'VARCHAR','ORIGIN_CALL':'VARCHAR','ORIGIN_STAND':'VARCHAR',
                'TAXI_ID':'BIGINT','TIMESTAMP':'BIGINT','DAY_TYPE':'VARCHAR','MISSING_DATA':'BOOLEAN','POLYLINE':'VARCHAR'
            }}) t,
            UNNEST(CAST(t.POLYLINE AS DOUBLE[][])) WITH ORDINALITY AS u(point, idx)
            WHERE NOT t.MISSING_DATA
              AND u.point[1] BETWEEN -9 AND -8 AND u.point[2] BETWEEN 40.9 AND 41.3
        ) TO '{PORTO_TAXI_MARKER.as_posix()}' (FORMAT PARQUET)
    """)
    n, users, trips = con.sql(
        f"SELECT count(*), count(distinct \"user\"), count(distinct traj_id) FROM read_parquet('{PORTO_TAXI_MARKER.as_posix()}')"
    ).fetchone()
    print(f"[porto_taxi] convertido: {n} pontos, {users} taxis, {trips} trajetorias -> {PORTO_TAXI_MARKER}")


def ensure_porto_taxi(force: bool = False) -> None:
    if PORTO_TAXI_MARKER.exists() and not force:
        print(f"[porto_taxi] ja presente ({PORTO_TAXI_MARKER}) -- pulando. Use --force para rebaixar.")
        return

    if shutil.which("kaggle") is None:
        raise RuntimeError("[porto_taxi] o CLI `kaggle` nao esta instalado (pip install kaggle).")
    if not KAGGLE_CREDS_PATH.exists() and not (os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY")):
        raise RuntimeError(
            f"[porto_taxi] credenciais do Kaggle nao encontradas em {KAGGLE_CREDS_PATH} -- "
            "gere um token em kaggle.com/settings (secao API, 'Create New Token') "
            f"e coloque o kaggle.json em {KAGGLE_CREDS_PATH}, ou exporte KAGGLE_USERNAME/KAGGLE_KEY."
        )

    raw_dir = PORTO_TAXI_DIR / "_raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    print(f"[porto_taxi] baixando {PORTO_TAXI_KAGGLE_SLUG} via Kaggle CLI...")
    kaggle_env = {**os.environ, "KAGGLE_CONFIG_DIR": str(PROJECT_ROOT)}
    subprocess.run(
        ["kaggle", "datasets", "download", "-d", PORTO_TAXI_KAGGLE_SLUG, "-p", str(raw_dir), "--unzip"],
        check=True, env=kaggle_env,
    )
    _convert_porto_taxi()


SUMO_BUNDLE_DIR = DOWNLOAD_CACHE_DIR / "sumo_bundle"
SUMO_DIR = DATASETS_ROOT / "sumo"
SUMO_MARKER = SUMO_DIR / "raw_trajectories_sumo.parquet"


def _verify_sumo_checksums() -> None:
    checksum_file = SUMO_BUNDLE_DIR / "checksums.sha256"
    failures = []
    missing_docs = []
    for line in checksum_file.read_text().splitlines():
        if not line.strip():
            continue
        expected, relative = line.split(maxsplit=1)
        relative = relative.strip()
        path = SUMO_BUNDLE_DIR / relative
        if not path.exists() and not relative.startswith("data/"):
            missing_docs.append(relative)
            continue
        digest = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(CHUNK_SIZE), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected:
            failures.append(relative)
    if missing_docs:
        print(f"[sumo] aviso: {len(missing_docs)} arquivo(s) fora de data/ ausentes no bundle: {missing_docs}")
    if failures:
        raise RuntimeError(f"[sumo] checksum SHA-256 nao bate em {len(failures)} arquivo(s): {failures[:5]}")


def ensure_sumo(force: bool = False) -> None:
    import duckdb

    if SUMO_MARKER.exists() and not force:
        print(f"[sumo] ja presente ({SUMO_MARKER}) -- pulando. Use --force para reconverter.")
        return
    if not SUMO_BUNDLE_DIR.exists():
        raise RuntimeError(
            f"[sumo] bundle nao encontrado em {SUMO_BUNDLE_DIR} -- "
            "o dataset nao tem URL publica; coloque a pasta sumo_bundle em dados/downloads/."
        )
    print("[sumo] validando checksums do bundle...")
    _verify_sumo_checksums()

    src_glob = (SUMO_BUNDLE_DIR / "data" / "source" / "parquet" / "scenario_day=*" / "*.parquet").as_posix()
    SUMO_DIR.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute("SET TimeZone='UTC'")
    con.execute(f"""
        COPY (
            SELECT
                pseudonym_id AS "user",
                trip_id AS traj_id,
                CAST(timezone('UTC', event_time) AS TIMESTAMP) AS time,
                longitude AS lon,
                latitude AS lat
            FROM read_parquet('{src_glob}', hive_partitioning=false)
            ORDER BY "user", time
        ) TO '{SUMO_MARKER.as_posix()}' (FORMAT PARQUET)
    """)
    n, users, trips = con.sql(
        f"SELECT count(*), count(distinct \"user\"), count(distinct traj_id) FROM read_parquet('{SUMO_MARKER.as_posix()}')"
    ).fetchone()
    print(f"[sumo] convertido: {n} pontos, {users} pseudonimos, {trips} viagens (dias combinados) -> {SUMO_MARKER}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--only", choices=ALL_DATASET_NAMES,
        help="baixa so um dataset especifico (padrao: todos).",
    )
    parser.add_argument("--force", action="store_true", help="rebaixa e reextrai mesmo se ja presente.")
    parser.add_argument(
        "--no-cache", action="store_true",
        help="apaga o .zip baixado apos extrair (por padrao fica em dados/downloads/ para reextracao rapida sem rebaixar).",
    )
    args = parser.parse_args()

    targets = [d for d in DATASETS if args.only is None or d.name == args.only]
    for ds in targets:
        ensure_dataset(ds, force=args.force, keep_zip=not args.no_cache)

    if args.only is None or args.only == "porto_taxi":
        ensure_porto_taxi(force=args.force)
    if args.only is None or args.only == "sumo":
        ensure_sumo(force=args.force)


if __name__ == "__main__":
    main()
