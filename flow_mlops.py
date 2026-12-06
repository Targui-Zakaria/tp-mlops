import json
import math
import os
import subprocess
import sys
from pathlib import Path

import yaml
from prefect import flow, get_run_logger, task
from src.flow_xai import controler, expliquer

ROOT = Path(__file__).resolve().parent


@task(retries=2, retry_delay_seconds=10)
def rejouer_pipeline():
    env = os.environ.copy()
    env.setdefault("DVC_SITE_CACHE_DIR", str(ROOT / ".dvc" / "tmp" / "site-cache"))
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env["PATH"]
    result = subprocess.run(
        [sys.executable, "-m", "dvc", "repro"],
        cwd=ROOT, env=env, capture_output=True, text=True, errors="replace",
    )
    logger = get_run_logger()
    if result.stdout.strip():
        logger.info("%s", result.stdout.strip())
    if result.returncode:
        raise RuntimeError(f"DVC a renvoye le code {result.returncode}\n{result.stderr.strip()}")


@task
def lire_metriques():
    return json.loads((ROOT / "reports/metrics.json").read_text(encoding="utf-8"))


@task
def valider(metriques):
    params = yaml.safe_load((ROOT / "params.yaml").read_text(encoding="utf-8-sig"))
    seuil = float(params["validation"]["seuil_f1"])
    f1 = float(metriques["f1"])
    if not math.isfinite(f1) or f1 < seuil:
        raise ValueError(f"F1 {f1} < seuil {seuil} ou invalide : modele refuse")
    get_run_logger().info("F1 %s >= %s : modele accepte", f1, seuil)


@task
def notifier(metriques):
    get_run_logger().info("NOTIFICATION equipe : nouveau modele F1=%s", metriques["f1"])


@flow(name="reentrainement-fraude", log_prints=True)
def reentrainement():
    rejouer_pipeline()
    metriques = lire_metriques()
    valider(metriques)
    controler(expliquer(ROOT / "models/model.pkl", ROOT / "data/transactions.csv"))
    notifier(metriques)


if __name__ == "__main__":
    reentrainement()
