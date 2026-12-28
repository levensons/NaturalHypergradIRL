import argparse
import shlex
import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from mlflow.entities import Metric, Param
from mlflow.tracking import MlflowClient

ROOT = Path(__file__).resolve().parents[2] / "mlflow"


def sqlite_uri(path: Path) -> str:
    return f"sqlite:///{path.resolve()}"


def copy_run(src: sqlite3.Connection, dst: MlflowClient, experiment_id: str, run: sqlite3.Row, db: Path) -> None:
    old_id = run["run_uuid"]
    tags = dict(src.execute("SELECT key, value FROM tags WHERE run_uuid = ?", (old_id,)))
    name = tags.pop("mlflow.runName", None) or run["name"] or old_id
    tags.update(source_job_id=db.parent.name, source_run_id=old_id, source_database=db.relative_to(ROOT).as_posix())
    new_run = dst.create_run(experiment_id, run_name=name, start_time=run["start_time"], tags=tags)
    run_id = new_run.info.run_id

    params = src.execute("SELECT key, value FROM params WHERE run_uuid = ?", (old_id,))
    while rows := params.fetchmany(100):
        dst.log_batch(run_id, params=[Param(row["key"], row["value"]) for row in rows], synchronous=True)

    query = "SELECT key, value, timestamp, step, is_nan FROM metrics WHERE run_uuid = ? ORDER BY step, timestamp"
    metrics = src.execute(query, (old_id,))
    while rows := metrics.fetchmany(1000):
        batch = [
            Metric(row["key"], float("nan") if row["is_nan"] else row["value"], row["timestamp"], row["step"])
            for row in rows
        ]
        dst.log_batch(run_id, metrics=batch, synchronous=True)

    if run["status"] in {"FINISHED", "FAILED", "KILLED"}:
        dst.set_terminated(run_id, status=run["status"], end_time=run["end_time"])
    print(f"  {db.parent.name}: {name}", flush=True)


def merge_mlflow(root: Path, target: Path, overwrite: bool = False) -> None:
    if target.exists() and not overwrite:
        raise FileExistsError(f"{target} already exists. Use --overwrite to replace it.")

    # Skip merged databases at mlflow/mlflow.db and mlflow/<env>/mlflow.db.
    databases = sorted(db for db in root.rglob("mlflow.db") if db.parent != ROOT and db.parent.parent != ROOT)
    if not databases:
        raise FileNotFoundError(f"No source databases found in {root}")

    experiments = {}
    total_runs = 0
    # Build on the same filesystem so a failed merge leaves the previous database intact.
    with TemporaryDirectory(dir=target.parent, prefix=".merge-") as tmp:
        staging = Path(tmp) / "staging.db"
        dst = MlflowClient(tracking_uri=sqlite_uri(staging))

        for db in databases:
            experiment = db.parent.parent.relative_to(ROOT).as_posix()
            print(f"Reading: {db.relative_to(ROOT)}", flush=True)
            if experiment not in experiments:
                experiments[experiment] = dst.create_experiment(experiment)

            with closing(sqlite3.connect(f"{db.resolve().as_uri()}?mode=ro", uri=True)) as src:
                src.row_factory = sqlite3.Row
                for run in src.execute("SELECT * FROM runs WHERE lifecycle_stage = 'active'"):
                    copy_run(src, dst, experiments[experiment], run, db)
                    total_runs += 1

        with closing(sqlite3.connect(staging)) as conn:
            if conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0]:
                raise RuntimeError("Could not checkpoint the merged database.")

        if any(Path(f"{target}{suffix}").exists() for suffix in ("-wal", "-shm", "-journal")):
            raise RuntimeError(f"Close MLflow UI and other clients using {target} before replacing it.")
        if overwrite:
            staging.replace(target)
        else:
            target.hardlink_to(staging)

    print(f"\nDatabases: {len(databases)} | Experiments: {len(experiments)} | Runs: {total_runs}")
    print(f"Output: {target}")
    print(f"\nmlflow ui --backend-store-uri {shlex.quote(sqlite_uri(target))} --port 5000")


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge per-job MLflow databases into mlflow/[<env>/]mlflow.db.")
    parser.add_argument("--env", help="Environment directory, e.g. hopper")
    parser.add_argument("--experiment", help="Experiment directory, e.g. ml_irl/inner_steps_grid")
    parser.add_argument("--overwrite", action="store_true", help="Replace the existing database after merging")
    args = parser.parse_args()

    if args.env and (Path(args.env).name != args.env or args.env == ".."):
        parser.error("--env must be a single directory name")

    output_dir = ROOT / args.env if args.env else ROOT
    root = output_dir / args.experiment if args.experiment else output_dir
    merge_mlflow(root, output_dir / "mlflow.db", overwrite=args.overwrite)


if __name__ == "__main__":
    main()
