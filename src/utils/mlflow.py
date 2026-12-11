import argparse
import sqlite3
from contextlib import closing
from pathlib import Path

from mlflow.entities import Metric, Param
from mlflow.tracking import MlflowClient


ROOT = Path(__file__).resolve().parents[2] / "mlflow"


def sqlite_uri(path: Path) -> str:
    return f"sqlite:///{path.resolve()}"


def merge_mlflow(root: Path, target: Path) -> None:
    databases = sorted(root.rglob("mlflow.db"))

    if not databases:
        raise FileNotFoundError(f"No databases found in {root}")

    if target.exists():
        raise FileExistsError(target)

    dst = MlflowClient(tracking_uri=sqlite_uri(target))

    experiments = {}
    total_runs = 0

    for db in databases:
        experiment_name = db.parent.parent.relative_to(ROOT).as_posix()
        job_id = db.parent.name

        print(f"Reading: {db.relative_to(ROOT)}", flush=True)

        if experiment_name not in experiments:
            experiments[experiment_name] = dst.create_experiment(
                experiment_name
            )

        experiment_id = experiments[experiment_name]

        with closing(
            sqlite3.connect(
                f"{db.resolve().as_uri()}?mode=ro",
                uri=True,
            )
        ) as src:
            src.row_factory = sqlite3.Row

            runs = src.execute(
                "SELECT * FROM runs WHERE lifecycle_stage = 'active'"
            ).fetchall()

            for run in runs:
                old_id = run["run_uuid"]

                tags = dict(
                    src.execute(
                        "SELECT key, value FROM tags WHERE run_uuid = ?",
                        (old_id,),
                    ).fetchall()
                )

                run_name = (
                    tags.pop("mlflow.runName", None)
                    or run["name"]
                    or old_id
                )

                new_run = dst.create_run(
                    experiment_id=experiment_id,
                    run_name=run_name,
                    start_time=run["start_time"],
                    tags={
                        **tags,
                        "source_job_id": job_id,
                        "source_run_id": old_id,
                        "source_database": db.relative_to(ROOT).as_posix(),
                    },
                )

                new_id = new_run.info.run_id

                # Parameters
                params = [
                    Param(row["key"], row["value"])
                    for row in src.execute(
                        "SELECT key, value FROM params WHERE run_uuid = ?",
                        (old_id,),
                    )
                ]

                for i in range(0, len(params), 100):
                    dst.log_batch(
                        new_id,
                        params=params[i:i + 100],
                        synchronous=True,
                    )

                # Full metric history
                cursor = src.execute(
                    """
                    SELECT key, value, timestamp, step, is_nan
                    FROM metrics
                    WHERE run_uuid = ?
                    ORDER BY step, timestamp
                    """,
                    (old_id,),
                )

                while rows := cursor.fetchmany(1000):
                    metrics = [
                        Metric(
                            key=row["key"],
                            value=(
                                float("nan")
                                if row["is_nan"]
                                else row["value"]
                            ),
                            timestamp=row["timestamp"],
                            step=row["step"],
                        )
                        for row in rows
                    ]

                    dst.log_batch(
                        new_id,
                        metrics=metrics,
                        synchronous=True,
                    )

                # Run status
                if run["status"] in {"FINISHED", "FAILED", "KILLED"}:
                    dst.set_terminated(
                        new_id,
                        status=run["status"],
                        end_time=run["end_time"],
                    )

                total_runs += 1

                print(
                    f"  [{experiment_name}] "
                    f"{job_id}: {run_name}",
                    flush=True,
                )

    print(f"\nDatabases:   {len(databases)}")
    print(f"Experiments: {len(experiments)}")
    print(f"Runs:        {total_runs}")
    print(f"Output:      {target}")

    print(
        f'\nmlflow ui --backend-store-uri "{sqlite_uri(target)}" '
        "--port 5000"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", type=str, default=None)
    parser.add_argument("--experiment", type=str, default=None)
    args = parser.parse_args()

    parts = [
        part
        for part in (args.env, args.experiment)
        if part is not None
    ]

    root = ROOT.joinpath(*parts)

    name = "_".join(
        ["merged", *[part.replace("/", "_") for part in parts]]
    )

    target = ROOT / f"{name}.db"

    merge_mlflow(root, target)


if __name__ == "__main__":
    main()
