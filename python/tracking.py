"""MLflow helpers: all runs go to one store at the repo root (mlflow.db + mlruns/)."""
from pathlib import Path

import mlflow

ROOT = Path(__file__).resolve().parent.parent
DB_FILE = ROOT / 'mlflow.db'
ARTIFACT_DIR = ROOT / 'mlruns'


def start_experiment(name):
    # Absolute paths so the store is the same whichever folder a script runs from
    mlflow.set_tracking_uri('sqlite:///' + DB_FILE.as_posix())
    if mlflow.get_experiment_by_name(name) is None:
        mlflow.create_experiment(name, artifact_location=ARTIFACT_DIR.as_uri())
    mlflow.set_experiment(name)


def flatten(d, prefix=''):
    # {'data': {'seed': 42}} -> {'data.seed': 42}; lists become strings
    out = {}
    for k, v in d.items():
        key = prefix + str(k)
        if isinstance(v, dict):
            out.update(flatten(v, key + '.'))
        else:
            out[key] = str(v)
    return out


def log_settings(p):
    # Log the whole params.yaml as run parameters
    mlflow.log_params(flatten(p))


def run_label(p):
    # Short default run name, e.g. 'light_heavy-h25-P_nom_L_up'
    inputs = '_'.join(p['features']['extra_inputs'])
    return f"{p['data']['load_sampling']}-h{max(p['data']['harmonics'])}-{inputs}"
