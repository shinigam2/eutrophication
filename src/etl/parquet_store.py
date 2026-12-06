from pathlib import Path
from tempfile import TemporaryDirectory

from filelock import FileLock
import pandas as pd


def save_download(path: Path, incoming: pd.DataFrame, *, keys, order, partial: bool) -> pd.DataFrame:
    """Сохраняет выгрузку, обновляя только полученные записи при частичной загрузке."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(path.with_name(f".{path.name}.lock"), timeout=30):
        if path.exists():
            if incoming.empty:
                return pd.read_parquet(path)
            if partial:
                incoming = pd.concat([pd.read_parquet(path), incoming], ignore_index=True)

        if not incoming.empty:
            incoming = incoming.drop_duplicates(subset=keys, keep="last").sort_values(order)

        with TemporaryDirectory(dir=path.parent) as directory:
            temporary = Path(directory) / path.name
            incoming.to_parquet(temporary, index=False)
            temporary.replace(path)
        return incoming
