"""Saídas reproduzíveis dos módulos experimentais (PNG, CSV, JSON)."""
from pathlib import Path
import csv
import json
import numpy as np


def folders(name, root=None):
    base = Path(root) if root is not None else Path(__file__).resolve().parents[1]/'results'
    target = base/name
    result = {sub:target/sub for sub in ('figures','tables','logs')}
    for path in result.values():
        path.mkdir(parents=True, exist_ok=True)
    return result


def png(fig, path, dpi=260):
    from matplotlib import pyplot as plt
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(path,dpi=dpi,bbox_inches='tight',facecolor='white')
    plt.close(fig)
    return path


def csv_write(path, rows):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    rows=list(rows)
    if not rows:
        raise ValueError(f'CSV sem linhas: {path}')
    fields=list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', newline='', encoding='utf-8') as f:
        writer=csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return path


def json_write(path, data):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    def serializable(obj):
        if isinstance(obj,np.ndarray): return obj.tolist()
        if isinstance(obj,np.generic): return obj.item()
        if isinstance(obj,Path): return str(obj)
        raise TypeError(f'Não serializável: {type(obj)}')
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=serializable)+'\n', encoding='utf-8')
    return path
