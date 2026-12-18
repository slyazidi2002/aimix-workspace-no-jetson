"""Offline experimental companion. Source recordings are never written."""
import argparse
import json
import os
from pathlib import Path
import tempfile
from .api import analyze


def atomic_new_json(path, data):
    """Publish a new file atomically; refuse overwrite, including symlinks."""
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile('w',encoding='utf-8',dir=path.parent,prefix='.qc-',suffix='.tmp',delete=False) as stream:
        pending=Path(stream.name)
        try:
            json.dump(data,stream,indent=2,allow_nan=False);stream.write('\n');stream.flush();os.fsync(stream.fileno())
        except BaseException:
            pending.unlink(missing_ok=True);raise
    try: os.link(pending,path)
    finally: pending.unlink(missing_ok=True)


def read_object(path):
    if path is None:return None
    value=json.loads(Path(path).read_text())
    if not isinstance(value,dict):raise ValueError('Configuration must contain a JSON object')
    return value


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('recording',type=Path);p.add_argument('--json',type=Path,required=True)
    p.add_argument('--baseline-config',type=Path);p.add_argument('--experimental-config',type=Path)
    p.add_argument('--acquisition',type=Path)
    a=p.parse_args()
    if a.recording.resolve()==a.json.resolve():p.error('Output must differ from source recording')
    if a.json.exists() or a.json.is_symlink():p.error('Output exists; choose a new output file')
    try:
        result=analyze(a.recording,read_object(a.baseline_config),read_object(a.experimental_config),acquisition=read_object(a.acquisition))
        atomic_new_json(a.json,result)
    except (OSError,ValueError) as exc:p.error(str(exc))
    status=result['baseline'].get('status')
    return 0 if status=='MEASURED' else 2 if status=='UNSUPPORTED' else 1

if __name__=='__main__':raise SystemExit(main())
