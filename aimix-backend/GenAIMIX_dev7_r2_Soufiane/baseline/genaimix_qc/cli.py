import argparse
import csv
import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path
from . import analyze, QCConfig
from .evidence import error_report


def same_file(a, b):
    return a.resolve()==b.resolve() or (a.exists() and b.exists() and a.samefile(b))


def validate_outputs(args):
    inputs=[p for p in (args.recording,args.config,args.acquisition) if p is not None]
    outputs=[p for p in (args.json,args.frames_csv) if p is not None]
    for output in outputs:
        if any(same_file(output,source) for source in inputs):
            raise ValueError('Output must not overwrite recording or configuration inputs')
    if len(outputs)==2 and same_file(*outputs):
        raise ValueError('JSON and CSV need distinct output paths')


@contextmanager
def atomic_text(path):
    path=path.resolve();path.parent.mkdir(parents=True,exist_ok=True)
    fd,name=tempfile.mkstemp(prefix='.qc-output-',suffix='.tmp',dir=path.parent)
    try:
        with os.fdopen(fd,'w',newline='') as f:
            yield f
            f.flush();os.fsync(f.fileno())
        os.replace(name,path)
    finally:
        if os.path.exists(name):os.unlink(name)


def main():
    p=argparse.ArgumentParser(description='GenAIMIX research technical QC; no clinical PASS/FAIL or rescan decisions')
    p.add_argument('recording',type=Path)
    p.add_argument('--json',type=Path,help='Output JSON, otherwise stdout')
    p.add_argument('--frames-csv',type=Path)
    p.add_argument('--config',type=Path,help='QCConfig JSON; optional experimental rules/protocol/calibration')
    p.add_argument('--acquisition',type=Path,help='Reported acquisition metadata JSON; preserves provenance')
    p.add_argument('--include-frames',action='store_true',help='Also keep all frame measurements in JSON')
    args=p.parse_args()
    try:
        validate_outputs(args)
    except (OSError,ValueError) as exc:
        print(json.dumps(error_report(exc,stage='output_configuration'),allow_nan=False))
        return 1
    try:
        config=json.loads(args.config.read_text()) if args.config else None
        acquisition=json.loads(args.acquisition.read_text()) if args.acquisition else None
        result=analyze(args.recording,config,acquisition=acquisition)
    except (OSError,ValueError) as exc:
        result=error_report(exc,stage='configuration')
    rows=[{'region':scope,**row} for scope,values in result.get('frame_measurements',{}).items() for row in values]
    try:
        if args.frames_csv:
            with atomic_text(args.frames_csv) as f:
                w=csv.DictWriter(f,fieldnames=list(rows[0]) if rows else ['region','frame_index','start_s'])
                w.writeheader();w.writerows(rows)
        if not args.include_frames:result.pop('frame_measurements',None)
        output=json.dumps(result,indent=2,allow_nan=False)+'\n'
        if args.json:
            with atomic_text(args.json) as f:f.write(output)
        else: print(output,end='')
    except (OSError,ValueError) as exc:
        print(json.dumps(error_report(exc,stage='write_output'),allow_nan=False))
        return 1
    return 1 if result['status'] in ('ERROR','PARTIAL') else 2 if result['status']=='UNSUPPORTED' else 0
