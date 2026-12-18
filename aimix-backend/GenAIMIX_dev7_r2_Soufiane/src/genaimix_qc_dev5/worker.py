"""Bounded after-save companion; no acquisition application integration is installed."""
import argparse
import copy
from concurrent.futures import Future, ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import sys
import tempfile
from threading import BoundedSemaphore
import time
import uuid
from genaimix_qc.worker import _run_child,sha256
from genaimix_qc.output_validation import validate_worker_report
from .api import from_report, _configuration, verify_report
from .cli import atomic_new_json, read_object


def _source_identity(recording):
    """Capture a stable completed-file identity; never modify the recording."""
    source=Path(recording).resolve(strict=True)
    if not source.is_file():raise ValueError('Recording must be a regular file')
    before=source.stat();digest=sha256(source);after=source.stat()
    identity=lambda st:[st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns]
    if identity(before)!=identity(after):
        raise RuntimeError('Recording changed while capturing queue identity; assessment withheld')
    return {'resolved_path':str(source),'sha256':digest,'stat':identity(after)}


def run_saved_sweep(recording,output_dir,*,sweep_id,completed=False,timeout=120,
                    baseline_config=None,experimental=None,acquisition=None,
                    _expected_source_identity=None):
    """Explicit completion and opaque sweep ID; timeout bounds child processing.

    Input hashing and output I/O are outside the child timeout. The API itself is
    synchronous; use AfterSaveQueue in a host application. No automatic repeats.
    The private expected identity binds queued work to submission-time file bytes;
    replacing a queued source is unavailable QC, not an acquisition diagnosis.
    """
    start=time.perf_counter()
    job={'job_schema_version':'1.0','sweep_id':sweep_id,'job_status':'NOT_SUBMITTED',
         'result':None,'result_path':None,'error':None,'input_unchanged':None,
         'clinical_pass_fail_enabled':False,'automatic_repeat_sweep':False}
    source=None;fingerprint=None
    try:
        if completed is not True:
            job['error']='Producer must confirm save completion and file closure.';return job
        if not isinstance(sweep_id,str) or not sweep_id.strip(): raise ValueError('Nonempty opaque sweep_id is required')
        if isinstance(timeout,bool) or not isinstance(timeout,(int,float)) or not math.isfinite(timeout) or timeout<=0:raise ValueError('Positive finite timeout required')
        source=Path(recording).resolve(strict=True)
        if not source.is_file():raise ValueError('Recording must be a regular file')
        identity=_source_identity(source)
        fingerprint=identity['sha256'];before=source.stat()
        if _expected_source_identity is not None and identity!=_expected_source_identity:
            job['input_unchanged']=False
            raise RuntimeError('Recording identity changed after queue submission; assessment withheld')
        folder=Path(output_dir).resolve();folder.mkdir(parents=True,exist_ok=True)
        output=folder/(uuid.uuid4().hex+'.multievidence.json')
        requested_exp=_configuration(experimental)
        with tempfile.TemporaryDirectory(prefix='.multievidence-',dir=folder) as scratch:
            scratch=Path(scratch);result_file=scratch/'result.json'
            basepath=scratch/'baseline.json';exppath=scratch/'experimental.json'
            basepath.write_text(json.dumps(baseline_config or {},allow_nan=False));exppath.write_text(json.dumps(requested_exp,allow_nan=False))
            command=[sys.executable,'-m','genaimix_qc_dev5.cli',str(source),'--json',str(result_file),
                     '--baseline-config',str(basepath),'--experimental-config',str(exppath)]
            if acquisition is not None:
                provenance=scratch/'acquisition.json';provenance.write_text(json.dumps(acquisition,allow_nan=False))
                command.extend(['--acquisition',str(provenance)])
            env=os.environ.copy();env.update(TMPDIR=str(scratch),TEMP=str(scratch),TMP=str(scratch))
            process=_run_child(command,timeout,env,scratch)
            after=source.stat()
            unchanged=(before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns)==(after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns) and sha256(source)==fingerprint
            job['input_unchanged']=unchanged
            if not unchanged:raise RuntimeError('Recording changed during processing; assessment withheld')
            if not result_file.is_file():raise RuntimeError('Child produced no report')
            result=json.loads(result_file.read_text());base=result['baseline']
            validate_worker_report(base)
            # Recompute the cheap extension using retained rows and caller-bound
            # experimental settings. Reject altered methods/messages/region gates.
            verify_report(result,requested_exp)
            from genaimix_qc import QCConfig
            expected_config=QCConfig(**(baseline_config or {})).validate().to_dict()
            if base.get('status')=='MEASURED' and base.get('effective_research_settings')!=expected_config:
                raise ValueError('Child baseline configuration disagrees with caller')
            source_digest=base.get('metadata',{}).get('source_sha256')
            if (base.get('status') in ('MEASURED','PARTIAL') and source_digest!=fingerprint) or source_digest not in (None,fingerprint):
                raise ValueError('Source identity mismatch')
            expected={'MEASURED':0,'UNSUPPORTED':2,'ERROR':1,'PARTIAL':1}.get(base.get('status'))
            if process.returncode!=expected:raise ValueError('Child exit status disagrees with baseline report')
            job.update(result=result,recording_sha256=fingerprint,job_status='COMPLETED' if expected==0 else 'QC_UNAVAILABLE')
            if expected:job['error']='Baseline QC could not complete; recording retained.'
            job['result_path']=str(output);job['elapsed_seconds']=time.perf_counter()-start
            atomic_new_json(output,job)
    except Exception as exc:
        job.update(job_status='QC_UNAVAILABLE',error=type(exc).__name__+': '+str(exc),result=None,result_path=None)
    finally:
        if source is not None and fingerprint is not None and job['input_unchanged'] is None:
            try:job['input_unchanged']=source.is_file() and sha256(source)==fingerprint
            except OSError:pass
        job['elapsed_seconds']=time.perf_counter()-start
    return job


class AfterSaveQueue:
    def __init__(self,output_dir,*,timeout=120,max_pending=2):
        if type(max_pending) is not int or max_pending<1:raise ValueError('max_pending must be a positive integer')
        self.output_dir=output_dir;self.timeout=timeout;self._slots=BoundedSemaphore(max_pending)
        self._pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix='experimental-qc')
    def submit(self,recording,*,sweep_id,completed=False,baseline_config=None,experimental=None,acquisition=None):
        if not self._slots.acquire(blocking=False):
            future=Future();future.set_result({'sweep_id':sweep_id,'job_status':'QC_UNAVAILABLE','result':None,
                'error':'QC queue is full; recording retained. Retry processing later.',
                'clinical_pass_fail_enabled':False,'automatic_repeat_sweep':False});return future
        try:
            # Bind queued work to the caller's settings at submission. Later UI
            # edits must not silently alter a sweep already awaiting processing.
            try:
                settings=copy.deepcopy({'baseline_config':baseline_config,
                    'experimental':experimental,'acquisition':acquisition})
                settings['_expected_source_identity']=_source_identity(recording) if completed is True else None
            except Exception as exc:
                self._slots.release()
                future=Future();future.set_result({'sweep_id':sweep_id,
                    'job_status':'QC_UNAVAILABLE','result':None,'result_path':None,
                    'input_unchanged':None,
                    'error':'Could not capture queued QC inputs: '+type(exc).__name__+': '+str(exc),
                    'clinical_pass_fail_enabled':False,'automatic_repeat_sweep':False})
                return future
            future=self._pool.submit(run_saved_sweep,recording,self.output_dir,sweep_id=sweep_id,completed=completed,
                timeout=self.timeout,**settings)
            future.add_done_callback(lambda _:self._slots.release());return future
        except BaseException:
            self._slots.release();raise
    def close(self,*,wait=False):self._pool.shutdown(wait=wait,cancel_futures=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('recording');p.add_argument('--sweep-id',required=True)
    p.add_argument('--output-dir',default='experimental-qc-results');p.add_argument('--completed',action='store_true')
    p.add_argument('--timeout',type=float,default=120);p.add_argument('--baseline-config',type=Path)
    p.add_argument('--experimental-config',type=Path);p.add_argument('--acquisition',type=Path)
    a=p.parse_args()
    try:job=run_saved_sweep(a.recording,a.output_dir,sweep_id=a.sweep_id,completed=a.completed,timeout=a.timeout,
        baseline_config=read_object(a.baseline_config),experimental=read_object(a.experimental_config),acquisition=read_object(a.acquisition))
    except (OSError,ValueError) as exc:p.error(str(exc))
    print(json.dumps(job,allow_nan=False));return 0 if job['job_status']=='COMPLETED' else 1

if __name__=='__main__':raise SystemExit(main())
