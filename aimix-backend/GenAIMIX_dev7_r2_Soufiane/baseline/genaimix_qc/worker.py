"""Bounded after-save QC worker. Run from a background queue, after producer close.

Never writes the source. Each job gets a private temporary directory so decoder
spools are reclaimed even after a timeout. No hospital callback is installed here.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import signal
import subprocess
import sys
import tempfile
import time
import uuid
from .nurse import recording_decision
from .output_validation import validate_worker_report


def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def _run_child(command, timeout, env, workdir):
    """Kill only this owned process group; don't leave decoder/probe children."""
    log=Path(workdir)/'stderr.log';out=Path(workdir)/'stdout.log'
    with log.open('wb') as err,out.open('wb') as stdout:
        process=subprocess.Popen(command,stdout=stdout,stderr=err,stdin=subprocess.DEVNULL,
                                 env=env,start_new_session=(os.name=='posix'))
        try:
            process.wait(timeout=timeout)
        except BaseException:
            if process.poll() is None:
                try:
                    if os.name=='posix':os.killpg(process.pid,signal.SIGKILL)
                    else:process.kill()
                except ProcessLookupError:pass
            process.wait()
            raise
        finally:
            # A worker can exit while a spawned probe still lives. Reclaim this
            # owned session on success and failure before deleting its scratch.
            if os.name=='posix':
                try:os.killpg(process.pid,signal.SIGKILL)
                except ProcessLookupError:pass
    with log.open('rb') as stream:
        stream.seek(max(0,log.stat().st_size-4096));stderr=stream.read().decode(errors='replace')
    return subprocess.CompletedProcess(command,process.returncode,stderr=stderr)


def run_saved_sweep(recording, output_dir, *, completed=False, timeout=120,
                    protocol_applies=None, acquisition=None, qc_config=None):
    """Return job/nurse/research data; never throw ordinary QC failures to caller.

    Set protocol_applies=True only for the intended documented 10-second workflow.
    None=unknown, False=not applicable: neither permits a duration-repeat message.
    timeout bounds the child, not pre/post file hashing or output I/O.
    """
    job={'handoff_job_version':'2.0','job_status':'NOT_SUBMITTED','recording':str(recording),
         'result_path':None,'qc':None,'error':None,'clinical_pass_fail_enabled':False,
         'automatic_repeat_sweep':False,'input_unchanged':None}
    started=time.perf_counter();source=None;fingerprint=None;before=None
    try:
        if completed is not True:
            job['error']='Producer must confirm successful save, closure and final commit.'
            return job
        if protocol_applies is not None and type(protocol_applies) is not bool:
            raise ValueError('protocol_applies must be True, False or None')
        if isinstance(timeout,bool) or not isinstance(timeout,(int,float)) or not math.isfinite(timeout) or timeout<=0:
            raise ValueError('timeout must be finite and positive')
        source=Path(recording).resolve(strict=True)
        if not source.is_file():raise ValueError('Recording must be a regular file')
        if source.suffix.lower() in ('.part','.tmp'):raise ValueError('Do not submit temporary/incomplete uploads')
        before=source.stat();fingerprint=sha256(source)
        folder=Path(output_dir).resolve();folder.mkdir(parents=True,exist_ok=True)
        destination=folder/(source.stem+'.'+uuid.uuid4().hex+'.qc.json')
        with tempfile.TemporaryDirectory(prefix='.qc-work-',dir=folder) as scratch:
            scratch=Path(scratch);temporary=scratch/'report.json';config=scratch/'config.json'
            settings=dict(qc_config or {});settings['recording_protocol_applies']=protocol_applies
            requested_settings=dict(settings)
            config.write_text(json.dumps(settings))
            env=os.environ.copy();env['TMPDIR']=str(scratch);env['TEMP']=str(scratch);env['TMP']=str(scratch)
            command=[sys.executable,'-m','genaimix_qc',str(source),'--config',str(config),'--json',str(temporary)]
            if acquisition is not None:
                provenance=scratch/'acquisition.json';provenance.write_text(json.dumps(acquisition))
                command += ['--acquisition',str(provenance)]
            child=_run_child(command,timeout,env,scratch)
            after=source.stat()
            unchanged=(before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns)==(after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns) and sha256(source)==fingerprint
            job['input_unchanged']=unchanged
            if not unchanged:raise RuntimeError('Recording changed during QC; assessment withheld')
            if not temporary.is_file():raise RuntimeError(f'QC child produced no report (exit {child.returncode}): {child.stderr[-500:]}')
            report=json.loads(temporary.read_text())
            if report.get('clinical_pass_fail_enabled') is not False or report.get('automatic_repeat_sweep') is not False:
                raise RuntimeError('Unexpected clinical-decision flags; report withheld')
            validate_worker_report(report)
            decision=report.get('nurse_decision',{})
            if decision.get('protocol',{}).get('applies') is not protocol_applies:
                raise RuntimeError('Child protocol applicability contradicts caller; assessment withheld')
            settings=report.get('effective_research_settings')
            if (report.get('status')=='MEASURED' and settings is None) or (settings is not None and settings.get('recording_protocol_applies') is not protocol_applies):
                raise RuntimeError('Child research configuration contradicts requested protocol; assessment withheld')
            from .config import QCConfig
            requested_config=QCConfig(**requested_settings).validate().to_dict()
            if report.get('status')=='MEASURED':
                for key in ('appearance_review_enabled','appearance_allow_full_frame','appearance_allow_unreviewed_region',
                            'appearance_review_region','appearance_review_rules','appearance_darkness_method','appearance_brightness_method',
                            'near_black_le','near_white_ge','reviewed_mask'):
                    if settings.get(key)!=requested_config[key]:
                        raise RuntimeError('Child appearance configuration contradicts caller; assessment withheld')
            if report.get('schema_version')!='1.2' or decision.get('schema_version') not in ('2.0','2.1'):
                raise RuntimeError('Unexpected QC report/decision schema; report withheld')
            expected_exit={'MEASURED':0,'ERROR':1,'PARTIAL':1,'UNSUPPORTED':2}.get(report.get('status'))
            if child.returncode != expected_exit:
                raise RuntimeError('Child exit status contradicts report status; assessment withheld')
            if child.returncode and any(f.get('reason_code')=='RECORDING_TOO_SHORT' for f in decision.get('flags',[])):
                raise RuntimeError('Incomplete processing report attempted a duration repeat; assessment withheld')
            job.update(qc=report,recording=str(source),recording_sha256=fingerprint,
                       job_status='COMPLETED' if child.returncode==0 and report.get('status')=='MEASURED' else 'QC_UNAVAILABLE')
            if job['job_status']!='COMPLETED':job['error']='QC did not complete; recording retained.'
            job['nurse_decision']=decision
            job['elapsed_seconds']=time.perf_counter()-started;job['result_path']=str(destination)
            pending=scratch/'job.json'
            with pending.open('w') as stream:
                json.dump(job,stream,indent=2,allow_nan=False);stream.write('\n');stream.flush();os.fsync(stream.fileno())
            os.replace(pending,destination)
    except Exception as exc:
        job.update(job_status='QC_UNAVAILABLE',error=type(exc).__name__+': '+str(exc),
                   error_type=type(exc).__name__,result_path=None,qc=None)
    finally:
        if source is not None and fingerprint is not None and job['input_unchanged'] is None:
            try:job['input_unchanged']=source.is_file() and sha256(source)==fingerprint
            except OSError:pass
        if job['job_status']!='NOT_SUBMITTED':
            job['nurse_decision']=job['qc']['nurse_decision'] if job.get('qc') else recording_decision(
                processing_failure={'type':job.get('error_type','ProcessingFailure'),'message':job.get('error')})
        job['elapsed_seconds']=time.perf_counter()-started
    return job



class AfterSaveQueue:
    """One background worker and a bounded pending-job count. No UI blocking.

    Queue saturation returns an already-completed unavailable Future; recordings
    are never discarded. Application decides how to retry saved recordings later.
    """
    def __init__(self, output_dir, *, timeout=120, protocol_applies=None, max_pending=2):
        from concurrent.futures import ThreadPoolExecutor
        from threading import BoundedSemaphore
        if type(max_pending) is not int or max_pending<1:raise ValueError('max_pending must be a positive integer')
        self.output_dir=output_dir;self.timeout=timeout;self.protocol_applies=protocol_applies
        self._slots=BoundedSemaphore(max_pending);self._pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix='qc-after-save')

    def submit(self, recording, *, completed=False, acquisition=None, qc_config=None):
        from concurrent.futures import Future
        def unavailable(kind, message):
            f=Future();f.set_result({'job_status':'QC_UNAVAILABLE','recording':str(recording),
                'qc':None,'result_path':None,'error':message,'input_unchanged':None,
                'nurse_decision':recording_decision(processing_failure={'type':kind,'message':message}),
                'automatic_repeat_sweep':False,'clinical_pass_fail_enabled':False})
            return f
        if not self._slots.acquire(blocking=False):
            return unavailable('QueueBusy','QC queue is full; saved recording retained. Retry QC later.')
        try:
            future=self._pool.submit(run_saved_sweep,recording,self.output_dir,completed=completed,
                timeout=self.timeout,protocol_applies=self.protocol_applies,acquisition=acquisition,qc_config=qc_config)
            future.add_done_callback(lambda _:self._slots.release())
            return future
        except Exception as exc:
            self._slots.release()
            return unavailable(type(exc).__name__,str(exc))

    def close(self, *, wait=False):
        self._pool.shutdown(wait=wait,cancel_futures=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('recordings',nargs='+');p.add_argument('--completed',action='store_true')
    p.add_argument('--output-dir',default='qc-results');p.add_argument('--timeout',type=float,default=120)
    g=p.add_mutually_exclusive_group();g.add_argument('--protocol-10s',action='store_true');g.add_argument('--no-duration-protocol',action='store_true')
    p.add_argument('--repeat',type=int,default=1)
    p.add_argument('--config',type=Path,help='QCConfig JSON; experimental appearance mode requires explicit opt-in')
    a=p.parse_args()
    if a.repeat<1 or not math.isfinite(a.timeout) or a.timeout<=0:p.error('positive finite timeout/repeat required')
    try:
        settings=json.loads(a.config.read_text()) if a.config else None
        if settings is not None and not isinstance(settings,dict):p.error('--config must contain a JSON object')
    except (OSError,ValueError) as exc:p.error(str(exc))
    applies=True if a.protocol_10s else False if a.no_duration_protocol else None
    print(json.dumps({'python':platform.python_version(),'platform':platform.platform(),'machine':platform.machine(),
                      'protocol_applies':applies,'note':'Local test hardware only; not a hospital-readiness claim.'}),flush=True)
    ok=True
    for _ in range(a.repeat):
        for path in a.recordings:
            job=run_saved_sweep(path,a.output_dir,completed=a.completed,timeout=a.timeout,protocol_applies=applies,qc_config=settings)
            print(json.dumps({k:v for k,v in job.items() if k!='qc'},allow_nan=False),flush=True)
            ok=ok and job['job_status']=='COMPLETED'
    return 0 if ok else 1


if __name__=='__main__':raise SystemExit(main())
