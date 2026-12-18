"""Patient-free installed-package API, CLI, schema, worker and file-safety check."""
from pathlib import Path
from importlib.resources import files
import hashlib,json,sys,tempfile,subprocess
import jsonschema
from genaimix_qc_dev5 import analyze,__version__
from genaimix_qc_dev5.api import verify_report
from genaimix_qc_dev5.worker import run_saved_sweep,AfterSaveQueue
from genaimix_qc_dev5.preview import render_html

root=Path(__file__).resolve().parent;source=root/'synthetic_demo.mp4'
fingerprint=lambda:hashlib.sha256(source.read_bytes()).hexdigest()
before=fingerprint();assert __version__=='0.2.3.dev7'
api=analyze(source);assert api['baseline']['status']=='MEASURED';assert verify_report(api)
schema=json.loads(files('genaimix_qc_dev5').joinpath('report.schema.json').read_text())
jsonschema.validate(api,schema)
assert len(api['experimental_preview']['assessments'])==8
assert api['nurse_review']['flags']==[]
# This is a software-contract test, not an appearance sensitivity criterion.
# The encoded bright segment is a documented miss (mask includes codec halo).
assert 'darkness' in {c['issue'] for c in api['experimental_preview']['cards']}
html=render_html(api);assert 'Experimental QC' in html
with tempfile.TemporaryDirectory(prefix='dev7-smoke-') as tmp:
    tmp=Path(tmp)
    subprocess.run([sys.executable,'-m','genaimix_qc_dev5.cli',str(source),'--json',str(tmp/'cli.json')],check=True)
    cli=json.loads((tmp/'cli.json').read_text());assert cli==api
    job=run_saved_sweep(source,tmp/'worker',sweep_id='demo-one',completed=True)
    assert job['job_status']=='COMPLETED',job.get('error')
    assert job['sweep_id']=='demo-one' and job['input_unchanged'];assert job['result']==api
    jsonschema.validate(job['result'],schema)
    q=AfterSaveQueue(tmp/'queue',max_pending=2)
    try:
        futures=[q.submit(source,sweep_id=f'demo-{i}',completed=True) for i in range(2)]
        for i,future in enumerate(futures):
            value=future.result(timeout=120);assert value['sweep_id']==f'demo-{i}'
            assert value['job_status']=='COMPLETED',value.get('error')
    finally:q.close(wait=True)
assert fingerprint()==before
print(json.dumps({'version':__version__,'api_cli_identical':True,'schema':'1.2','worker':'COMPLETED',
                  'two_queued_sweeps_correctly_associated':True,'source_unchanged':True,
                  'authorized_appearance_flags':len(api['nurse_review']['flags']),
                  'known_synthetic_brightness_miss':not any(c['issue']=='brightness' for c in api['experimental_preview']['cards']),
                  'preview_messages':[{'issue':c['issue'],'time':c['time_label'],'message':c['message']} for c in api['experimental_preview']['cards']]},indent=2))
