"""Run only after the acquisition application has saved and closed the sweep."""
import json,sys,uuid
from genaimix_qc_dev5.worker import run_saved_sweep
from genaimix_qc_dev5.preview import render_html

job=run_saved_sweep(sys.argv[1],sys.argv[2],sweep_id=str(uuid.uuid4()),completed=True,timeout=120)
print(json.dumps({k:v for k,v in job.items() if k!='result'},indent=2))
if job['job_status']=='COMPLETED':
    result=job['result']
    for flag in result['objective_recording_flags']+result['nurse_review']['flags']:
        print('Retained authorized channel:',flag.get('message'),flag.get('action'))
    for card in result['experimental_preview']['cards']:
        print(card['label'],card['time_label'],card['message'])
else:
    print('QC unavailable; this does not establish that the recording failed.')
