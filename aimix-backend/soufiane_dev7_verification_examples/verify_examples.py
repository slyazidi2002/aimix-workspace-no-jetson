"""Use the installed, unchanged dev7 r2 public API on the supplied fixture bytes."""
from pathlib import Path
import argparse,hashlib,json
from genaimix_qc_dev5 import analyze,__version__

ROOT=Path(__file__).resolve().parent
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--only',nargs='+');args=parser.parse_args()
    records=json.loads((ROOT/'expected_outputs.json').read_text());selected=set(args.only or [r['file'] for r in records])
    assert selected <= {r['file'] for r in records},'Unknown fixture'
    assert __version__=='0.2.3.dev7'
    count=0
    for entry in records:
        if entry['file'] not in selected:continue
        path=ROOT/entry['file'];expected=entry['expected']
        assert hashlib.sha256(path.read_bytes()).hexdigest()==entry['sha256'],path.name+' changed'
        result=analyze(path)
        assert result['schema_version']=='1.2' and result['baseline']['status']=='MEASURED'
        assert result['objective_recording_flags']==expected['objective_recording_flags'],path.name+' objective difference'
        assert result['experimental_preview']['cards']==expected['cards'],path.name+' preview difference'
        assert result['experimental_preview']['assessments']==expected['assessments'],path.name+' availability difference'
        assert result['recording_assessment_notices']==expected['recording_assessment_notices']
        assert not result['nurse_review']['flags']
        assert not result['automatic_repeat_sweep'] and not result['clinical_pass_fail_enabled']
        print('PASS',path.name,flush=True)
        for flag in result['objective_recording_flags']:print(' objective:',flag['reason_code'],flag['message'],flag['intervals'])
        for card in result['experimental_preview']['cards']:print(' Experimental QC:',card['issue'],card['time_label'],card['message'])
        count+=1
    print('Verified',count,'synthetic files. Engineering replay only; no clinical labels.')
if __name__=='__main__':main()
