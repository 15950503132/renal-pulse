"""Re-run the archived V8 checks, retaining original files."""
import v8_check as baseline
from v8_inputs import HERE,save,load
OUT=HERE/'v9_results'

if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    def record(p,data):
        assert p.name=='replay.json'
        save(OUT/'v8_replay.json',data)
        assert load(OUT/'v8_replay.json')==load(p)
        print('V8 checked',len(data),'identical JSON records')
    baseline.save=record
    baseline.check()
