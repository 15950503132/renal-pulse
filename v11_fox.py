"""Unmodified HD footage, no rate, no labels. Do not link across cached clip boundaries."""
from v11_cases import OUT,ROOT,load,save,np,cv
from v11_eval import lock,write_table,fingerprint
from v11_series import sequence
import json
DIR=ROOT/'public_hilum'
def run():
    cv.setNumThreads(3)
    lock()
    rows=[];events=[]
    for start in (516,554,628):
        rec=load(DIR/f'{start}.json')
        with np.load(DIR/f'{start}.npz') as z:data=dict(z)
        fps=float(data['fps'])
        def inputs():
            for r in rec['windows']:
                j=r['frame']-90
                yield j+90,dict(fps=fps,**{k:v[j:j+180-int(k in ('raw','changes'))]
                        for k,v in data.items() if k!='fps'})
        result=sequence(inputs(),fps)
        for row,prior in zip(result['rows'],rec['windows']):
            assert row['frame']==prior['frame'] and row['status']==prior['quality']
            same=[s for s in row['spots'] if s['method']=='v10']
            def coord(a):return [[s['x'],s['y'],s['bpm']] for s in a]
            np.testing.assert_allclose(coord(same),coord(prior['v10']),atol=.02)
            row.update(start=start,time=prior['time'])
            rows.append(row)
            if row['spots']:print(prior['time'],[(s['method'],s['bpm'],s['event'],s['support']) for s in row['spots']],flush=True)
        events.extend([dict(e,start=start) for e in result['events']])
    assert len(rows)==60
    summary=dict(windows=len(rows),usable=sum(r['status']=='ok' for r in rows),
                 v10=sum(any(s['method']=='v10' for s in r['spots']) for r in rows),
                 v11=sum(bool(r['spots']) for r in rows),events=len(events),
                 series_sha256=fingerprint('v11_series.py'))
    save(OUT/'fox.json',dict(summary=summary,events=events,rows=rows))
    write_table(OUT/'fox.csv',[dict(time=r['time'],status=r['status'],method=s['method'] if s else '',
                  cpm=s['bpm'] if s else None,x=round(3*s['x']+1,2) if s else None,
                  y=round(3*s['y']+1,2) if s else None,
                  event=str(r['start'])+'_'+str(s['event']) if s and s['event'] else None,
                  ridge_angle=s['line']['axis'] if s and s.get('line') else None)
                  for r in rows for s in r['spots'] or [None]])
    print(summary,events)
if __name__=='__main__':run()
