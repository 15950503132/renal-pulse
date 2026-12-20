"""Reproduce the V9 detection stage from numerical tracks, without any frames or training data."""
from pathlib import Path
import argparse, hashlib, json
import numpy as np
import cv2 as cv
from v6_phase import paths_for,features
from v9_phase import detect
from v9_eval import references,score

ROOT=Path(__file__).resolve().parent
DIR=ROOT/'reproduction'
GROUPS='ABCDF'
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def source_id(name):return name.replace('curve_','')[0]
def file(group):return DIR/('motion_'+group+'.npz')

def export():
    """Local maintainer only. Never serialize frames, thumbnails, file names, or label rasters."""
    from v9_reference import archive
    DIR.mkdir(exist_ok=True)
    refs=references()
    files={}
    for group in GROUPS:
        names=sorted(n for n in refs if source_id(n)==group)
        arrays={}
        for i,name in enumerate(names):
            a=archive(name)
            info,reason=paths_for(**a)
            if info is None:raise ValueError((name,reason))
            if tuple(info['shape'])!=(45,80):raise ValueError('Unexpected motion grid')
            # Keep only valid tracks. Store delta bits against the non-injected background.
            # Exclusion flags are the final coarse-grid decisions used by detect().
            ok=info['valid']
            tracks=np.concatenate((info['path'][:,ok],info['d'][:,ok]),axis=-1).astype('<f4')
            pts=info['sites'][ok]
            x,y=(pts//8).astype(int).T
            idx=(y*80+x).astype('<u2')
            bits=tracks.view('<u4')
            if i==0:
                ref=np.zeros((len(bits),3600,4),dtype='<u4')
                ref[:,idx]=bits
            else:bits=bits^ref[:,idx]
            arrays[name+'_id']=idx
            arrays[name+'_bits']=bits
            arrays[name+'_block']=np.packbits(info['masks'],axis=2)
            arrays[name+'_valid']=np.packbits(info['fov'],axis=1)
            arrays[name+'_fps']=np.float64(info['fps'])
        np.savez_compressed(file(group),**arrays)
        files[file(group).name]=digest(file(group))
        print(group,len(names),file(group).stat().st_size,flush=True)
    for f in ('instrument_model/best.pt','VIP20K_seg_V2/model.py','VIP20K_seg_V2/best.pt'):
        files['../'+f]=digest(ROOT/f)
    (DIR/'manifest.json').write_text(json.dumps(dict(version=1,cases=len(refs),sha256=files),indent=2),encoding='utf8')

def verify():
    meta=read(DIR/'manifest.json')
    required={file(k).name for k in GROUPS}|{'../instrument_model/best.pt','../VIP20K_seg_V2/model.py','../VIP20K_seg_V2/best.pt'}
    if set(meta['sha256'])!=required:raise ValueError('Unexpected file inventory')
    for name,expected in meta['sha256'].items():
        if digest(DIR/name)!=expected:raise ValueError('SHA256 mismatch: '+name)
    return meta['cases']

def records(group):
    with np.load(file(group),allow_pickle=False) as z:
        names=sorted(k[:-3] for k in z.files if k.endswith('_id'))
        if not names or names[0]!=(group+'00' if group in 'ABC' else group+'0'):raise ValueError('Missing background')
        for i,name in enumerate(names):
            idx=z[name+'_id']
            b=z[name+'_bits']
            if i==0:
                ref=np.zeros((len(b),3600,4),dtype='<u4')
                ref[:,idx]=b
            else:b=b^ref[:,idx]
            a=b.view('<f4')
            path=a[:,:,:2].copy()
            yield name,dict(path=path,d=a[:,:,2:].copy(),sites=path[len(path)//2],shape=(45,80),
                      fps=float(z[name+'_fps']),valid=np.ones(len(idx),bool),
                      masks=np.unpackbits(z[name+'_block'],axis=2).astype(bool),
                      fov=np.unpackbits(z[name+'_valid'],axis=1).astype(bool))

def replay():
    total=verify()
    refs=references()
    old=read(ROOT/'v9_results'/'blind.json')
    guided=read(ROOT/'v9_results'/'guided.json')
    seen=set()
    for key in GROUPS:
        for name,info in records(key):
            f=features(info)
            for method,rate in [('blind',None),('guided',refs[name]['rate'] or 90)]:
                pred=detect(f,info,rate)
                expected=(old if method=='blind' else guided)[name][method]
                if len(pred)!=len(expected):raise ValueError((name,method,'candidate count'))
                for a,b in zip(pred,expected):
                    np.testing.assert_allclose([a[k] for k in ('x','y','bpm')],[b[k] for k in ('x','y','bpm')],atol=.02,rtol=0)
                    if bool(a['line'])!=bool(b['line']):raise ValueError((name,method,'line presence'))
                    if a['line']:np.testing.assert_allclose(a['line']['points'],b['line']['points'],atol=.02,rtol=0)
                for attr in ('hit','line_hit'):
                    if score(name,refs[name],method,pred)[attr]!=score(name,refs[name],method,expected)[attr]:
                        raise ValueError((name,method,attr))
            seen.add(name)
        print('checked',key,len(seen),flush=True)
    if seen!=set(refs) or len(seen)!=total:raise ValueError('Incomplete replay')
    print('PASS',total,'cases, blind and guided')

if __name__=='__main__':
    cv.setNumThreads(3)
    parser=argparse.ArgumentParser()
    parser.add_argument('--export',action='store_true',help='regenerate with local full caches')
    opts=parser.parse_args()
    if opts.export:export()
    replay()
