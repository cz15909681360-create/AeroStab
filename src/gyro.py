import json
from pathlib import Path
from fractions import Fraction
import numpy as np
from media import DEFAULT, base, save
import telemetry_parser as tp


def read(m, out):
    p = out/'Cache'/(m['id']+'-imu.npz')
    if p.exists():
        with np.load(p) as z:
            return z['delta'], json.loads(str(z['info']))
    if not m['rtmd']:
        return None, {}
    parser = tp.Parser(m['path'])
    samples = parser.normalized_imu()
    if not samples or not samples[0]['gyro']:
        return None, {}
    t = np.array([s['timestamp_ms'] for s in samples])
    xyz = np.array([s['gyro'] for s in samples])
    del samples
    n = m['n']
    step = 1000/float(Fraction(m['fps']))
    if not np.all(np.diff(t) > 0) or abs(t[-1]-step*n) > max(50, step*n*.01):
        return None, {}
    meta = parser.telemetry()
    if len(meta) != n:
        return None, {}
    lens = np.array([x.get('Lens', {}).get('FocalLength', 0) for x in meta])
    width = meta[0]['Default'].get('SensorWidth', 0)
    if not width or min(lens) <= 0:
        return None, {}
    info = dict(samples=len(t), hz=round(1000/float(np.median(np.diff(t))), 2),
                focal=[float(lens.min()), float(lens.max())], ibis='IBIS' in meta[0], oss='LensOSS' in meta[0])
    centers = (np.arange(n)+.5)*step
    angle = np.cumsum(np.deg2rad(xyz)*np.diff(t, prepend=0)[:, None]/1000, axis=0)
    axis = np.column_stack([np.interp(centers, t, angle[:, i]) for i in (1, 0)])
    delta = np.diff(axis, axis=0, prepend=axis[:1])*lens[:, None]/width*m['w']
    p.parent.mkdir(exist_ok=True, parents=True)
    with p.with_suffix('.tmp').open('wb') as f:
        np.savez_compressed(f, delta=delta, info=json.dumps(info), lens=lens)
    p.with_suffix('.tmp').replace(p)
    return delta, info


if __name__ == '__main__':
    out = base(DEFAULT)
    ms = json.loads((out/'Reports/inventory.json').read_text('utf8'))
    results = {}
    for m in ms:
        try:
            results[Path(m['path']).stem] = read(m, out)[1]
        except Exception as e:
            results[Path(m['path']).stem] = {'error': str(e)}
        save(out/'Reports/imu.json', results)
        print(len(results), flush=True)
