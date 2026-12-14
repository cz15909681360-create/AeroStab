import sqlite3
import re
import time
import threading
import json
from pathlib import Path
import numpy as np
from media import inspect, proxy, save
from motion import analyze, metrics, solve, solve_span
from render import export


class Project:
    def __init__(self, out):
        self.out = Path(out)
        for folder in ['Projects', 'Cache', 'Reports', 'Exports']:
            (self.out/folder).mkdir(parents=True, exist_ok=True)
        # 预先验证过的片段按原片指纹匹配。手工调整过的参数、任务和入出点独立保存。
        try:
            index = json.loads((self.out/'Reports'/'lock-index-v13.json').read_text('utf8'))
            self.review = index if isinstance(index, dict) else {}
        except (OSError, ValueError):
            self.review = {}
        self.db = sqlite3.connect(self.out/'Projects'/'AeroStab.sqlite')
        self.db.execute('CREATE TABLE IF NOT EXISTS state(id TEXT PRIMARY KEY,value TEXT NOT NULL)')
        self.db.commit()

    def get(self, k, fallback=None):
        row = self.db.execute('SELECT value FROM state WHERE id=?', (k,)).fetchone()
        return json.loads(row[0]) if row else fallback

    def set(self, k, value):
        with self.db:
            self.db.execute('INSERT OR REPLACE INTO state VALUES(?,?)',
                            (k, json.dumps(value, ensure_ascii=False)))

    def suggestion(self, key):
        row = self.review.get(key)
        if isinstance(row, dict) and row.get('pick'):
            return row['pick']
        return self.get('v12-pick'+key)

    def close(self): self.db.close()

    def prune(self, gb, protect=()):
        files = []
        for f in (self.out/'Cache').glob('*'):
            if f.is_symlink() or not re.fullmatch(r'[a-f0-9]{20}-(720|1080)\.mp4', f.name):
                continue
            files.append(f)
        total = sum(f.stat().st_size for f in files)
        for f in sorted(files, key=lambda x: x.stat().st_mtime):
            if total <= gb*1024**3:
                break
            if f.name[:20] in protect:
                continue
            size = f.stat().st_size
            try:
                f.unlink()
            except PermissionError:
                continue
            total -= size
        return total


def report(m, out, data, plan, params, revision='v13'):
    stem = Path(m['path']).stem+'-'+m['id'][:6]+'-'+revision
    stats = metrics(m, data, plan)
    mask = plan['warn']
    edges = np.flatnonzero(np.diff(np.r_[0, mask, 0]))
    stats['alerts_frames_inclusive'] = [[int(a), int(b-1)] for a, b in edges.reshape(-1, 2)]
    stats['params'] = params
    if params.get('mode') == 8:
        r = data[0]
        stats['framing'] = 'roi' if params.get('roi') else 'group' if r.shape[1] >= 12 and r[0,11] else 'single'
        stats['protected_frames'] = int(plan['protected'].sum())
        stats['lut_frames'] = data[2].get('lut_frames', 0)
    save(out/'Reports'/(stem+'.json'), stats)
    dest = out/'Projects'/(stem+'-trajectory.csv')
    dest.parent.mkdir(exist_ok=True, parents=True)
    mat = np.column_stack((np.arange(len(mask)), plan['shift'], plan['zoom'], plan['confidence'],
                           mask, plan['skew'], plan['protected']))
    np.savetxt(dest, mat, delimiter=',',
               header='frame,dx_px,dy_px,zoom,confidence,warning,row_dx_per_y,row_dy_per_y,protected',
               comments='', fmt='%d,%.4f,%.4f,%.6f,%.4f,%d,%.8f,%.8f,%d')
    return stats


class Stopped(Exception):
    pass


class Control:
    def __init__(self): self.paused = False; self.cancel = False

    def check(self):
        while self.paused and not self.cancel:
            time.sleep(.12)
        if self.cancel:
            raise Stopped()


def process(job, out, control, callback):
    m, p, settings = job['media'], job['params'], job['settings']
    if inspect(Path(m['path']))['id'] != m['id']:
        raise ValueError('源文件已更改')
    height = job['height']
    callback('准备预览', 0.)
    proxy(m, out, height, control.check)
    data = analyze(m, out, p, control.check, lambda f: callback('分析运动', f), height)
    control.check()
    if 'start' in settings:
        a,b = settings['start'],settings['end']
        plan = solve_span(m, data, p, a, b)
        stats = metrics(m, (data[0][a:b],data[1][a:b],data[2]), {k:v[a:b] for k,v in plan.items()})
    else:
        plan = solve(m, data, p)
        stats = report(m, out, data, plan, p)
    if job['export']:
        callback('导出', 0.)
        dest = export(m, out, plan, settings, control.check, lambda f: callback('导出', f))
        stats['dest'] = str(dest)
    return stats
