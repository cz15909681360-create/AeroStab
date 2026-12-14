from pathlib import Path
import av
import sys
import os
import json
import subprocess as sp
import shutil
import hashlib
import xml.etree.ElementTree as ET
from fractions import Fraction
import numpy as np

ROOT = Path(getattr(sys, '_MEIPASS', Path(__file__).resolve().parents[1]))
DEFAULT = None
HIDDEN = getattr(sp, 'CREATE_NO_WINDOW', 0)


def tool(name='ffmpeg'):
    path = ROOT / (name+'.exe')
    return str(path) if path.exists() else shutil.which(name) or name


def run(args):
    return sp.run(args, creationflags=HIDDEN, stdout=sp.PIPE, stderr=sp.PIPE, check=True).stdout


def save(p, obj):
    p.parent.mkdir(exist_ok=True, parents=True)
    part = p.with_suffix(p.suffix+'.tmp')
    part.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf8')
    part.replace(p)


def inspect(p):
    stat = p.stat()
    h = hashlib.sha256(str((str(p), stat.st_size, stat.st_mtime_ns)).encode())
    with p.open('rb') as f:
        h.update(f.read(65536))
        f.seek(max(0, stat.st_size-65536))
        h.update(f.read())
    xml = p.with_name(p.stem+'M01.XML')
    tags = {}
    if xml.exists():
        h.update(xml.read_bytes())
        for x in ET.parse(xml).iter():
            if x.get('name'):
                tags[x.get('name')] = x.get('value', 'yes')
    with av.open(str(p)) as c:
        v = c.streams.video[0]
        a = next(iter(c.streams.audio), None)
        return dict(path=str(p), id=h.hexdigest()[:20], size=stat.st_size, mtime=stat.st_mtime_ns,
                    w=v.width, h=v.height, fps=str(v.average_rate), n=v.frames, codec=v.name, pix=v.format.name,
                    full=v.codec_context.color_range == 2, audio=a.name if a else '', rtmd=any(s.frames == v.frames and v.frames > 0 for s in c.streams.data),
                    gamma=tags.get('CaptureGammaEquation', ''), gamut=tags.get('CaptureColorPrimaries', ''),
                    gyro='Gyroscope' in tags, xml=xml.exists())


def scan(folder):
    return [inspect(p) for p in sorted(folder.rglob('*')) if p.suffix.lower() in ('.mp4', '.mov', '.mxf', '.mkv') and 'AeroStab' not in p.parts]


def base(folder):
    return folder.parent/'AeroStab'


def proxy(m, out, height=1080, check=lambda: None):
    if height >= m['h']:
        return Path(m['path'])
    dest = out/'Cache'/f"{m['id']}-{height}.mp4"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        return dest
    part = dest.with_suffix('.part.mp4')
    w = round(m['w']*height/m['h']/2)*2
    for gpu in [True, False]:
        args = [tool(), '-nostdin', '-v', 'error', '-y']
        if gpu:
            args += ['-hwaccel', 'cuda', '-hwaccel_output_format', 'cuda']
        args += ['-i', m['path'], '-map', '0:v:0', '-an', '-vf']
        if gpu:
            args += [f'scale_cuda={w}:{height}:format=nv12',
                     '-c:v', 'h264_nvenc', '-preset', 'p2', '-cq', '17']
        else:
            args += [f'scale={w}:{height}:out_range=full', '-c:v', 'libx264',
                     '-pix_fmt', 'yuv420p', '-preset', 'veryfast', '-crf', '16']
        args += ['-g', '30', '-fps_mode', 'passthrough', '-color_range',
                 'pc' if m['full'] or not gpu else 'tv', str(part)]
        proc = sp.Popen(args, creationflags=HIDDEN, stderr=sp.DEVNULL)
        try:
            while proc.poll() is None:
                check()
                try:
                    proc.wait(.25)
                except sp.TimeoutExpired:
                    pass
            if proc.returncode == 0:
                with av.open(str(part)) as c:
                    if m['n'] and c.streams.video[0].frames != m['n']:
                        continue
                part.replace(dest)
                return dest
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            part.unlink(missing_ok=True)
    raise RuntimeError('代理生成失败，请检查磁盘或解码器')
