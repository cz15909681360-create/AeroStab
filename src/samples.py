from fractions import Fraction
import av
import json
import numpy as np
import cv2 as cv
import subprocess as sp
from pathlib import Path
from media import DEFAULT, HIDDEN, base, proxy, save, tool
from motion import DEFAULTS, analyze, metrics, solve
from color import monitor
from PIL import Image, ImageFont, ImageDraw
import time


def warp(img, shift, zoom, m, w, h, skew=None):
    ih, iw = img.shape[:2]
    a, b = shift
    transform = np.array([[zoom*w/iw, 0, w*((1-zoom)/2+zoom*a/m['w'])],
                          [0, zoom*h/ih, h*((1-zoom)/2+zoom*b/m['h'])]], np.float64)
    if skew is not None:
        # 统一在原片坐标系换算，色度平面与亮度平面共用同一映射。
        step = zoom*np.array([w*m['h']/m['w'],h])*skew
        transform[:,1] += step/ih
        transform[:,2] -= step*.5
    return cv.warpAffine(img, transform, (w, h), flags=cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)


def label(text, w=960):
    im = Image.new('RGB', (w, 56), (16, 24, 36))
    pen = ImageDraw.Draw(im)
    pen.rectangle((18, 18, 22, 38), fill=(61, 209, 190))
    pen.text((38, 10), text, font=ImageFont.truetype('msyh.ttc', 23), fill=(229, 241, 248))
    return np.array(im)


def demo(m, out, seconds=7, compare=False):
    data = analyze(m, out, DEFAULTS)
    plans = [solve(m, data, dict(DEFAULTS, mode=k)) for k in ([3, 5, 4, 0] if compare else [0])]
    p = plans[-1]
    fps = float(Fraction(m['fps']))
    n = min(m['n'], round(seconds*fps))
    raw = data[0]
    good = (raw[:, 7] > .6) & (p['confidence'] > .72) & ~p['warn']
    score = good*(1+np.linalg.norm(raw[:, :2], axis=1).clip(0, 45)/45)
    start = int(np.argmax(np.convolve(score, np.ones(n), mode='valid')))
    path = proxy(m, out)
    stem = Path(m['path']).stem
    name = stem+('-modes' if compare else '-AB')
    dest = out/'Exports'/'Samples'/(name+'.mp4')
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        return
    part = dest.with_suffix('.part.mp4')
    labels = [label(t) for t in (['全局增稳', '纯视觉', '陀螺仪高频分量 · 实验', '自然增稳 · 融合']
                                 if compare else ['原片   /   '+stem, '自然增稳   /   709 监看'])]
    args = [tool(), '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '1920x'+str(1192 if compare else 596), '-r', m['fps'], '-i', 'pipe:0', '-ss', str(start/fps), '-i', m['path'],
            '-map', '0:v:0', '-map', '1:a:0?', '-c:v', 'h264_nvenc', '-cq', '15', '-preset', 'p4', '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-b:a', '192k', '-t', str(n/fps), '-movflags', '+faststart', str(part)]
    proc = sp.Popen(args, stdin=sp.PIPE, creationflags=HIDDEN)
    with av.open(str(path)) as c:
        stream = c.streams.video[0]
        stream.thread_type = 'AUTO'
        stream.thread_count = 3
        c.seek(round(start/fps/float(stream.time_base)), stream=stream)
        for f in c.decode(stream):
            i = round(float(f.time)*fps)
            if i < start:
                continue
            if i >= start+n:
                break
            frame = f.to_ndarray(format='rgb24')
            views = [warp(frame, q['shift'][i], q['zoom'][i], m, 960, 540) for q in plans]
            if not compare:
                views.insert(0, cv.resize(frame, (960, 540), interpolation=cv.INTER_AREA))
            row = []
            for k, view in enumerate(views):
                row.append(np.vstack((labels[k], monitor(view))))
            canvas = np.vstack([np.hstack(row[j:j+2]) for j in range(0, len(row), 2)])
            proc.stdin.write(canvas.tobytes())
    proc.stdin.close()
    if proc.wait():
        raise RuntimeError('样片编码失败')
    with av.open(str(part)) as c:
        assert c.streams.video[0].frames == n
    part.replace(dest)
    save(out/'Reports'/(name+'.json'), dict(first=start, count=n, full_clip=metrics(m, data, p)))
    print(dest, start, n, flush=True)


if __name__ == '__main__':
    out = base(DEFAULT)
    ms = json.loads((out/'Reports/inventory.json').read_text('utf8'))
    for i in [3, 4, 5]:
        demo(ms[i], out)
    demo(ms[3], out, 5, True)
