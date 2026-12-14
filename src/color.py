"""监看和导出共享的颜色变换。输入输出均为 RGB。"""
import numpy as np
import cv2
from pathlib import Path
from functools import lru_cache


def rec709(rgb):
    code = rgb*1023.
    linear = np.where(code >= 171.2102946929, 10**((code-420)/261.5)
                      * .19-.01, (code-95)*.01125/(171.2102946929-95))
    matrix = np.array([[1.626947, -.540138, -.086809], [-.178515, 1.417940, -.239425],
                      [-.044436, -.195919, 1.240355]], np.float32)
    # 将 S-Gamut3.Cine 线性信号转换到 709 并保留高光过渡。
    x = np.maximum(linear@matrix.T, 0)
    x = np.where(x > .70, .70+.30*(1-np.exp(-np.maximum(0, x-.70)/.30)), x)
    return np.where(x < .018, 4.5*x, 1.099*np.power(x, .45)-.099).clip(0, 1)


@lru_cache(maxsize=5)
def cube(path, stamp=0):
    if path == '709':
        n = 49
        b, g, r = np.mgrid[0:n, 0:n, 0:n].astype(np.float32)/(n-1)
        return rec709(np.stack((r, g, b), axis=-1)), np.zeros(3), np.ones(3)
    rows = []
    n = 0
    lo, hi = np.zeros(3), np.ones(3)
    for line in Path(path).read_text('utf-8-sig').splitlines():
        fields = line.split('#')[0].split()
        if not fields or fields[0] == 'TITLE':
            continue
        if fields[0] == 'LUT_3D_SIZE':
            n = int(fields[1])
        elif fields[0] == 'DOMAIN_MIN':
            lo = np.array(fields[1:], float)
        elif fields[0] == 'DOMAIN_MAX':
            hi = np.array(fields[1:], float)
        elif len(fields) == 3:
            rows.append(list(map(float, fields)))
        else:
            raise ValueError('需要标准 3D .cube LUT')
    if not 2 <= n <= 129 or len(rows) != n**3 or np.any(hi <= lo) or not np.isfinite(rows).all():
        raise ValueError('LUT 数据不完整')
    return np.array(rows, np.float32).reshape(n, n, n, 3), lo, hi


def monitor(rgb, path='709', amount=100):
    if not path or amount <= 0:
        return rgb
    if path == '709':
        # 对监看使用一维查表与矩阵，避免逐像素 Python 循环。
        linear = cv2.LUT(rgb, inverse())
        x = cv2.transform(linear, MAT)
        out = display()[np.clip(x*4096, 0, 12288).astype(np.uint16)]
    else:
        table, lo, hi = cube(path, Path(path).stat().st_mtime_ns)
        n = len(table)
        a = np.clip((rgb-lo*255)*((n-1)/(255*(hi-lo))), 0, n-1)
        i = np.minimum(a.astype(np.int32), n-2)
        f = (a-i).astype(np.float32)
        r, g, b = cv2.split(i)
        u, v, w = [q[..., None] for q in cv2.split(f)]

        def plane(z):
            return (1-v)*((1-u)*table[z, g, r]+u*table[z, g, r+1])+v*((1-u)*table[z, g+1, r]+u*table[z, g+1, r+1])
        out = np.clip(255*((1-w)*plane(b)+w*plane(b+1)), 0, 255).astype(np.uint8)
    return out if amount == 100 else cv2.addWeighted(rgb, 1-amount/100, out, amount/100, 0)


MAT = np.array([[1.626947, -.540138, -.086809], [-.178515, 1.417940, -.239425],
               [-.044436, -.195919, 1.240355]], np.float32)


@lru_cache
def inverse():
    c = np.arange(256, dtype=np.float32)*1023/255
    return np.where(c >= 171.2102946929, 10**((c-420)/261.5)*.19-.01, (c-95)*.01125/(171.2102946929-95))


@lru_cache
def display():
    x = np.arange(12289, dtype=np.float32)/4096
    x = np.where(x > .7, 1-.30*np.exp(-np.maximum(0, x-.7)/.30), x)
    return np.rint(255*np.where(x < .018, 4.5*x, 1.099*x**.45-.099)).astype(np.uint8)


def write_cube(file, path, amount):
    table, lo, hi = cube(path, 0 if path == '709' else Path(path).stat().st_mtime_ns)
    n = len(table)
    b, g, r = np.mgrid[0:n, 0:n, 0:n]/(n-1)
    mix = amount/100
    data = table*mix+(lo+np.stack((r, g, b), axis=-1)*(hi-lo))*(1-mix)
    with file.open('w', encoding='ascii') as f:
        f.write(f'LUT_3D_SIZE {n}\n')
        for tag, row in [('MIN', lo), ('MAX', hi)]:
            f.write('DOMAIN_'+tag+' '+' '.join(map(str, row))+'\n')
        np.savetxt(f, data.reshape(-1, 3), fmt='%.7f')
