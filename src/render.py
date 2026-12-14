"""原片逐帧单次几何变换。编码完成后核验成品，再从临时名称交付。"""
from fractions import Fraction
from pathlib import Path
import av
import numpy as np
import shutil
import subprocess as sp
from media import HIDDEN, inspect, run, save, tool
from color import write_cube
from samples import warp
import time
import uuid

PRESETS = ['保留 Log · HEVC 4:2:2 10 位', 'ProRes 422 HQ', 'DNxHR HQX', 'HEVC 10 位', 'H.264 1080p', '自定义']
SIZES = ['原尺寸', '2560 × 1440', '1920 × 1080', '1280 × 720']
CODECS = ['HEVC 422', 'ProRes', 'DNxHR', 'HEVC', 'H.264']


def available():
    enc = run([tool(), '-hide_banner', '-encoders']).decode(errors='replace')
    if 'hevc_nvenc' not in enc:
        return False
    try:
        run([tool(), '-v', 'error', '-f', 'lavfi', '-i', 'color=s=640x360,format=p210le', '-frames:v',
            '1', '-pix_fmt', '+p210le', '-c:v', 'hevc_nvenc', '-profile:v', 'rext', '-f', 'null', '-'])
        return True
    except Exception:
        return False


def verify(file, m, n, w, h, codec, full):
    with av.open(str(file)) as c:
        v = c.streams.video[0]
        if (v.width, v.height) != (w, h) or v.frames != n or v.average_rate != Fraction(m['fps']):
            raise ValueError('导出帧数、帧率或尺寸有误')
        if codec in [0, 1, 2] and v.format.name != 'yuv422p10le':
            raise ValueError('输出并非 10 位 4:2:2')
        if codec == 3 and v.format.name != 'yuv420p10le':
            raise ValueError('输出并非 10 位 HEVC')
        if codec == 0 and full and v.codec_context.color_range != 2:
            raise ValueError('未保留全范围')
        if m['audio']:
            if not c.streams.audio:
                raise ValueError('音轨缺失')
            a = c.streams.audio[0]
            if a.duration and abs(float(a.duration*a.time_base)-n/float(v.average_rate)) > .10:
                raise ValueError('音画时长异常')
        next(c.decode(v))
        return dict(frames=n, pix=v.format.name, full=v.codec_context.color_range == 2, fps=str(v.average_rate), width=w, height=h)


def unique(folder, stem, ext):
    path = folder/(stem+ext)
    k = 1
    while path.exists():
        k += 1
        path = folder/(stem+f'-v{k}'+ext)
    return path


def export(m, out, plan, settings, check=lambda: None, progress=lambda x: None):
    src = Path(m['path'])
    if inspect(src)['id'] != m['id']:
        raise ValueError('原片已改变，请重新导入')
    codec = settings.get('preset', 0)
    if codec == 5:
        codec = settings.get('codec', 0)
    height = [m['h'], 1440, 1080, 720][settings.get('size', 0)]
    if settings.get('preset') == 4:
        height = 1080
    h = min(height, m['h'])
    w = round(m['w']*h/m['h']/2)*2
    if codec == 2 and h < 720:
        raise ValueError('DNxHR 需要至少 720p')
    fps = float(Fraction(m['fps']))
    n = len(plan['shift'])
    begin = max(0, settings.get('start', 0))
    end = min(n, settings.get('end', n))
    if end <= begin:
        raise ValueError('导出区间为空')
    folder = out/'Exports'
    folder.mkdir(parents=True, exist_ok=True)
    estimate = w*h*(end-begin)*[.12, .7, .7, .08, .08][codec]
    if shutil.disk_usage(folder).free < estimate+512*1024**2:
        raise OSError('可用空间不足，请更换输出位置')
    burn = settings.get('burn', False)
    lut = settings.get('lut', '709')
    if burn and not lut:
        raise ValueError('烧录前请先选择 LUT')
    full = m['full'] and not burn and codec in (0, 3)
    name = src.stem+'-AeroStab'+('-709' if burn else '')
    dest = unique(folder, name, '.mov' if codec in (0, 1, 2) else '.mp4')
    tmp = folder/(uuid.uuid4().hex+'.part'+dest.suffix)
    lutfile = tmp.with_suffix('.cube')
    log = tmp.with_suffix('.txt')
    gpu = available() and not settings.get('cpu')
    q = str(settings.get('cq', 18))
    enc = [['-c:v', 'hevc_nvenc', '-profile:v', 'rext', '-pix_fmt', 'p210le'],
           ['-c:v', 'prores_ks', '-profile:v', '3', '-pix_fmt', 'yuv422p10le'],
           ['-c:v', 'dnxhd', '-profile:v', 'dnxhr_hqx', '-pix_fmt', 'yuv422p10le'],
           ['-c:v', 'hevc_nvenc', '-pix_fmt', 'p010le'], ['-c:v', 'h264_nvenc', '-pix_fmt', 'yuv420p']][codec]
    if codec in (0, 3, 4):
        if gpu:
            enc += ['-preset', 'p5', '-rc', 'vbr', '-cq', q, '-b:v', '0']
        else:
            enc = ['-c:v', 'libx264' if codec == 4 else 'libx265', '-pix_fmt',
                   {0: 'yuv422p10le', 3: 'yuv420p10le', 4: 'yuv420p'}[codec], '-preset', 'fast', '-crf', q]
    if codec in (0, 3):
        enc += ['-tag:v', 'hvc1']
    ir = 'full' if m['full'] else 'limited'
    orng = 'full' if full else 'limited'
    vf = [f'setparams=range={ir}:colorspace=bt709']
    if burn:
        write_cube(lutfile, lut, settings.get('amount', 100))
        vf += [f'scale=in_range={ir}:out_range=full:in_color_matrix=bt709', 'format=gbrp16le',
               'lut3d=file='+lutfile.name+':interp=tetrahedral', 'scale=in_range=full:out_range=limited:out_color_matrix=bt709', 'format=yuv422p10le']
        enc += ['-color_primaries', 'bt709', '-color_trc', 'bt709']
    elif ir != orng:
        vf += [f'scale=in_range={ir}:out_range={orng}']
    vf += ['setparams=range='+orng+':colorspace=bt709']
    args = [tool(), '-nostdin', '-v', 'error', '-f', 'rawvideo', '-video_size', f'{w}x{h}', '-pixel_format', 'yuv422p10le', '-framerate', m['fps'], '-i', 'pipe:0', '-ss', str(begin/fps), '-i', str(src), '-map', '0:v', '-map', '1:a:0?', '-map_metadata', '1', '-vf', ','.join(
        vf), *enc, '-color_range', 'pc' if full else 'tv', '-colorspace', 'bt709', '-c:a', 'pcm_s16le' if dest.suffix == '.mov' else 'aac', '-t', str((end-begin)/fps), '-movflags', '+faststart+write_colr', str(tmp)]
    start = time.monotonic()
    proc = None
    try:
        with log.open('wb') as err, av.open(str(src)) as c:
            v = c.streams.video[0]
            v.thread_type = 'AUTO'
            v.thread_count = 5
            proc = sp.Popen(args, stdin=sp.PIPE, stderr=err, creationflags=HIDDEN, cwd=folder)
            # 从入点前的关键帧开始解码。按原片时间戳定位，避免重编区间前的长段素材。
            seeked = begin > 0 and v.time_base is not None
            if seeked:
                try:
                    c.seek(int(begin / Fraction(m['fps']) / v.time_base) + (v.start_time or 0), stream=v)
                except (av.FFmpegError, ValueError):
                    seeked = False
                    c.seek(0)
            written = 0
            for index, f in enumerate(c.decode(v)):
                check()
                i = index
                if seeked:
                    if f.pts is None:
                        raise ValueError('缺少时间戳，无法精确定位区间')
                    i = round((f.pts - (v.start_time or 0)) * v.time_base * Fraction(m['fps']))
                if i < begin:
                    continue
                if i >= end:
                    break
                if i != begin + written:
                    raise ValueError('所选区间时间戳不连续，请核对原片帧率')
                written += 1
                f = f.reformat(format='yuv422p10le')
                for j, plane in enumerate(f.planes):
                    pixels = np.ndarray((plane.height, plane.width), np.uint16,
                                        buffer=plane, strides=(plane.line_size, 2))
                    result = warp(pixels, plan['shift'][i], plan['zoom'][i], m, w if not j else w//2, h,
                                  plan['skew'][i] if 'skew' in plan else None)
                    proc.stdin.write(memoryview(result).cast('B'))
                if (i-begin) % 6 == 0:
                    progress((i+1-begin)/(end-begin))
            proc.stdin.close()
            while proc.poll() is None:
                check()
                try:
                    proc.wait(.25)
                except sp.TimeoutExpired:
                    pass
            if proc.returncode:
                raise BrokenPipeError()
        info = verify(tmp, m, end-begin, w, h, codec, full)
        info.update(seconds=round(time.monotonic()-start, 2),
                    source=src.name, output=dest.name, settings=settings)
        tmp.rename(dest)
        save(out/'Reports'/(dest.name+'.json'), info)
        return dest
    except BrokenPipeError:
        raise RuntimeError(log.read_text('utf8', errors='replace')[-900:] or '编码器启动失败')
    finally:
        if proc and proc.poll() is None:
            proc.kill()
            proc.wait()
        for f in [tmp, log, lutfile]:
            f.unlink(missing_ok=True)
