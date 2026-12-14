"""离线画面运动估计，所有轨迹以原片像素表示。"""
from fractions import Fraction
import hashlib
import json
import uuid
import numpy as np
import av
from media import proxy
# 一维滤波直接复用 OpenCV，便携包无需引入 SciPy 运行库。
import cv2 as cv
import gyro
import formation
from natural import aircraft_lock, follow
cv.setNumThreads(3)
MODES = ['自然增稳', '主体锁定', '智能构图', '全局增稳', '陀螺仪实验', '视觉对照', '全机强锁 · 机体优先', '自然跟随 · 固定倍率', '飞机锁定']
DEFAULTS = dict(mode=0, strength=85, crop=125, quality=1, x=50, y=50, keys=[], roi=None)
STRONG = dict(DEFAULTS, mode=6, strength=100, crop=300)
NATURAL = dict(DEFAULTS, mode=7, strength=100, crop=210, rolling=85)
AIRCRAFT = dict(NATURAL, mode=8, target=0)


def blur(a, s):
    s = max(.5, s)
    kernel = cv.getGaussianKernel(2*int(s*4+.5)+1, s)
    return cv.filter2D(a.astype(np.float64, copy=False), -1, kernel, borderType=cv.BORDER_REPLICATE).reshape(a.shape)


def salient(gray, prev):
    h, w = gray.shape
    small = cv.resize(gray, (32, 18), interpolation=cv.INTER_AREA)
    mid = float(np.median(small))
    spread = float(np.median(np.abs(small-mid)))
    mask = cv.absdiff(gray, round(mid))
    _, mask = cv.threshold(mask, min(42, max(7, spread*3.7)), 255, cv.THRESH_BINARY)
    mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, _, stats, centers = cv.connectedComponentsWithStats(mask)
    if n <= 1:
        return None
    x, y, b, d, area = stats[1:].T
    ok = (area > max(9, w*h*.00007)) & (b < w*.82) & (d < h*.84) & (area > b*d*.08)
    if not ok.any():
        return None
    ref = np.array([w/2, h/2]) if prev is None else prev
    dist = np.linalg.norm((centers[1:]-ref)/[w, h], axis=1)
    score = ok*np.sqrt(area)/(1+(dist*(2 if prev is None else 6))**2)
    i = score.argmax()
    confidence = min(1, area[i]/(w*h*.0015))*min(1, 12/(spread+1))
    if prev is not None and dist[i] > .22:
        confidence *= .2
    # 连通域的质心不等于外接框的几何中心，单独记录以保护细长的边缘。
    rect_center = np.array([x[i]+b[i]/2, y[i]+d[i]/2])
    return centers[i+1]+.5, np.array([b[i], d[i]]), confidence, rect_center


def flow(prev, g, pts):
    if prev is None or pts is None or len(pts) < 3:
        return np.zeros(2), 0, None
    q, status, err = cv.calcOpticalFlowPyrLK(prev, g, pts, None, winSize=(19, 19), maxLevel=3)
    keep = (status.ravel() > 0) & (err.ravel() < 18)
    a = q[keep].reshape(-1, 2)
    if len(a) < 3:
        return np.zeros(2), 0, None
    dif = a-pts[keep].reshape(-1, 2)
    delta = np.median(dif, axis=0)
    good = np.linalg.norm(dif-delta, axis=1) < 2.5
    if good.sum() < 3 or np.linalg.norm(delta) > g.shape[1]*.16:
        return np.zeros(2), 0, None
    return np.median(dif[good], axis=0), min(1, good.sum()/10)*good.mean(), a[good].reshape(-1, 1, 2)


def measure(m, path, params, check, progress, span=None):
    w = [480, 640, 960][params['quality']]
    h = round(w*m['h']/m['w'])
    k = m['w']/w
    roi = params.get('roi')
    start = roi[0] if roi else -1
    ref = prev = pts = template = None
    track = []
    with av.open(str(path)) as c:
        v = c.streams.video[0]
        v.thread_type = 'AUTO'
        v.thread_count = 4
        first, last = span or (0, m['n'] or 10**10)
        if first:
            c.seek(int(first/float(v.average_rate)/float(v.time_base))+(v.start_time or 0), stream=v)
        for index, f in enumerate(c.decode(v)):
            i = round((f.pts-(v.start_time or 0))*float(v.time_base)*float(v.average_rate)) if span else index
            if i < first:
                continue
            if i >= last:
                break
            check()
            g = f.reformat(width=w, height=h, format='gray').to_ndarray()
            delta, fc, pts = flow(prev, g, pts)
            if pts is None or len(pts) < 25 or i % 6 == 0:
                pts = cv.goodFeaturesToTrack(g, 100, .008, 6, blockSize=5)
            if i == start:
                x, y, b, d = np.rint(np.array(roi[1:])*[w, h, w, h]).astype(int)
                template = g[y:y+d, x:x+b].copy()
                ref = np.array([x+b/2, y+d/2])
            hit = salient(g, ref)
            if template is not None and ref is not None:
                d, b = template.shape
                x, y = np.rint(ref+delta-[b/2, d/2]).astype(int)
                r = int(.12*w)
                l, t = max(0, x-r), max(0, y-r)
                zone = g[t:y+d+r, l:x+b+r]
                if zone.shape[0] >= d and zone.shape[1] >= b:
                    _, q, _, point = cv.minMaxLoc(cv.matchTemplate(zone, template, cv.TM_CCOEFF_NORMED))
                    if q > .55:
                        anchor = np.array(point)+[l+b/2, t+d/2]
                        if hit and np.all(abs(hit[0]-anchor) < np.array([b, d])*.7):
                            low = np.minimum(hit[3]-hit[1]/2, anchor-[b/2,d/2])
                            high = np.maximum(hit[3]+hit[1]/2, anchor+[b/2,d/2])
                            hit = (anchor, high-low, q, (low+high)/2)
                        else:
                            hit = (anchor, np.array([b,d]), q, anchor)
                        if q > .8:
                            a, e = point
                            template = cv.addWeighted(template, .9, zone[e:e+d, a:a+b], .1, 0)
                    else:
                        hit = None
            if hit is None:
                center = np.array([w/2, h/2])
                box = np.zeros(2)
                confidence = 0
                if template is None:
                    ref = None
            else:
                center, box, confidence, rect_center = hit
                ref = center
            if hit is None:
                rect_center = center
            scale = np.array([k, m['h']/h])
            track.append([*delta*scale, fc, *center*scale, *box*scale, confidence, *rect_center*scale])
            prev = g
            if i % 24 == 0:
                progress((i+1-first)/max(last-first, 1))
    if not track or (m['n'] and len(track) != last-first):
        raise ValueError('画面帧数不一致')
    return np.array(track)


def align(raw, imu):
    # 分轴寻找时间差与方向，仅使用留出样本验证通过的高频分量。
    n = len(raw)
    empty = np.zeros((n, 2))
    if imu is None or n < 90 or len(imu) != n:
        return empty, [0., 0.]
    a = imu-blur(imu, 3)
    b = raw[:, :2]-blur(raw[:, :2], 3)
    corr = []
    for k in range(2):
        valid = (raw[:, 2] > .35) & (np.arange(n) > 5) & (np.arange(n) < n-5)
        train = valid & (np.arange(n) % 5 != 0)
        test = valid & ~train
        best = (0, None)
        if train.sum() > 45 and test.sum() > 10:
            for j in range(2):
                for lag in range(-4, 5):
                    v = np.roll(a[:, j], lag)

                    def cosine(mask):
                        x, y = v[mask], b[mask, k]
                        return float(x@y/(np.linalg.norm(x)*np.linalg.norm(y)+1e-9))
                    score = cosine(train)
                    val = cosine(test)*np.sign(score)
                    q = min(abs(score), val)
                    if q > best[0]:
                        gain = np.clip(v[train]@b[train, k]/(v[train]@v[train]+1e-9), -1.3, 1.3)
                        best = q, v*gain
        corr.append(float(best[0]))
        if best[0] > .52:
            empty[5:-5, k] = best[1][5:-5]
    return empty, corr


def track_path(m, out, params, height):
    spec = (params['quality'], params.get('roi'), height)
    if params.get('local'):
        spec += tuple(params['local'])
    key = hashlib.sha1(str(spec).encode()).hexdigest()[:10]
    suffix = 'v13lut' if params['mode'] == 8 and not params.get('roi') else 'v2'
    return out/'Cache'/f"{m['id']}-{key}-{suffix}.npz"


def analyze_aircraft(m, out, params, check, progress, height, p):
    # 共用一份解码结果，切换锁定对象时只需读取另一条轨迹。
    if not p.exists():
        build_aircraft_cache(m, out, params, check, progress, height, p)
    target = params.get('target', 0)
    with np.load(p) as z:
        is_group = target == 2 or (target == 0 and bool(z['automatic']))
        raw = z['group' if is_group else 'single']
        formation.bridge_cloud(raw, z['cloud'], np.array([m['w'], m['h']]) / 2, float(Fraction(m['fps'])), blur)
        return raw, z['imu'], json.loads(str(z['info']))


def build_aircraft_cache(m, out, params, check, progress, height, p):
    raw, imu, info = analyze(m, out, dict(params, mode=7), check, lambda x: progress(0.30 * x), height)
    shapes = formation.observations(m, out, height, check, lambda x: progress(0.30 + 0.30 * x))
    source = proxy(m, out, height, check)
    shapes = formation.separate_trails(m, source, shapes, blur, check, lambda x: progress(0.60 + 0.10 * x))
    one, group, automatic, obs, keep, assisted = formation.tracks(
        m, raw, shapes, blur, source, check, lambda x: progress(0.70 + 0.06 * x)
    )
    info['lut_frames'] = assisted
    cloud = formation.object_flow(
        m, source, raw, one, group, obs, keep, blur, check, lambda x: progress(0.76 + 0.24 * x)
    )
    check()
    tmp = p.with_suffix('.' + uuid.uuid4().hex + '.tmp')
    try:
        with tmp.open('wb') as f:
            np.savez_compressed(
                f, single=one, group=group, automatic=automatic, cloud=cloud, imu=imu, info=json.dumps(info)
            )
        tmp.replace(p)
    finally:
        tmp.unlink(missing_ok=True)


def analyze(m, out, params, check=lambda: None, progress=lambda x: None, height=1080):
    p = track_path(m, out, params, height)
    if params['mode'] == 8 and not params.get('roi'):
        return analyze_aircraft(m, out, params, check, progress, height, p)
    if p.exists():
        with np.load(p) as z:
            return z['raw'], z['imu'], json.loads(str(z['info']))
    path = proxy(m, out, height, check)
    if params.get('local'):
        a, b = params['local']
        raw = analyze(m, out, dict(params, local=None, roi=None), check, progress, height)[0].copy()
        alt = measure(m, path, dict(params, quality=2), check, progress, (max(0, a-1), b+1))
        raw[a:b+1] = alt[-(b+1-a):]
    else:
        raw = measure(m, path, params, check, progress)
    try:
        imu, info = gyro.read(m, out)
    except Exception as ex:
        imu, info = None, {'error': str(ex)}
    fused, info['correlation'] = align(raw, imu)
    p.parent.mkdir(exist_ok=True, parents=True)
    with p.with_suffix('.tmp').open('wb') as f:
        np.savez_compressed(f, raw=raw, imu=fused, info=json.dumps(info))
    p.with_suffix('.tmp').replace(p)
    return raw, fused, info


def strong_lock(raw, half, fps, limits, strength, anchor):
    """在原片坐标中求允许的取景窗口。先保住完整轮廓，再满足锁定位置。"""
    n = len(raw)
    center = raw[:, 3:5]
    bbox = raw[:, 8:10] if raw.shape[1] >= 10 else center
    size = raw[:, 5:7]
    lo = np.clip(bbox-size/2, 0, 2*half)
    hi = np.clip(bbox+size/2, 0, 2*half)
    change = np.diff(center, axis=0, prepend=center[:1])
    disagreement = np.linalg.norm((change - raw[:, :2])/half, axis=1)
    confidence = raw[:, 7]*np.clip((.22-disagreement)/.16, 0, 1)
    visible = (size > 0).all(axis=1)
    valid = (confidence >= .42) & visible
    # 连续性检验防止云层和地面纹理短暂抢走跟踪。
    valid &= blur(valid.astype(float), max(1., fps*.045)) > .52
    edge = ((lo < 1) | (hi > 2*half-1)).any(axis=1)
    if not valid.any():
        return np.zeros_like(center), np.ones(n), np.zeros(n), np.ones(n, bool)
    frames = np.arange(n)
    focus = np.column_stack([np.interp(frames, frames[valid], x[valid]) for x in center.T])
    # 用光流估计相邻帧的快速位移，轮廓质心负责消除累计漂移。
    delta = np.diff(focus, axis=0, prepend=focus[:1])
    residual = raw[:, :2]-delta
    reliable = (raw[:, 2] > .45) & valid & np.r_[False, valid[:-1]]
    reliable &= (abs(residual) < half*.012).all(axis=1)
    acc = np.cumsum(residual*reliable[:, None], axis=0)
    focus += .65*(acc-blur(acc, 1.9))
    # 窗口半宽占原片半宽的比例。两侧各留输出宽高的 6%，额外覆盖采样误差。
    padding = np.maximum(half*.007, 2.)
    offset = np.clip(anchor, -.75, .75)
    left = (focus-lo+padding)/half/(.88+offset)
    right = (hi-focus+padding)/half/(.88-offset)
    required = np.maximum(left, right).max(axis=1)
    required = np.maximum(required, 1/limits).clip(0, 1)
    required[~valid] = 1.
    # 提前拉开构图，平稳收紧。宁可少放大，也不让单帧缩放产生抽动。
    window = max(1, round(fps*.55) | 1)
    broad = cv.dilate(required, np.ones((window, 1), np.uint8),
                      borderType=cv.BORDER_REPLICATE).ravel()
    scale = np.maximum(required, blur(broad, fps*.20))
    for v in (scale, scale[::-1]):
        for i in range(1, n):
            v[i] = max(v[i], v[i-1]-.48/fps)
    scale = np.maximum(scale, blur(scale, fps*.11)).clip(1/limits, 1.)
    extent = half*scale[:, None]
    # 同时满足原片边界和完整包围框，两者冲突时裁切中心允许偏离中心点。
    margin = extent*.12+padding
    guard_lo = np.maximum(0, lo-margin)
    guard_hi = np.minimum(2*half, hi+margin)
    lower = np.maximum(extent, guard_hi-extent)
    upper = np.minimum(2*half-extent, guard_lo+extent)
    target = focus-offset*extent
    # 靠近原片边缘时，提前缓慢让出构图空间，避免碰到边界后突然弹回。
    off_lo = (lower-target)/scale[:, None]
    off_hi = (upper-target)/scale[:, None]
    drift = np.clip(np.zeros_like(target), off_lo, off_hi)
    off_lo = (np.maximum(extent, np.minimum(hi+padding, 2*half)-extent)-target)/scale[:,None]
    off_hi = (np.minimum(2*half-extent, np.maximum(lo-padding, 0)+extent)-target)/scale[:,None]
    kernel = np.ones((max(3, round(.25*fps) | 1), 1), np.uint8)
    positive = cv.dilate(np.maximum(drift, 0), kernel)
    negative = cv.erode(np.minimum(drift, 0), kernel)
    drift = np.clip(blur(positive+negative, fps*.105), off_lo, off_hi)
    for width in (.085, .05, .025):
        anticip = blur(drift, fps*width)
        drift = np.clip(anticip, off_lo, off_hi)
    camera = target+drift*scale[:, None]
    missed = (abs(camera-target) > .025*half).any(axis=1)
    shift = (half-camera)*strength
    zoom = 1/(1-(1-scale)*strength.ravel())
    warn = (~valid) | edge | missed | (confidence < .7)
    return shift, zoom, confidence, warn


def solve(m, data, params):
    raw, imu, info = data
    n = len(raw)
    fps = float(Fraction(m['fps']))
    half = np.array([m['w'], m['h']])/2
    sigma = fps*.20

    def curve(key):
        keys = {0: params[key]}
        keys.update({int(k['frame']): k[key] for k in params.get('keys', []) if key in k})
        return np.interp(np.arange(n), sorted(keys), [keys[i] for i in sorted(keys)])
    strength = curve('strength')[:, None]/100
    limits = np.clip(curve('crop')/100, 1, 3)
    mode = params['mode']
    d = raw[:, :2].copy()
    if mode == 4:
        if not np.any(imu):
            raise ValueError('未通过同步验证，无法使用陀螺仪实验模式')
        d = imu
    elif mode != 5:
        weight = .25*(imu != 0)
        d += weight*(imu-(d-blur(d, 3)))
    path = d.cumsum(0)
    skew = np.zeros_like(d)
    protected = np.zeros(n, dtype=bool)
    if mode in (7, 8):
        anchor = np.column_stack([curve('x'),curve('y')])/50-1
        solver = aircraft_lock if mode == 8 else follow
        shift, zoom, score, warn, skew, protected = solver(m, raw, limits, strength, anchor, params, blur)
    elif mode == 6:
        anchor = np.column_stack([curve('x'),curve('y')])/50-1
        shift, zoom, score, warn = strong_lock(raw, half, fps, limits, strength, anchor)
    else:
        flow_conf = np.clip(blur(raw[:, 2], 2)*2, 0, 1)
        shift = (blur(path, sigma)-path)*flow_conf[:, None]
        center = raw[:, 3:5]
        conf = raw[:, 7].copy()
        jumps = np.linalg.norm(np.diff(center, axis=0, prepend=center[:1])/half, axis=1) > .24
        conf[jumps] *= .1
        # 排除贴边背景块和与相邻帧不连贯的观测。
        err = np.linalg.norm((np.diff(center, axis=0, prepend=center[:1])-raw[:, :2])/half, axis=1)
        conf *= np.clip((.09-err)/.065, 0, 1)
        inside = (abs(center-half)+raw[:, 5:7]*.48 <= half).all(axis=1)
        valid = (conf > .35) & inside
        trust = blur(conf*inside, 5).clip(0, 1)
        if valid.sum() >= 3 and mode not in (3, 4):
            traj = np.column_stack([np.interp(np.arange(n), np.where(valid)[0], x[valid]) for x in center.T])
            natural = blur(traj, sigma)
            anchor = np.column_stack([curve('x'), curve('y')])*half/50
            if mode == 1:
                target = anchor
            elif mode == 2:
                velocity = np.gradient(blur(traj, fps*.45), axis=0)
                target = .5*natural+.5*anchor-.12*half*np.tanh(velocity*fps/half)
            else:
                target = natural
            weight = (trust*np.clip((blur(valid.astype(float), 8)-.6)*3, 0, 1))[:, None]
            residual = target-traj-shift
            # 保留光流测量的快速运动，抑制轮廓变化造成的质心跳变。
            correction = blur(np.clip(residual, -half*.22, half*.22), 2.5)
            shift = shift+correction*weight
        elif mode in (3, 4):
            trust = flow_conf
        shift *= strength
        radius = half*(1-1/limits[:, None])
        shift = np.clip(shift, -radius, radius)
        # 从相邻画面提前预留移动空间，抑制反复推拉。
        need = np.max(abs(shift)/half, axis=1)
        envelope = cv.dilate(need, np.ones((max(1, round(fps*.9)), 1), np.uint8),
                             borderType=cv.BORDER_REPLICATE).ravel()
        crop = np.maximum(need, blur(envelope, fps*.22))
        crop = np.minimum(crop, 1-1/limits)
        # 在可用构图范围内保护观测到的画面主体。
        protect = valid & (trust > .68)
        edge = abs(center-half+shift)+raw[:, 5:7]*.55
        room = np.maximum(0, 1-(edge/half).max(axis=1))
        crop = np.where(protect, np.minimum(crop, room), crop)
        # 对上下界做双向速度限制，避免单帧放大倍率突变。
        for a in (crop, crop[::-1]):
            for i in range(1, n):
                a[i] = min(a[i], a[i-1]+.25/fps)
        crop = np.minimum(crop, blur(crop, fps*.08))
        radius = half*crop[:, None]
        shift = np.clip(shift, -radius, radius)
        # 缩小裁切时同步约束位移，避免原本完整的主体越过边界。
        bound = np.maximum(0, half-radius-raw[:, 5:7]*.5)
        low, high = half-center-bound, half-center+bound
        shift[protect] = np.clip(shift, low, high)[protect]
        shift = np.clip(shift, -radius, radius)
        # 屏蔽单帧离群观测造成的补偿脉冲。
        for a, r in ((shift, radius), (shift[::-1], radius[::-1])):
            for i in range(1, n):
                a[i] = np.clip(np.clip(a[i], a[i-1]-half*.052, a[i-1]+half*.052), -r[i], r[i])
        zoom = 1/(1-crop)
        score = np.maximum(trust, flow_conf*.7)
        warn = (score < .35) | (need >= 1-1/limits-1e-5) | (valid & (crop+1e-5 < need))
    for region in params.get('regions', []):
        a, b = region['range']
        alt = solve(m, data, dict(params, **region['options'], keys=[], regions=[]))
        x = np.arange(n)
        blend = np.minimum(x-a+1, b-x+1).clip(0, 8)/8
        # 在反向缩放空间插值，保持变换的边界约束。
        shift += (alt['shift']-shift)*blend[:, None]
        zoom = 1/((1-blend)/zoom+blend/alt['zoom'])
        skew += (alt['skew']-skew)*blend[:,None]
        warn[blend > .5] = alt['warn'][blend > .5]
        protected[blend > 0] &= alt['protected'][blend > 0]
    return dict(shift=shift, zoom=zoom, confidence=score, warn=warn, path=path, skew=skew, protected=protected)


def metrics(m, data, plan):
    raw = data[0]
    good = (raw[:, 7] > .55) & (plan['confidence'] > .68)
    diff = np.diff(raw[:, 3:5], axis=0, prepend=raw[:1, 3:5])
    good &= np.linalg.norm(diff-raw[:, :2], axis=1) < m['w']*.012
    good[1:] &= np.linalg.norm(np.diff(raw[:, 3:5], axis=0), axis=1) < m['w']*.09
    half = np.array([m['w'], m['h']])/2
    a = raw[:, 3:5]-half
    b = (a+plan['shift']+plan.get('skew',0)*a[:,1:2])*plan['zoom'][:, None]
    keep = good[2:] & good[:-2] & good[1:-1]

    def jitter(x):
        return round(float(np.median(np.linalg.norm(np.diff(x, n=2, axis=0)[keep], axis=1))), 3) if keep.any() else None
    return dict(frames=len(a), valid_triplets=int(keep.sum()), before=jitter(a), after=jitter(b),
                max_zoom=round(float(plan['zoom'].max()), 4), alerts=int(plan['warn'].sum()), gyro=data[2])


def solve_span(m, data, params, start, end):
    """仅用入点至出点的画面决定固定倍率，原始时间轴索引保持不变。"""
    n = len(data[0])
    if not (0 <= start < end <= n):
        raise ValueError('入点和出点超出视频范围')
    if start == 0 and end == n:
        return solve(m, data, params)
    options = dict(params, keys=[], regions=[])
    # 两端按完整关键帧曲线取值，区间内仅保留中间关键帧。
    last = {'frame': end-start-1}
    for key in ('strength', 'crop', 'x', 'y'):
        points = {0: params[key]}
        points.update({int(k['frame']): k[key] for k in params.get('keys', []) if key in k})
        xx = sorted(points)
        first_value, last_value = np.interp([start, end-1], xx, [points[i] for i in xx])
        options[key], last[key] = float(first_value), float(last_value)
    options['keys'] = [dict(k, frame=k['frame']-start) for k in params.get('keys', [])
                       if start < k['frame'] < end-1]
    if end-start > 1:
        options['keys'].append(last)
    for r in params.get('regions', []):
        a, b = r['range']
        if b >= start and a < end:
            options['regions'].append(dict(r, range=[max(a-start, 0), min(b, end-1)-start]))
    part = solve(m, (data[0][start:end], data[1][start:end], data[2]), options)
    result = {}
    for key, v in part.items():
        arr = np.zeros((n,)+v.shape[1:], dtype=v.dtype)
        if key == 'zoom':
            arr.fill(1.)
        arr[start:end] = v
        result[key] = arr
    return result
