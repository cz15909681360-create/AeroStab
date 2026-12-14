"""从天空中提取单机和编队的候选轮廓。保存观测，构图和运动求解可独立重算。"""

from fractions import Fraction
from functools import lru_cache
import uuid

import av
import cv2 as cv
import numpy as np

from color import monitor
from media import proxy

# 每个候选包含质心、外框宽高、外框中心、面积、对比度、轮廓边缘梯度。
TARGETS = ['自动识别 · 整队优先', '只锁单机', '锁定整队']
MAX_SHAPES = 16
CLOSE = np.ones((3, 3), np.uint8)
SKY = np.ones((19, 23), np.uint8)


def observation_path(m, out, height):
    return out / 'Cache' / f'{m["id"]}-{height}-air13.npz'


def _components(g, contrast, threshold, result):
    h, w = g.shape
    mask = cv.compare(contrast, int(threshold), cv.CMP_GE)
    mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, CLOSE)
    n, labels, stats, centers = cv.connectedComponentsWithStats(mask)
    if n <= 1:
        return
    x, y, b, d, area = stats[1:].T
    ok = (
        (area > max(w * h * 0.00004, 5))
        & (b > 0.005 * w)
        & (d > 0.003 * w)
        & (b < 0.9 * w)
        & (d < 0.94 * h)
        & (area > 0.072 * b * d)
    )
    chosen = np.flatnonzero(ok)
    if not len(chosen):
        return
    ordered = chosen[np.argsort(-area[chosen])]
    for k, i in enumerate(ordered[:MAX_SHAPES]):
        left, top, width, height, pixels = stats[i + 1]
        loc = np.s_[top : top + height, left : left + width]
        c = contrast[loc]
        mat = cv.compare(labels[loc], int(i + 1), cv.CMP_EQ)
        strength = cv.mean(c, mask=mat)[0]
        crop = g[max(0, top - 1) : top + height + 1, max(0, left - 1) : left + width + 1]
        edge = cv.morphologyEx(crop, cv.MORPH_GRADIENT, CLOSE)
        q = -max(2, (width + height) // 3)
        sharp = np.partition(edge.ravel(), q)[q]
        result[k] = [
            *centers[i + 1] + 0.5,
            width,
            height,
            left + width / 2,
            top + height / 2,
            pixels,
            strength,
            sharp,
        ]


def detect(rgb):
    # 明度背景取局部闭运算，减少长焦暗角干扰。高饱和度烟带降低权重。
    h, w = rgb.shape[:2]
    rr, gg, bb = cv.split(rgb)
    g = cv.max(rr, cv.max(gg, bb))
    tiny = cv.resize(g, (104, 58), interpolation=cv.INTER_AREA)
    sky = cv.morphologyEx(tiny, cv.MORPH_CLOSE, SKY)
    sky = cv.resize(sky, (w, h), interpolation=cv.INTER_LINEAR)
    sat = cv.subtract(g, cv.min(rr, cv.min(gg, bb)))
    extra = cv.subtract(sat, float(np.median(sat[::12, ::12]) + 3))
    contrast = cv.subtract(cv.subtract(sky, g), extra)
    hist = cv.calcHist([contrast], [0], None, [256], [0, 256]).ravel()
    peak = 255 - int(np.searchsorted(np.cumsum(hist[::-1]), max(10, int(h * w * 0.00010))))
    result = np.zeros((2, MAX_SHAPES, 9), np.float32)
    if peak >= 4:
        # 一层尽量覆盖翼尖，另一层分开相连的轮廓与烟带。
        _components(g, contrast, max(3, round(0.48 * peak)), result[0])
        _components(g, contrast, max(4, round(0.65 * peak)), result[1])
    return result


def trail_mask(shapes, half, fps, blur):
    a = shapes[:, 0]
    w, h = (a[:, :, 2:4] / (2 * half)).transpose(2, 0, 1)
    edge = (abs(a[:, :, 4:6] - half) + a[:, :, 2:4] / 2 > half * 0.994).any(2)
    thin = ((w > 0.37) & (w > 0.96 * h)) | ((h > 0.59) & (h > 2.5 * w))
    sharp = (a[:, :, 8] >= 0.42 * a[:, :, 7]) & (a[:, :, 8] >= 7) & (a[:, :, 6] > 40)
    inner = shapes[:, 1]
    parts = (inner[:, :, 6] > 50) & (inner[:, :, 8] >= 0.53 * inner[:, :, 7])
    hit = (thin & edge & sharp).any(1) & (parts.sum(1) >= 3) & (sharp.sum(1) < 12)
    support = blur(hit.astype(float), fps * 0.34)
    active = support > 0.41
    if not active.any():
        return active
    return cv.dilate(active.astype(np.uint8), np.ones((round(fps * 3.2) | 1, 1), np.uint8)).ravel() > 0


def smoke_cores(rgb):
    h, w = rgb.shape[:2]
    r, g, b = cv.split(rgb)
    top = cv.max(r, cv.max(g, b))
    low = cv.min(r, cv.min(g, b))
    tiny = cv.resize(top, (104, 58), interpolation=cv.INTER_AREA)
    # 隔离亮烟，降低亮烟两侧的虚假暗纹。
    typical = cv.medianBlur(tiny, 9)
    sky = cv.morphologyEx(cv.min(tiny, cv.add(typical, 3)), cv.MORPH_CLOSE, SKY)
    sky = cv.resize(sky, (w, h), interpolation=cv.INTER_LINEAR)
    sat = cv.subtract(top, low)
    neutral = cv.countNonZero(cv.compare(sat, 7, cv.CMP_GE)) < w * h * 0.009
    if neutral:
        # 白烟附近用小邻域估计背景，以免烟带上下的正常天空被误判为整片暗色机体。
        local = cv.morphologyEx(top, cv.MORPH_CLOSE, np.ones((13, 13), np.uint8))
        contrast = cv.subtract(local, top)
        hist = cv.calcHist([contrast], [0], None, [256], [0, 256]).ravel()
        peak = 255 - int(np.searchsorted(np.cumsum(hist[::-1]), max(15, int(w * h * 0.0002))))
        result = np.zeros((2, MAX_SHAPES, 9), np.float32)
        if peak >= 5:
            for k, factor in enumerate((0.46, 0.61)):
                _components(top, contrast, max(4, round(factor * peak)), result[k])
            result[:, :, 8] = np.minimum(result[:, :, 8], 2 * result[:, :, 7])
        return result
    extra = cv.subtract(sat, float(np.median(sat[::12, ::12]) + 3))
    contrast = cv.subtract(cv.subtract(sky, top), extra)
    hist = cv.calcHist([contrast], [0], None, [256], [0, 256]).ravel()
    peak = 255 - int(np.searchsorted(np.cumsum(hist[::-1]), max(12, int(h * w * 0.00015))))
    result = np.zeros((2, MAX_SHAPES, 9), np.float32)
    if peak < 5:
        return result
    for idx, k in enumerate([0.78, 0.84]):
        seed = cv.compare(contrast, max(4, round(peak * k)), cv.CMP_GE)
        seed = cv.morphologyEx(seed, cv.MORPH_OPEN, CLOSE)
        mask = cv.dilate(seed, np.ones((7, 7), np.uint8))
        band = cv.bitwise_and(mask, contrast)
        _components(top, band, max(3, round(0.46 * peak)), result[idx])
    return result


def separate_trails(m, source, shapes, blur, check, progress):
    """长条轮廓反复触边、同时有多个独立深色核心时，重看相邻帧的局部对比度。"""
    half = np.array([m['w'], m['h']]) / 2
    fps = float(Fraction(m['fps']))
    needed = trail_mask(shapes, half, fps, blur)
    if not needed.any():
        return shapes
    result = shapes.copy()
    w = min(m['w'], 640)
    h = round(w * m['h'] / m['w'])
    scale = np.array([m['w'] / w, m['h'] / h] * 3)
    last = np.flatnonzero(needed)[-1]
    rescale = av.video.reformatter.VideoReformatter()
    with av.open(str(source)) as c:
        v = c.streams.video[0]
        v.thread_type = 'AUTO'
        v.thread_count = 3
        for i, f in enumerate(c.decode(v)):
            check()
            if i > last:
                break
            if needed[i]:
                rgb = rescale.reformat(
                    f, width=w, height=h, format='rgb24', src_colorspace='ITU709'
                ).to_ndarray()
                cores = smoke_cores(rgb)
                cores[:, :, :6] *= scale
                result[i] = cores
            if i % 18 == 0:
                progress((i + 1) / (last + 1))
    return result


def observations(m, out, height=1080, check=lambda: None, progress=lambda f: None):
    file = observation_path(m, out, height)
    if file.exists():
        with np.load(file) as z:
            return z['shapes']
    source = proxy(m, out, height, check)
    w = min(m['w'], 640)
    h = round(w * m['h'] / m['w'])
    records = []
    rescale = av.video.reformatter.VideoReformatter()
    with av.open(str(source)) as c:
        v = c.streams.video[0]
        v.thread_type = 'AUTO'
        v.thread_count = 3
        for i, f in enumerate(c.decode(v)):
            check()
            rgb = rescale.reformat(f, width=w, height=h, format='rgb24', src_colorspace='ITU709').to_ndarray()
            records.append(detect(rgb))
            if i % 18 == 0:
                progress((i + 1) / max(m['n'], 1))
    if not records or (m['n'] and len(records) != m['n']):
        raise ValueError('编队分析帧数与原片不符')
    shapes = np.array(records)
    shapes[:, :, :, :6] *= np.array([m['w'] / w, m['h'] / h] * 3)
    file.parent.mkdir(parents=True, exist_ok=True)
    tmp = file.with_suffix('.' + uuid.uuid4().hex + '.tmp')
    try:
        with tmp.open('wb') as f:
            np.savez_compressed(f, shapes=shapes)
        tmp.replace(file)
    finally:
        tmp.unlink(missing_ok=True)
    return shapes


def select_candidates(shapes, half):
    # 先从宽松轮廓取机体边界，再用梯度排除缓慢变化的暗角及云块。
    a = shapes[:, 0].astype(float)
    size = a[:, :, 2:4]
    box = a[:, :, 4:6]
    area, contrast, sharp = a[:, :, 6], a[:, :, 7], a[:, :, 8]
    border = (abs(box - half) + size / 2 >= half - 2).sum(axis=2)
    good = (sharp >= 4) & (sharp >= contrast * 0.49) & (area > 11)
    good &= ((size / (2 * half)) < [0.85, 0.90]).all(axis=2)
    good &= (border == 0) | ((border == 1) & (sharp > 6) & (contrast > 5.5))
    scale = max(1.0, 2 * half[0] / 640.0)
    good &= area / np.maximum(size[:, :, 0] * size[:, :, 1] / scale**2, 1) > 0.088
    ok = np.where(good, area, 0)
    largest = np.max(ok, axis=1, keepdims=True)
    strongest = np.max(np.where(good & (area >= 0.30 * largest), sharp, 0), axis=1, keepdims=True)
    group = good & (area >= 0.13 * largest) & (sharp >= 0.36 * strongest)
    broad = (group.sum(axis=1) > 12) | (ok.sum(axis=1) > np.prod(half * 2 / scale) * 0.32)
    broad |= (sharp >= 5).sum(axis=1) >= 14
    group[broad] = False
    # 外轮廓与烟带相连时，用较深的内部轮廓剔除拖在构图外的细长尾迹。
    core = shapes[:, 1]
    for i, j in zip(*np.where(group & ((size[:, :, 0] > half[0] * 0.42) | (size[:, :, 1] > half[1] * 0.8)))):
        inner = core[i]
        rel = abs(inner[:, 4:6] - box[i, j])
        idx = (
            (inner[:, 6] > area[i, j] * 0.25)
            & (inner[:, 8] >= sharp[i, j] * 0.55)
            & (rel < size[i, j] * 0.53).all(1)
        )
        if idx.sum() == 1:
            item = inner[idx][0]
            ratio = item[2:4] / size[i, j]
            if ratio.min() < 0.72 and ratio.max() > 0.7 and item[6] >= area[i, j] * 0.45:
                a[i, j] = item
    return a, group


def connected(obs, keep, flow, half):
    """按相邻帧的画面位移匹配各个轮廓，保留有时间连续性的成员。"""
    if len(obs) < 3:
        return keep
    active = np.zeros_like(keep)
    # 分块处理，内存用量与最长镜头无关。
    for t in range(1, len(obs), 256):
        here = slice(t, min(t + 256, len(obs)))
        last = slice(t - 1, here.stop - 1)
        a, b = obs[here, :, None, :], obs[last, None, :, :]
        dx = (a[:, :, :, :2] - b[:, :, :, :2] - flow[here, None, None, :]) / half
        distance = np.sum(dx**2, axis=3)
        ratio = a[:, :, :, 6] / np.maximum(b[:, :, :, 6], 1)
        radius = np.maximum(0.025, 0.19 * np.max(a[:, :, :, 2:4] / half, axis=3))
        both = keep[here, :, None] & keep[last, None, :]
        link = both & (ratio > 0.26) & (ratio < 3.9) & (distance < radius**2)
        active[here] |= link.any(axis=2)
        active[last] |= link.any(axis=1)
    return active


@lru_cache(maxsize=1)
def log_lut():
    """用与 709 监看相同的逆曲线和显示曲线生成中性亮度表。"""
    ramp = np.repeat(np.arange(256, dtype=np.uint8)[:, None, None], 3, axis=2)
    return monitor(ramp, '709', 100)[:, 0, 0].copy()


def lut_luma(rgb):
    # 把天空放到查表曲线的高反差段，避免亮云和机身同时映射到白色。
    y = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)
    mid = int(np.median(y[::12, ::12]))
    return cv.LUT(y, log_lut()[np.clip(np.arange(256) - mid + 132, 0, 255)])


def lut_detect(rgb):
    y = lut_luma(rgb)
    # 缩小后估计本地天空亮度，减少云纹及暗角干扰
    small = cv.resize(y, (176, 99), interpolation=cv.INTER_AREA)
    sky = cv.morphologyEx(small, cv.MORPH_CLOSE, np.ones((19, 21), np.uint8))
    contrast = cv.subtract(cv.resize(sky, y.shape[::-1], interpolation=cv.INTER_LINEAR), y)
    hist = cv.calcHist([contrast], [0], None, [256], [0, 256]).ravel()
    peak = 255 - int(np.searchsorted(np.cumsum(hist[::-1]), max(16, int(y.size * 0.00025))))
    result = np.zeros((2, MAX_SHAPES, 9), np.float32)
    if peak >= 9:
        for k, factor in enumerate((0.44, 0.61)):
            _components(y, contrast, max(7, round(factor * peak)), result[k])
    return result


def fill_members(raw, obs, keep, alt, need, expected, half, span):
    """只补与近期稳定成员尺寸、位置和运动一致的轮廓，已有成员保持不变。"""
    extra, ok = select_candidates(alt, half)
    sharp, contrast = extra[:, :, 8], extra[:, :, 7]
    ok &= (sharp >= 11) & (sharp >= 0.62 * contrast) & (contrast >= 8) & (extra[:, :, 6] > 60)
    ok = connected(extra, ok, raw[:, :2], half)
    path = np.cumsum(raw[:, :2], axis=0)
    count = keep.sum(1)
    added = np.zeros(len(keep), bool)
    for i in np.flatnonzero(need & ok.any(1)):
        left = max(0, i - span)
        refs = np.flatnonzero(count[left : i + span + 1] >= expected[i]) + left
        if not len(refs):
            continue
        ref = refs[np.argmin(abs(refs - i))]
        prev = obs[ref, keep[ref]]
        forecast = prev[:, :2] + path[i] - path[ref]
        for item in extra[i, ok[i]]:
            if keep[i].sum() >= expected[i]:
                break
            size = item[2:4]
            # 剔除已捕获的同一成员、烟带分叉以及面积悬殊的斑块。
            used = obs[i, keep[i]]
            if (abs(used[:, :2] - item[:2]) < 0.43 * (size + used[:, 2:4])).all(1).any():
                continue
            ratio = item[6] / np.maximum(prev[:, 6], 1)
            distance = np.linalg.norm((forecast - item[:2]) / half, axis=1)
            radius = 0.035 + 0.003 * abs(i - ref) + 0.29 * np.max(prev[:, 2:4] / half, axis=1)
            if not ((distance < radius) & (ratio > 0.30) & (ratio < 3.25)).any():
                continue
            slot = np.flatnonzero(~keep[i])[0]
            obs[i, slot] = item
            keep[i, slot] = True
            added[i] = True
    return int(added.sum())


def recover_log(m, source, raw, obs, keep, blur, check, progress):
    """S-Log3 的第二次识别只在连续缺员处运行，独立于预览 LUT 与导出设置。"""
    if 's-log3' not in m.get('gamma', '').lower():
        return 0
    fps = float(Fraction(m['fps']))
    count = keep.sum(1).astype(np.uint8)
    stable = cv.erode(count, np.ones((round(0.09 * fps) | 1, 1), np.uint8))
    span = round(fps * 0.34)
    expected = cv.dilate(stable, np.ones((2 * span + 1, 1), np.uint8)).ravel()
    need = expected > count
    need &= blur(need.astype(float), 0.045 * fps) > 0.22
    if not need.any():
        return 0
    mask = cv.dilate(need.astype(np.uint8), np.ones((3, 1), np.uint8)).ravel()
    last = np.flatnonzero(mask)[-1]
    w = min(640, m['w'])
    h = round(w * m['h'] / m['w'])
    scale = np.array([m['w'] / w, m['h'] / h] * 3)
    alt = np.zeros((len(obs), 2, MAX_SHAPES, 9), np.float32)
    fmt = av.video.reformatter.VideoReformatter()
    with av.open(str(source)) as c:
        v = c.streams.video[0]
        v.thread_type = 'AUTO'
        v.thread_count = 3
        for i, f in enumerate(c.decode(v)):
            check()
            if i > last:
                break
            if mask[i]:
                rgb = fmt.reformat(f, width=w, height=h, format='rgb24', src_colorspace='ITU709').to_ndarray()
                alt[i] = lut_detect(rgb)
                alt[i, :, :, :6] *= scale
            if i % 18 == 0:
                progress((i + 1) / (last + 1))
    return fill_members(raw, obs, keep, alt, need, expected, np.array([m['w'], m['h']]) / 2, span)


def main_track(obs, keep, flow, half):
    """只锁单机时，优先跟随与上一帧位置及尺寸连续的候选。"""
    n = len(obs)
    area = obs[:, :, 6]
    score = np.sqrt(area) * keep / (1 + 3 * np.sum(((obs[:, :, :2] - half) / half) ** 2, axis=2))
    best = np.argmax(score, axis=1)
    # 只有同一帧存在多个候选时，才需要比较前一帧指向的对象。
    for i in np.flatnonzero(keep.sum(1) > 1):
        if i == 0 or not keep[i - 1, best[i - 1]]:
            continue
        prev = obs[i - 1, best[i - 1]]
        dist = np.sum(((obs[i, :, :2] - prev[:2] - flow[i]) / half) ** 2, axis=1)
        ratio = np.minimum(area[i], prev[6]) / np.maximum(area[i], prev[6])
        best[i] = np.argmax(score[i] * (0.25 + ratio) / (1 + 180 * dist))
    return obs[np.arange(n), best]


def tracks(m, raw, shapes, blur, source=None, check=lambda: None, progress=lambda f: None):
    """单机与整队始终各存一条轨迹，界面切换时不用再次解码。"""
    half = np.array([m['w'], m['h']]) / 2
    fps = float(Fraction(m['fps']))
    obs, keep = select_candidates(shapes, half)
    keep = connected(obs, keep, raw[:, :2], half)
    assisted = recover_log(m, source, raw, obs, keep, blur, check, progress) if source is not None else 0
    count = keep.sum(1)
    visible = count > 0
    single = main_track(obs, keep, raw[:, :2], half)
    mid = obs[:, :, 4:6]
    size = obs[:, :, 2:4]
    low = np.where(keep[:, :, None], mid - size / 2, 2 * half).min(1)
    high = np.where(keep[:, :, None], mid + size / 2, 0.0).max(1)
    dims = np.maximum(high - low, 0.0)
    diagonal = np.linalg.norm(size, axis=2)
    margin = ((abs(mid - half) + size / 2) < half - 4).all(2)
    separate = np.linalg.norm(dims, axis=1) > 1.32 * np.where(keep, diagonal, 0.0).max(1)
    evidence = separate & ((keep & margin).sum(1) >= 2)
    supported = blur(evidence.astype(float), max(1.0, fps * 0.13)) > 0.68
    # 只要有连续数秒的可信多机画面，哪怕后半段全是空镜也保留编队。
    sustained = np.flatnonzero(np.diff(np.r_[0, supported, 0])).reshape(-1, 2)
    longest = max((end - start for start, end in sustained), default=0)
    automatic = bool(
        supported.sum() >= min(len(raw) * 0.42, max(fps * 0.42, len(raw) * 0.075)) or longest > 1.35 * fps
    )
    one = np.column_stack(
        (raw[:, :3], single[:, :4], visible.astype(float), single[:, 4:6], count, np.zeros(len(raw)))
    )
    one[~visible, 3:5] = half
    one[~visible, 5:7] = 0.0
    one[~visible, 8:10] = half
    group = one.copy()
    group[:, 11] = 1.0
    group[:, 3:5] = group[:, 8:10] = (high + low) / 2
    group[:, 5:7] = dims
    if source is not None:
        return one, group, automatic, obs, keep, assisted
    return one, group, automatic


def _features(gray, objects, scale):
    # 每个成员限制取点数量，避免最近或反差最大的一架完全支配编队。
    pieces, tags = [], []
    h, w = gray.shape
    for j, item in enumerate(objects):
        mid = item[4:6] / scale
        radius = item[2:4] * 0.52 / scale + 3
        l, t = np.maximum(0, np.floor(mid - radius).astype(int))
        r, b = np.minimum([w, h], np.ceil(mid + radius).astype(int))
        if r - l < 5 or b - t < 5:
            continue
        corners = cv.goodFeaturesToTrack(
            gray[t:b, l:r], 64 if len(objects) == 1 else 22, 0.018, 4.0, blockSize=5
        )
        if corners is not None:
            corners[:, 0, :] += [l, t]
            pieces.append(corners)
            tags.append(np.full(len(corners), j))
    if not pieces:
        return None, None
    return np.concatenate(pieces), np.concatenate(tags)


def _translation(a, b, center, scale):
    if len(a) < 3:
        return None
    # 只取相似变换在主体中心的位移，不把机体转向、缩放应用到图像。
    mat, inliers = cv.estimateAffinePartial2D(
        a, b, method=cv.RANSAC, ransacReprojThreshold=1.35, maxIters=90, confidence=0.98, refineIters=6
    )
    if mat is None or inliers.sum() < 3:
        return None
    c = center / scale
    linear = mat[:, :2] - np.eye(2)
    offset = linear @ c + mat[:, 2]
    if np.linalg.norm(linear) > 0.16 or np.linalg.norm(offset) > 150:
        return None
    if np.linalg.norm(offset - np.median(b - a, axis=0)) > 6:
        offset = np.median((b - a)[inliers.ravel() > 0], axis=0)
    confidence = min(1.0, inliers.sum() / 10.0) * min(1.0, 1.6 * inliers.mean())
    return [*(offset * scale), confidence]


def missing(raw, fps, blur):
    """连续弱观测才启动背景测量，单帧掉点仍由主体轨迹插值。"""
    weak = (raw[:, 2] < 0.35) | (raw[:, 7] < 0.45)
    weak[0] = False
    gaps = blur(weak.astype(float), 0.095 * fps) > 0.32
    kernel = np.ones((round(fps * 0.66) | 1, 1), np.uint8)
    nearby = cv.dilate(gaps.astype(np.uint8), kernel).ravel() > 0
    return weak, nearby


def cloud_image(plane):
    # 去掉长焦镜头暗角和高频噪声，限制机身轮廓对云层配准的影响。
    small = cv.resize(plane, (240, 135), interpolation=cv.INTER_AREA).astype(np.float32)
    texture = cv.GaussianBlur(small, (7, 7), 0.85) - cv.GaussianBlur(small, (31, 31), 5.6)
    return texture.clip(-1.25, 1.25)


def cloud_step(prev, current, scale):
    """匹配低反差大范围背景，抛弃无纹理或落在搜索边界的结果。"""
    x, y = 43, 28
    match = cv.matchTemplate(current, prev[y:-y, x:-x], cv.TM_CCOEFF_NORMED)
    _, peak, _, (u, v) = cv.minMaxLoc(match)
    if peak < 0.55 or not 0 < u < 2 * x or not 0 < v < 2 * y:
        return np.zeros(3)

    def refine(left, right):
        return 0.5 * (right - left) / max(0.000001, 2 * peak - left - right)

    dx = refine(match[v, u - 1], match[v, u + 1])
    dy = refine(match[v - 1, u], match[v + 1, u])
    return [(u - x + dx) * scale[0], (v - y + dy) * scale[1], peak]


def bridge_cloud(raw, bg, half, fps, blur):
    """穿云时由背景运动衔接，保留机体相对云层的低频运动，保持原轮廓与告警。"""
    weak, nearby = missing(raw, fps, blur)
    if not nearby.any():
        return
    t = np.arange(len(raw))

    def predict(v, ok):
        return np.column_stack([np.interp(t, t[ok], s[ok]) for s in v.T])

    def nearest(ok):
        left = np.maximum.accumulate(np.where(ok, t, -len(t)))
        right = np.minimum.accumulate(np.where(ok, t, 2 * len(t))[::-1])[::-1]
        return np.minimum(t - left, right - t)

    good = (bg[:, 2] > 0.55) & nearby
    if good.any():
        camera = predict(bg[:, :2], good)
        # 孤立误配不能拉偏邻帧的平滑基准，否则一帧掉点会变成数帧减速。
        ref = np.median(
            np.stack([np.vstack([camera[0], camera[:-1]]), camera, np.vstack([camera[1:], camera[-1]])]), axis=0
        )
        spike = np.linalg.norm((camera - ref) / half, axis=1) > 0.04
        clean = np.where(spike[:, None], ref, camera)
        residual = np.linalg.norm((camera - blur(clean, 1.3)) / half, axis=1)
        good &= residual < 0.028
    weight = np.clip((blur(good.astype(float), 0.09 * fps) - 0.48) / 0.34, 0, 1)
    if good.any():
        camera = predict(bg[:, :2], good)
        fg = ~weak & good & (raw[:, 7] > 0.7) & (raw[:, 2] >= 0.35)
        if fg.any():
            rel = np.clip(raw[:, :2] - camera, -0.13 * half, 0.13 * half)
            drift = blur(predict(rel, fg), 0.10 * fps)
            fade = np.clip(1.0 - nearest(fg) / (0.47 * fps), 0, 1)
            camera += drift * blur(fade, 0.05 * fps)[:, None]
        blend = np.clip(blur(weak.astype(float), 0.135 * fps) * 3.7, 0, 1) * weight
        # 重新捕获机体后尽快收回背景权重，避免云层匹配转到机身时把两次运动相加。
        strong = (~weak) & (raw[:, 2] > 0.76)
        steady = blur(strong.astype(float), 0.065 * fps)
        blend *= np.clip((0.86 - steady) / 0.45, 0, 1)
        use = nearby & (blend > 0.001) & (t > 0)
        raw[use, :2] += blend[use, None] * (camera[use] - raw[use, :2])
        raw[use, 2] = np.maximum(raw[use, 2], 0.6)

    # 空白天空没有可靠配准时，仅在连续运动前后短暂外推，避免一帧内静止或起步。
    strong = (raw[:, 2] >= 0.5) & ((~weak) | (weight > 0.6))
    anchor = strong & (blur(strong.astype(float), 0.055 * fps) > 0.48)
    if anchor.any():
        ease = np.clip(1.0 - nearest(anchor) / (fps * 0.18), 0, 1)
        fill = nearby & weak & (weight < 0.1) & (raw[:, 2] < 0.35) & (ease > 0) & (t > 0)
        raw[fill, :2] = (predict(raw[:, :2], anchor) * ease[:, None])[fill]
        raw[fill, 2] = 0.6


def object_flow(m, path, raw, one, group, obs, keep, blur, check, progress):
    """用上一帧各个成员的局部角点测量运动，背景光流只用来初始化搜索。"""
    w = min(960, m['w'])
    h = round(w * m['h'] / m['w'])
    scale = np.array([m['w'] / w, m['h'] / h])
    prev = None
    # 局部光流只会补强置信度，先用原始置信度找出可能需要额外配准的区间。
    needed = missing(one, float(Fraction(m['fps'])), blur)[1]
    cloud = np.zeros((len(raw), 3))
    cloud_scale = np.array([m['w'] / 240, m['h'] / 135])
    last = None
    with av.open(str(path)) as c:
        stream = c.streams.video[0]
        stream.thread_type = 'AUTO'
        stream.thread_count = 3
        total = 0
        for i, f in enumerate(c.decode(stream)):
            check()
            total += 1
            if i >= len(raw):
                raise ValueError('原片和轨迹帧数不符')
            if f.format.name in ('yuv420p', 'yuvj420p', 'nv12'):
                y = f.planes[0]
                plane = np.ndarray((y.height, y.width), np.uint8, buffer=y, strides=(y.line_size, 1))
                gray = cv.resize(plane, (w, h), interpolation=cv.INTER_AREA)
            else:
                gray = f.reformat(width=w, height=h, format='gray').to_ndarray()
                plane = gray
            if needed[i] or (i + 1 < len(raw) and needed[i + 1]):
                texture = cloud_image(plane)
                if i and needed[i]:
                    cloud[i] = cloud_step(last, texture, cloud_scale)
                last = texture
            if i and keep[i - 1].any():
                objs = obs[i - 1, keep[i - 1]]
                pts, labels = _features(prev, objs, scale)
                if pts is not None and len(pts) >= 3:
                    seed = (raw[i, :2] / scale).astype(np.float32)
                    if len(objs) == 1 and one[i, 7] and one[i - 1, 7]:
                        move = (one[i, 3:5] - one[i - 1, 3:5]) / scale
                        size = one[i, 5:7] / np.maximum(one[i - 1, 5:7], 1.0)
                        if np.all((size > 0.78) & (size < 1.3)) and np.linalg.norm(move - seed) < 30:
                            seed = move.astype(np.float32)
                    q, ok, err = cv.calcOpticalFlowPyrLK(
                        prev,
                        gray,
                        pts,
                        pts + seed,
                        winSize=(21, 21),
                        maxLevel=2,
                        flags=cv.OPTFLOW_USE_INITIAL_FLOW,
                        minEigThreshold=1e-6,
                    )
                    use = (ok.ravel() > 0) & (err.ravel() < 12)
                    a, b = pts[:, 0], q[:, 0]
                    main = np.argmin(np.linalg.norm(objs[:, :2] - one[i - 1, 3:5], axis=1))
                    member = use & (labels == main)
                    step = _translation(a[member], b[member], one[i - 1, 3:5], scale)
                    if step and step[2] >= 0.35:
                        one[i, :3] = step
                    common = step if len(objs) == 1 else _translation(a[use], b[use], group[i - 1, 3:5], scale)
                    if common and common[2] >= 0.35:
                        group[i, :3] = common
            prev = gray
            if i % 18 == 0:
                progress((i + 1) / len(raw))
    if total != len(raw):
        raise ValueError('角点测量帧数不符')
    return cloud
