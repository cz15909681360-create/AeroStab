"""固定画幅跟随与滚动快门校正。几何量使用原片像素。"""

import numpy as np
import cv2 as cv
import av
from functools import lru_cache
from fractions import Fraction


@lru_cache(maxsize=1024)
def readout(path, fingerprint):
    """读取 Sony RTMD Imager 组。检查相邻标签，无法确认时不做逐行补偿。"""
    try:
        with av.open(path) as c:
            for stream in c.streams.data:
                if stream.codec_context is not None:
                    continue
                for packet in c.demux(stream):
                    buf = bytes(packet)
                    pos = buf.find(b'\xe4\x0e\x00\x04')
                    if (
                        pos >= 8
                        and buf[pos - 8 : pos - 4] == b'\xe4\x0d\x00\x04'
                        and buf[pos + 8 : pos + 10] == b'\xe4\x0f'
                    ):
                        return int.from_bytes(buf[pos + 4 : pos + 8], 'big') / 1e6
                    break
    except (OSError, ValueError, av.FFmpegError):
        pass
    return 0.0


def box_path(ideal, low, high, fps, blur):
    # 向前、向后预留靠边时的避让量，抑制撞边和反弹。
    delta = np.clip(ideal, low, high) - ideal
    k = np.ones((max(3, round(fps * 0.39) | 1), 1), np.uint8)
    spread = cv.dilate(np.maximum(0, delta), k) + cv.erode(np.minimum(0, delta), k)
    delta = np.clip(ideal + blur(spread, 0.13 * fps), low, high) - ideal
    for sec in (0.12, 0.08, 0.06, 0.045, 0.032, 0.023, 0.016):
        delta = np.clip(ideal + blur(delta, sec * fps), low, high) - ideal
    return ideal + delta


def bounds(box, size, skew, half, extent):
    # 单一仿射矩阵：按相对于图像中心行的距离纠偏，禁止分区网格扭曲。
    rectified = box + skew * (box[:, 1:2] - half[1])
    radius = 0.5 * size.copy()
    radius[:, 0] += abs(skew[:, 0]) * size[:, 1] / 2
    radius[:, 1] *= 1 + skew[:, 1]
    # 由逆映射在上下两边的最坏情况得到保守的无黑边范围。
    available = np.tile(half, (len(box), 1))
    available[:, 0] -= np.abs(skew[:, 0]) * half[1]
    available[:, 1] *= 1 + skew[:, 1]
    lo = np.maximum(half - available + extent, rectified + radius - extent)
    hi = np.minimum(half + available - extent, rectified - radius + extent)
    return lo, hi


def ease_edges(path, low, high, mix, fps):
    """对误跟踪和越界附近的取景求最小加速度解，每轮都投影到允许窗口内。"""
    # 目标为轨迹偏移平方和 + 局部加速度平方和。二阶差分的法算子范数上界为 16。
    weight = (fps * 0.063) ** 4
    step = 1 / (1 + 16 * weight)
    momentum = (1 - np.sqrt(step)) / (1 + np.sqrt(step))
    x = y = path
    for _ in range(80):
        acc = (y[2:] - 2 * y[1:-1] + y[:-2]) * mix[1:-1]
        grad = (y - path) * step
        acc *= weight * step
        grad[2:] += acc
        grad[1:-1] -= 2 * acc
        grad[:-2] += acc
        nxt = np.clip(y - grad, low, high)
        y = nxt + momentum * (nxt - x)
        x = nxt
    return x


def supported_track(score, diff, size, edge, fps, blur):
    """只跟随有连续运动支持的轮廓。允许连续的同一目标短时触边。"""
    valid = (score > 0.42) & (size > 0).all(axis=1)
    valid &= blur(valid.astype(float), fps * 0.04) > 0.55
    stable = valid & ~edge & (diff < 0.018)
    accepted = stable & (blur(stable.astype(float), fps * 0.09) > 0.62)
    # 只沿光流与轮廓运动吻合的连续段扩展，禁止跨过跳到画面另一端的误检。
    link = valid & (diff < 0.036)
    for _ in range(round(fps * 0.24)):
        left = link[1:] & accepted[:-1]
        right = link[1:] & accepted[1:] & valid[:-1]
        accepted[1:] |= left
        accepted[:-1] |= right
    return accepted


def row_correction(m, fps, flow, strength, reliable, params, blur):
    """把快速行读出偏差限制在单一仿射变换内，平稳运镜和真实转向不参与纠偏。"""
    seconds = readout(m['path'], m['id']) if m.get('rtmd') else 0
    factor = seconds * fps if 0 < seconds * fps <= 1.03 else 0.0
    gain = np.clip(params.get('rolling', 85) / 100, 0, 1)
    velocity = (flow + np.vstack([flow[1:], flow[-1:]])) * 0.5
    rapid = velocity - blur(velocity, max(1.0, fps * 0.085))
    skew = -rapid * factor * gain / m['h']
    skew *= np.array([1.0, 0.75]) * strength * reliable[:, None]
    return np.clip(skew, [-0.021, -0.014], [0.021, 0.014])


def smooth_box(ideal, low, high, fps, soft_low, soft_high, weight):
    """把相邻位置、速度、加速度的变化一并压低，投影到各帧可用的取景范围。"""
    n = len(ideal)
    if n < 3:
        return np.clip(ideal, low, high)
    # 一阶差分的法算子可由 DCT 对角化。一次求完整镜头，首尾不环绕。
    length = 2 * cv.getOptimalDFTSize((n + 1) // 2)
    wave = 4 * np.sin(np.pi * np.arange(length) / (2 * length)) ** 2
    energy = 1 + (fps * 0.21) ** 2 * wave + (fps * 0.245) ** 4 * wave**2 + (fps * 0.142) ** 6 * wave**3

    def regularize(values, extra):
        x = np.ascontiguousarray(values.T, dtype=np.float64)
        if length > n:
            x = cv.copyMakeBorder(x, 0, 0, 0, length - n, cv.BORDER_REPLICATE)
        spectrum = cv.dct(x, flags=cv.DCT_ROWS)
        spectrum /= energy + extra
        return cv.idct(spectrum, flags=cv.DCT_ROWS)[:, :n].T

    y = regularize(ideal, 0.0)
    if ((low <= y) & (y <= high) & (soft_low <= y) & (y <= soft_high)).all():
        return y
    # ADMM 中投影后的 z 始终可用，约束被触及时会提前减速。
    # 逐步提高罚因子，使窄窗口处的短时残差也能收敛。软边留出少量翼尖余量。
    rho = 20.0
    rate = 4000.0 ** (1 / 169)
    z = np.clip(y, low, high)
    dual = y - z
    for _ in range(170):
        x = regularize(ideal + rho * (z - dual), rho)
        y = 1.55 * x - 0.55 * z + dual
        soft = y + weight / (rho + weight) * (np.clip(y, soft_low, soft_high) - y)
        z = np.clip(soft, low, high)
        dual = (y - z) / rate
        rho *= rate
    return z


def flight_track(raw, half, fps, group, blur):
    """光流测量帧间快运动，低频位置来自经连续性检查的轮廓，丢失时平滑交接。"""
    n = len(raw)
    center = raw[:, 3:5]
    size = raw[:, 5:7]
    box = raw[:, 8:10] if raw.shape[1] >= 10 else center
    edge = abs(box - half) + size / 2 >= half - 2
    delta = np.diff(center, axis=0, prepend=center[:1])
    step = np.abs(np.diff(size, axis=0, prepend=size[:1])) / np.maximum(size, 1.0)
    steady = (raw[:, 7] > 0.78) & (step.max(1) < 0.22)
    accel = np.linalg.norm(np.diff(delta, axis=0, prepend=delta[:1]) / half, axis=1)
    bridge = (raw[:, 2] < 0.40) & steady & np.r_[False, steady[:-1]] & (accel < 0.038)
    bridge &= np.linalg.norm(delta / half, axis=1) < 0.21
    flow = np.where(bridge[:, None], delta, raw[:, :2])
    diff = np.linalg.norm((delta - flow) / half, axis=1)
    score = raw[:, 7] * np.clip((0.16 - diff) / 0.12, 0, 1)
    valid = supported_track(score, diff, size, edge.any(1), fps, blur)
    if n <= max(2, round(0.09 * fps)):
        valid |= (raw[:, 7] > 0.6) & (size > 0).all(1)
    # 成员进出会导致整队外框质心跳跃。这些帧仍可用于保护画幅，但不用于校正光流。
    guard = valid.copy()
    if group:
        visible = (raw[:, 7] > 0.6) & (raw[:, 10] >= 2)
        active = blur(visible.astype(float), fps * 0.07) > 0.56
        guard |= visible & active & (np.minimum(diff, np.r_[diff[1:], 1.0]) < 0.068)
    conf = np.where(bridge, 1.0, np.clip(raw[:, 2] * 2.0, 0.0, 1.0))
    conf = np.where(valid & ((raw[:, 2] >= 0.35) | ((raw[:, 2] > 0) & (diff < 0.036))), 1.0, conf)
    speed = np.linalg.norm(flow / half, axis=1) * fps / 60
    trust = np.where(valid, 1.0, np.clip((0.145 - speed) / 0.10, 0, 1))
    # 触边后完整轮廓可能消失。连续的快速光流仍可信，单帧跳点不触发恢复。
    fast = blur(((speed > 0.065) & (conf > 0.5)).astype(float), max(2.2, 0.04 * fps))
    sustained = np.clip((fast - 0.18) / 0.14, 0.0, 1.0)
    trust = trust + (1 - trust) * sustained
    path = np.cumsum(flow * (conf * trust)[:, None], axis=0)
    fallback = path - blur(path, 0.25 * fps)
    t = np.arange(n)
    if valid.any():
        drift = np.column_stack([np.interp(t, t[valid], a[valid]) for a in (center - path).T])
        focus = path + blur(drift, (0.32 if group else 0.225) * fps)
    else:
        focus = half + fallback
    return focus, flow, conf, score, bridge, fallback, valid, guard, edge


def aircraft_lock(m, raw, limits, strength, anchor, params, blur):
    n = len(raw)
    half = np.array([m['w'], m['h']]) / 2
    fps = float(Fraction(m['fps']))
    group = raw.shape[1] >= 12 and bool(raw[0, 11])
    size = raw[:, 5:7]
    box = raw[:, 8:10] if raw.shape[1] >= 10 else raw[:, 3:5]
    focus, flow, conf, score, bridge, fallback, valid, guard, edge = flight_track(raw, half, fps, group, blur)
    zeros = np.zeros_like(focus)
    if strength.max() <= 0 or (not guard.any() and not conf.any()):
        return zeros, np.ones(n), score, np.ones(n, bool), zeros, np.zeros(n, bool)
    # 确定一次全镜倍率。编队按联合包围框留边，原片已出框的瞬间不拖累整段。
    ratio = (size / (2 * half)).max(1)
    largest = np.max(ratio, where=guard & ~edge.any(1), initial=0.0)
    if guard.any():
        largest = max(largest, min(0.90, ratio[guard].max()))
    padding = 0.045 if group else 0.05
    framing = largest + min(padding * 2 * largest, (1 - largest) * 0.4)
    coverage = np.clip((guard.mean() - 0.28) / 0.42, 0, 1)
    reserve = np.clip(np.percentile(abs(fallback) / half, 90), 0, 0.105)
    scale = min(1.0, max(1 / limits.min(), framing, (1 - coverage) * (1 - reserve) + coverage / limits.min()))
    extent = half * scale
    zoom = np.full(n, 1 / scale)
    weight = np.clip(blur(valid.astype(float), fps * 0.18) * 1.16, 0.0, 1.0)
    # 使用和自然跟随相同的读出时间与单一仿射纠偏，不分区拉伸翼面。
    skew = row_correction(m, fps, flow, strength, weight * conf * valid * ~bridge, params, blur)
    lo, hi = bounds(
        np.where(guard[:, None], box, half), np.where(guard[:, None], size, 0.0), skew, half, extent
    )
    collision = (lo > hi + 1e-7).any(1)
    skew[collision] = 0.0
    # 在稳定后主体所在的坐标系中求解，避免把原片抖动重新平滑到相机轨迹里。
    reference = focus - half + skew * (focus[:, 1:2] - half[1])
    guide = reference * strength
    ideal = strength * (
        weight[:, None] * extent * np.clip(anchor, -0.75, 0.75) + (1 - weight[:, None]) * (reference - fallback)
    )
    available = np.tile(half, (n, 1))
    available[:, 0] -= abs(skew[:, 0]) * half[1]
    available[:, 1] *= 1 + skew[:, 1]
    low = guide + extent - available
    high = guide + available - extent
    radius = size / 2
    radius[:, 0] += abs(skew[:, 0]) * size[:, 1] / 2
    radius[:, 1] *= 1 + skew[:, 1]
    offset = guide - (box - half + skew * (box[:, 1:2] - half[1]))
    bodylo = offset - extent + radius
    bodyhi = offset + extent - radius
    # 原片已经切到机体时，仅在对应轴短暂放松，原片边界仍是硬约束。
    cut = edge & guard[:, None]
    if group:
        # 整队可见时坚持包含所有可信成员，即使只缺少几帧也不主动裁掉外侧队员。
        loosen = cut * extent * 0.12
    else:
        spread = cv.dilate(cut.astype(float), np.ones((round(fps * 0.28) | 1, 1), np.uint8))
        loosen = blur(spread, fps * 0.055) * extent * 0.28
    lower = np.where(guard[:, None], np.maximum(low, bodylo - loosen), low)
    upper = np.where(guard[:, None], np.minimum(high, bodyhi + loosen), high)
    impossible = lower > upper
    nearest = np.clip(offset, low, high)
    lower = np.where(impossible, nearest, lower)
    upper = np.where(impossible, nearest, upper)
    padding = np.clip(extent - radius, 0, 0.022 * extent)
    weight = (140.0 if group else 54.0) * guard[:, None]
    output = smooth_box(ideal, lower, upper, fps, bodylo + padding, bodyhi - padding, weight)
    protected = guard & (np.maximum(bodylo - output, output - bodyhi) <= 1e-5).all(1)
    warn = ~protected | edge.any(1) | collision | ~valid
    return output - guide, zoom, score, warn, skew, protected


def follow(m, raw, limits, strength, anchor, params, blur):
    n = len(raw)
    half = np.array([m['w'], m['h']]) / 2
    fps = float(Fraction(m['fps']))
    center = raw[:, 3:5]
    box = raw[:, 8:10] if raw.shape[1] >= 10 else center
    size = raw[:, 5:7]
    flow = raw[:, :2]
    observed = np.diff(center, axis=0, prepend=center[:1])
    # 快摇时角点可能一度丢失。仅当连续三帧轮廓大小、方向和速度吻合时衔接。
    size_delta = np.abs(np.diff(size, axis=0, prepend=size[:1])) / np.maximum(size, 1.0)
    steady = (raw[:, 7] > 0.78) & (size_delta.max(axis=1) < 0.22)
    accel = np.linalg.norm(np.diff(observed, axis=0, prepend=observed[:1]) / half, axis=1)
    consistent = steady & np.r_[False, steady[:-1]] & (accel < 0.038)
    bridge = (raw[:, 2] < 0.40) & consistent & (np.linalg.norm(observed / half, axis=1) < 0.21)
    flow = np.where(bridge[:, None], observed, flow)
    diff = np.linalg.norm((observed - flow) / half, axis=1)
    score = raw[:, 7] * np.clip((0.16 - diff) / 0.12, 0, 1)
    edge = (abs(box - half) + size / 2 >= half - 2).any(axis=1)
    valid = supported_track(score, diff, size, edge, fps, blur)
    conf = np.where(bridge, 1.0, np.clip(raw[:, 2] * 1.5, 0, 1))
    # 飞快甩镜或特征点突然消失时，未经验证的大位移不用于重构跟随轨迹。
    speed = np.linalg.norm(flow / half, axis=1) * fps / 60
    trust = np.where(valid, 1.0, np.clip((0.145 - speed) / 0.10, 0, 1))
    path = np.cumsum(flow * (conf * trust)[:, None], axis=0)
    fallback = path - blur(path, 0.25 * fps)
    zeros = np.zeros_like(center)
    if (not valid.any() and not conf.any()) or strength.max() <= 0:
        return zeros, np.ones(n), score, np.ones(n, bool), zeros, valid
    # 每条素材（或显式选中的区间）只求一次倍率。长时间失跟时压低放大上限。
    coverage = valid.mean()
    safety = np.clip((coverage - 0.40) / 0.35, 0, 1)
    reserve = np.clip(np.percentile(np.abs(fallback) / half, 90), 0, 0.105)
    minimum_scale = (1 - safety) * (1 - reserve) + safety / limits.min()
    big = (size / (2 * half)).max()
    scale = min(1.0, max(1 / limits.min(), big / 0.90, minimum_scale))
    extent = half * scale
    zoom = np.full(n, 1 / scale)
    weight = np.minimum(1.0, blur(valid.astype(float), fps * 0.16) * 1.12)
    # 无连续支持的错误边框（如烟带或地面）不应把镜头拖到另一边。
    box = np.where(valid[:, None], box, half)
    size = np.where(valid[:, None], size, 0.0)
    # 仅校正由行读出造成的快速变化。平稳摇摄、主体转向和变焦保留。
    skew = row_correction(m, fps, flow, strength, weight * conf * valid * ~bridge, params, blur)
    lo, hi = bounds(box, size, skew, half, extent)
    collision = (lo > hi + 1e-7).any(axis=1)
    if collision.any():
        skew[collision] = 0
        lo, hi = bounds(box, size, skew, half, extent)
    # 质心负责慢变方向，光流负责帧间运动，减少姿态变化造成的轮廓抖动。
    frames = np.arange(n)
    if valid.any():
        focus = np.column_stack([np.interp(frames, frames[valid], a[valid]) for a in center.T])
    else:
        focus = np.tile(half, (n, 1))
    reliable = valid & np.r_[False, valid[:-1]] & (diff < 0.022)
    residual = np.cumsum((flow - observed) * (reliable * conf)[:, None], axis=0)
    focus += 0.72 * (residual - blur(residual, 2.3))
    focus += skew * (focus[:, 1:2] - half[1])
    pan = blur(focus - half, fps * 0.53)
    natural = half + extent * np.clip(anchor, -0.65, 0.65) + 0.16 * pan
    offset = focus - natural
    camera = half + strength * (weight[:, None] * offset + (1 - weight[:, None]) * fallback)
    # 跟踪中断处只在光流坐标系中衔接，避免轮廓跳变被当成真实的摇摄。
    reference = focus
    if not valid.all():
        reference = path + skew * (focus[:, 1:2] - half[1])
        blend = blur((~valid).astype(float), fps * 0.13).clip(0, 1)
        smooth = reference + blur(camera - reference, fps * 0.115)
        camera += (smooth - camera) * np.minimum(1.0, blend * 5)[:, None]
    target = reference - camera
    lower, upper = reference - hi, reference - lo
    feasible = box_path(target, lower, upper, fps, blur)
    corrected = reference - feasible
    if n > 2:
        # 只平滑与画面观测不一致的突跳。在约束内逐步减速，不削弱真实的快摇。
        error = np.linalg.norm((np.diff(corrected, axis=0) - flow[1:]) / half, axis=1)
        abrupt = np.maximum(np.r_[0.0, error], np.r_[error, 0.0])
        change = np.linalg.norm(np.diff(corrected, n=2, axis=0) / half, axis=1)
        shock = (np.r_[0.0, change, 0.0] > 0.036) & ((abrupt > 0.025) | ~valid | np.r_[~valid[1:], False])
        if shock.any():
            spread = cv.dilate(shock.astype(float), np.ones((round(fps * 0.25) | 1, 1), np.uint8)).ravel()
            mix = blur(spread, fps * 0.048)[:, None]
            smooth = corrected + (blur(corrected, fps * 0.068) - corrected) * mix
            corrected = box_path(smooth, lo, hi, fps, blur)
            if np.any(np.linalg.norm(np.diff(corrected, n=2, axis=0) / half, axis=1) * mix[1:-1, 0] > 0.05):
                corrected = ease_edges(corrected, lo, hi, mix, fps)
    shift = half - corrected
    warn = (~valid) | edge | collision | ((abs(corrected - camera) > 0.09 * half).any(axis=1))
    return shift, zoom, score, warn, skew, valid
