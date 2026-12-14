from queue import Empty, Full, Queue
from threading import Event, Thread
from PySide6.QtCore import Qt, QRect, QPoint, Signal, QThread
from PySide6.QtGui import QImage, QPainter, QPen, QColor, QPixmap, QPolygon
from PySide6.QtWidgets import QWidget
import av
import numpy as np
import cv2 as cv
from project import Control, Stopped, process
from samples import warp
from color import monitor


def pix(rgb):
    img = np.ascontiguousarray(rgb)
    return QPixmap.fromImage(QImage(img.data, img.shape[1], img.shape[0], img.strides[0], QImage.Format_RGB888))


class Worker(QThread):
    status = Signal(str, str, float)
    result = Signal(str, dict)
    failed = Signal(str, str)

    def __init__(self, jobs, out):
        super().__init__()
        self.jobs = jobs
        self.out = out
        self.control = Control()

    def run(self):
        for job in self.jobs:
            if self.control.cancel:
                break
            key = job['media']['id']
            try:
                self.result.emit(key, process(job, self.out, self.control,
                                 lambda msg, f: self.status.emit(key, msg, f)))
            except Stopped:
                break
            except Exception as e:
                self.failed.emit(key, str(e))


class Reader:
    def __init__(self, path):
        self.path = path
        self.scaler = av.video.reformatter.VideoReformatter()
        self.c = av.open(str(path))
        self.v = self.c.streams.video[0]
        self.v.thread_type = 'AUTO'
        self.v.thread_count = 3
        self.fps = float(self.v.average_rate)
        self.last = -1
        self.cached = None
        self.frame = None
        self.it = self.c.decode(self.v)

    def at(self, i, width=1280):
        if i == self.last and self.cached is not None:
            return self.scaled(width)
        if i < self.last or i > self.last+12:
            self.c.seek(int(i/self.fps/float(self.v.time_base))+(self.v.start_time or 0), stream=self.v)
            self.it = self.c.decode(self.v)
        for f in self.it:
            self.last = round((f.pts-(self.v.start_time or 0))*float(self.v.time_base)*self.fps)
            if self.last >= i:
                self.cached = f
                self.frame = None
                break
        return self.scaled(width)

    def scaled(self, width):
        f = self.cached
        if f is None:
            return None
        w = min(width, f.width)
        if self.frame is None or self.frame.shape[1] != w:
            self.frame = self.scaler.reformat(f, width=w, height=round(w*f.height/f.width),
                                               format='rgb24', src_colorspace='ITU709').to_ndarray()
        return self.frame

    def close(self): self.c.close()


def preview_image(rgb, m, plan, i, mode, cut, grade=None):
    h, w = rgb.shape[:2]
    if plan is not None and i < len(plan['shift']):
        shift, z = plan['shift'][i], plan['zoom'][i]
    else:
        shift, z = np.zeros(2), 1
    if mode == 0:
        result = rgb
    elif mode == 4:
        # 先做监看变换，避免 LUT 改掉识别框和告警的颜色。
        result = (grade(rgb) if grade else rgb).copy()
        c = np.array([w, h]) * (0.5 - shift / [m['w'], m['h']])
        r = np.array([w, h]) / (2 * z)
        corners = c + np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * r
        if plan is not None and 'skew' in plan:
            sx, sy = plan['skew'][i]
            corners[:, 1] = (corners[:, 1] - h / 2) / (1 + sy) + h / 2
            corners[:, 0] -= sx * (corners[:, 1] - h / 2) * w * m['h'] / (h * m['w'])
        cv.polylines(result, [np.rint(corners).astype(np.int32)], True, (60, 231, 201), 2)
        if plan is not None and 'subject_box' in plan:
            x, y, b, d = plan['subject_box'][i] * [w, h, w, h]
            if b > 0 and d > 0:
                color = (255, 157, 66) if plan['warn'][i] else (247, 222, 105)
                cv.rectangle(
                    result, (round(x - b / 2), round(y - d / 2)), (round(x + b / 2), round(y + d / 2)), color, 2
                )
    else:
        result = warp(rgb, shift, z, m, w, h, plan['skew'][i] if plan is not None and 'skew' in plan else None)
        if mode == 2:
            result = np.hstack([rgb, result])
        if mode == 3:
            col = round(w * cut)
            result[:, :col] = rgb[:, :col]
            result[:, max(0, col - 1) : col + 1] = 255
    return grade(result) if grade and mode != 4 else result


class PreviewLut:
    """按实际出现的 8 位 RGB 值缓存监看色，不改动导出路径。"""

    def __init__(self, lut, intensity):
        self.lut = lut
        self.intensity = intensity
        self.table = np.zeros(1 << 24, np.uint32) if lut and intensity else None

    def apply(self, rgb):
        if self.table is None:
            return rgb
        rgba = cv.cvtColor(rgb, cv.COLOR_RGB2RGBA)
        indices = rgba.view(np.uint32).reshape(rgb.shape[:2]) & 0xFFFFFF
        result = self.table[indices]
        new = result == 0
        if new.any():
            colors = np.unique(indices[new])
            pixels = colors.view(np.uint8).reshape(-1, 1, 4)[:, :, :3].copy()
            mapped = monitor(pixels, self.lut, self.intensity)
            self.table[colors] = cv.cvtColor(mapped, cv.COLOR_RGB2RGBA).view(np.uint32).ravel()
            result[new] = self.table[indices[new]]
        return cv.cvtColor(result.view(np.uint8).reshape(rgba.shape), cv.COLOR_RGBA2RGB)


class Playback:
    """独立解码器顺序预取。后台只处理数组，Qt 图片与控件始终由主线程管理。"""

    def __init__(self, path, m, plan, start, end, mode, lut, intensity, cut):
        self.frames = Queue(maxsize=9)
        self.cancelled = Event()
        self.end = end
        self.mode = mode
        self.ready_count = min(4, end - start + 1)
        self.worker = Thread(
            target=self._run,
            args=(path, m, plan, start, lut, intensity, cut),
            name='AeroStab-preview',
            daemon=True,
        )
        self.worker.start()

    def _put(self, item):
        while not self.cancelled.is_set():
            try:
                self.frames.put(item, timeout=0.025)
                return
            except Full:
                pass

    def _run(self, path, m, plan, start, lut, intensity, cut):
        rd = None
        try:
            rd = Reader(path)
            transform = PreviewLut(lut, intensity)
            width = 640 if self.mode == 2 else 896
            for i in range(start, self.end + 1):
                if self.cancelled.is_set():
                    break
                frame = rd.at(i, width)
                if frame is None or rd.last != i:
                    raise ValueError(f'第 {i + 1} 帧不可用，请检查代理与原片时间戳')
                rgb = preview_image(frame, m, plan, i, self.mode, cut, transform.apply)
                self._put((i, rgb))
        except Exception as exc:
            self._put(exc)
        finally:
            if rd is not None:
                rd.close()

    def take(self, warming):
        if warming and self.frames.qsize() < self.ready_count and self.worker.is_alive():
            return None
        try:
            item = self.frames.get_nowait()
        except Empty:
            return None
        if isinstance(item, Exception):
            raise item
        return item

    def close(self):
        self.cancelled.set()
        self.worker.join(timeout=0.1)


class Viewer(QWidget):
    roi = Signal(list)
    toggle = Signal()

    def __init__(self):
        super().__init__()
        self.setMinimumSize(360, 210)
        self.image = None
        self.rect_img = QRect()
        self.box = False
        self.drag = None
        self.cut = .5
        self.mode = 1
        self.raw = None

    def render(self, rgb, m, plan, i, mode, lut, intensity):
        if rgb is not None:
            result = preview_image(rgb, m, plan, i, mode, self.cut, lambda x: monitor(x, lut, intensity))
            self.present(result, mode)

    def present(self, rgb, mode):
        self.mode = mode
        self.image = pix(rgb)
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor('#080c11'))
        if self.image is None:
            p.setPen(QColor('#8091a4'))
            p.drawText(self.rect(), Qt.AlignCenter, '打开素材文件夹，或拖入视频')
        else:
            size = self.image.size().scaled(self.size(), Qt.KeepAspectRatio)
            self.rect_img = QRect(0, 0, size.width(), size.height())
            self.rect_img.moveCenter(self.rect().center())
            p.setRenderHint(QPainter.SmoothPixmapTransform)
            p.drawPixmap(self.rect_img, self.image)
            if self.drag:
                p.setPen(QPen(QColor('#5ce2c8'), 2))
                p.drawRect(QRect(*self.drag).normalized())
        p.end()

    def mousePressEvent(self, e):
        if self.box:
            self.drag = [e.position().toPoint()]*2
        else:
            self.mouseMoveEvent(e)

    def mouseMoveEvent(self, e):
        if self.drag:
            self.drag[1] = e.position().toPoint()
            self.update()
        elif self.mode == 3:
            self.cut = np.clip((e.position().x()-self.rect_img.x())/max(1, self.rect_img.width()), 0, 1)
            self.toggle.emit()

    def mouseReleaseEvent(self, e):
        if not self.drag:
            return
        r = self.rect_img
        b = QRect(*self.drag).normalized().intersected(r)
        self.drag = None
        self.box = False
        self.update()
        if min(b.width(), b.height()) >= 12:
            self.roi.emit([(b.x()-r.x())/r.width(), (b.y()-r.y())/r.height(),
                          b.width()/r.width(), b.height()/r.height()])


class Timeline(QWidget):
    seek = Signal(int)

    def __init__(self):
        super().__init__()
        self.setFixedHeight(84)
        self.index = 0
        self.n = 1
        self.plan = None
        self.keys = []
        self.graph = False
        self.span = None
        self.background = self.static_key = self.drawn_plan = None
        self.setCursor(Qt.PointingHandCursor)

    def mousePressEvent(self, e): self.mouseMoveEvent(e)

    def mouseMoveEvent(self, e):
        self.seek.emit(round(np.clip(e.position().x()/self.width(), 0, 1)*(self.n-1)))

    def draw_background(self, w, h):
        self.background = QPixmap(w, h)
        p = QPainter(self.background)
        p.fillRect(self.rect(), QColor('#121a24'))
        p.setPen(QColor('#344151'))
        for i in range(41):
            p.drawLine(i*w//40, 0, i*w//40, 9 if i % 5 == 0 else 4)
        if self.plan is not None:
            q = self.plan
            indices = np.linspace(0, self.n-1, w).astype(int)
            if self.graph:
                for arr, col in [(q['path'][:, 0], '#aa91ee'), (q['path'][:, 1], '#f9b161'), ((q['path']+q['shift'])[:, 0], '#4bdcca'), ((q['path']+q['shift'])[:, 1], '#88bcfd'), (q['zoom'], '#d9e3ef')]:
                    p.setPen(QPen(QColor(col), 1))
                    line = h-10-(arr[indices]-arr.min())/(np.ptp(arr)+1e-8)*(h-24)
                    p.drawPolyline(QPolygon([QPoint(i, round(y)) for i, y in enumerate(line)]))
            else:
                amp = np.linalg.norm(np.diff(q['path'], axis=0, prepend=q['path'][:1]), axis=1)
                amp = np.minimum(1, amp/(np.percentile(amp, 95)+1))
                for x in range(0, w, 3):
                    j = indices[x]
                    y = int(7+amp[j]*(h-35))
                    p.fillRect(x, h-10-y, 2, y, QColor('#f38d71' if q['warn'][j] else '#399889'))
                    p.fillRect(x, h-5, 3, 4, QColor('#62c8ff' if q['confidence'][j] > .5 else '#eac67b'))
        if self.span:
            a, b = [round(i*(w-1)/max(1,self.n-1)) for i in self.span]
            p.fillRect(0,0,a,h,QColor(6,12,20,154))
            p.fillRect(b,0,w-b,h,QColor(6,12,20,154))
            p.fillRect(a,0,max(1,b-a),3,QColor('#50d7bd'))
            for pos in (a,b):
                p.fillRect(pos,0,2,h,QColor('#50d7bd'))
        for k in self.keys:
            p.fillRect(round(k['frame']*w/max(1, self.n-1))-2, 5, 5, 10, QColor('#ffcd74'))
        p.end()

    def paintEvent(self, event):
        w, h = self.width(), self.height()
        key = (w, h, self.n, self.graph, tuple(self.span or ()), tuple(k['frame'] for k in self.keys))
        if self.drawn_plan is not self.plan or self.static_key != key:
            self.draw_background(w, h)
            self.drawn_plan = self.plan
            self.static_key = key
        p = QPainter(self)
        p.drawPixmap(0, 0, self.background)
        x = round(self.index*(w-1)/max(1, self.n-1))
        p.fillRect(x, 0, 2, h, QColor('#edf6ff'))
        p.fillRect(x-4, 0, 10, 7, QColor('#edf6ff'))
        p.end()
