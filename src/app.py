import copy
import traceback
import os
import re
import sys
import time
import subprocess as sp
from pathlib import Path
from fractions import Fraction
import av
import numpy as np
from PySide6.QtCore import QTimer, Qt
from PySide6.QtGui import QColor
from formation import TARGETS
from widgets import Playback, Reader, Timeline, Viewer, Worker, pix
from project import Project
from render import CODECS, PRESETS, SIZES, export
from motion import AIRCRAFT, DEFAULTS, MODES, analyze, solve, solve_span, track_path
from media import DEFAULT, HIDDEN, ROOT, base, inspect, proxy, run, scan, tool
from color import monitor
from PySide6.QtCore import QSize, QLockFile, QStandardPaths
from PySide6.QtGui import QShortcut, QKeySequence, QIcon
from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
                               QPushButton, QLabel, QComboBox, QCheckBox, QListWidget, QListWidgetItem, QSlider, QFileDialog,
                               QMessageBox, QScrollArea, QProgressBar, QSpinBox, QTabWidget, QLineEdit, QInputDialog)
from color import cube

VERSION = '1.3.1'
# 旧工程和区间按算法编号存储。界面顺序与编号独立，两个入口共用此表。
MODE_CHOICES = {'飞机锁定': 8, '自然跟随': 7, '全局增稳': 3}


def parse_span(text, frames):
    """把界面中包含两端、从 1 计数的范围换算为时间轴索引。"""
    match = re.fullmatch(r'\s*(\d+)\s*[-–—,，至]\s*(\d+)\s*', text)
    if not match:
        raise ValueError('请用短横线分隔两个帧号，例如 814-1233')
    a, b = map(int, match.groups())
    if not 1 <= a <= b <= frames:
        raise ValueError(f'帧号应在 1 至 {frames} 之间，出点不能早于入点')
    return [a-1, b-1]


def row(layout):
    r = QHBoxLayout()
    r.setSpacing(6)
    layout.addLayout(r)
    return r


def button(l, text, fn, primary=False):
    b = QPushButton(text)
    if primary:
        b.setObjectName('primary')
    b.clicked.connect(lambda: fn())
    l.addWidget(b)
    return b


def combo(l, items):
    b = QComboBox()
    b.addItems(items)
    l.addWidget(b)
    return b


def label(l, text='', name=''):
    v = QLabel(text)
    if name:
        v.setObjectName(name)
    l.addWidget(v)
    return v


def check(l, title, checked=False):
    c = QCheckBox(title)
    c.setChecked(checked)
    l.addWidget(c)
    return c


def slider(l, title, lo, hi, value):
    r = row(l)
    label(r, title)
    r.addStretch()
    value_label = label(r, str(value)+'%', 'number')
    s = QSlider(Qt.Horizontal)
    s.setRange(lo, hi)
    s.setValue(value)
    s.valueChanged.connect(lambda x: value_label.setText(str(x)+'%'))
    l.addWidget(s)
    return s


def column():
    w = QWidget()
    l = QVBoxLayout(w)
    l.setSpacing(9)
    return w, l


class Window(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('AeroStab  航稳   ·   '+VERSION)
        self.resize(1460, 890)
        self.setMinimumSize(1070, 680)
        self.setAcceptDrops(True)
        self.project = self.reader = self.worker = self.m = self.data = None
        self.params = copy.deepcopy(AIRCRAFT)
        self.loading = self.hold = False
        self.undo_stack = []
        self.redo_stack = []
        self.items = {}
        self.clips = {}
        self.group_ids = set()
        self.jobs = []
        self.custom = ''
        self.playback = None
        self.timer = QTimer(self)
        self.timer.setTimerType(Qt.PreciseTimer)
        self.timer.timeout.connect(self.tick)
        self.debounce = QTimer(self)
        self.debounce.setSingleShot(True)
        self.debounce.timeout.connect(self.recalc)
        root, l = column()
        self.setCentralWidget(root)
        top = row(l)
        label(top, '  AERO<span style="color:#52dec4">STAB</span>   航稳  ', 'brand')
        button(top, '打开文件夹', self.pick)
        if DEFAULT is not None:
            button(top, '载入航展', lambda: self.open(DEFAULT))
        top.addStretch()
        self.resume = button(top, '恢复队列', self.recover)
        self.resume.hide()
        button(top, '分析当前', lambda: self.launch(False, True))
        button(top, '分析勾选', lambda: self.launch(False))
        button(top, '导出勾选', lambda: self.launch(True), True)
        body = row(l)
        self.left, left = column()
        self.left.setFixedWidth(234)
        body.addWidget(self.left)
        self.count = label(left, '素材库   /   0', 'title')
        self.filter = combo(left, ['全部素材', '待复核', '未分析', '导出失败'])
        self.filter.currentIndexChanged.connect(self.filter_list)
        self.list = QListWidget()
        self.list.setIconSize(QSize(68, 42))
        self.list.currentItemChanged.connect(self.select)
        left.addWidget(self.list, 1)
        r = row(left)
        button(r, '全选', lambda: self.mark(True))
        button(r, '清空勾选', lambda: self.mark(False))
        button(r, '重试', self.retry)
        self.meta = label(left, '', 'muted')
        self.meta.setWordWrap(True)
        mid, center = column()
        body.addWidget(mid, 1)
        self.heading = label(center, '监看   /   未载入', 'title')
        self.viewer = Viewer()
        center.addWidget(self.viewer, 1)
        self.viewer.roi.connect(self.set_roi)
        self.viewer.toggle.connect(self.paint_frame)
        tools = row(center)
        self.view = combo(tools, ['原片', '增稳', '左右对比', '滑动对比', '裁切框'])
        self.view.setCurrentIndex(1)
        self.view.setToolTip('裁切框视图中，青色为输出范围，黄色为识别轮廓，橙色为待复核。')
        self.view.currentIndexChanged.connect(self.paint_frame)
        self.lut_enable = check(tools, 'LUT', True)
        self.lut_enable.toggled.connect(self.paint_frame)
        tools.addStretch()
        button(tools, '−1', lambda: self.seek(self.line.index-1))
        self.play = button(tools, '播放', self.toggle)
        button(tools, '+1', lambda: self.seek(self.line.index+1))
        button(tools, '全屏', self.full)
        self.hint = label(center, '空格播放  ·  B 原片  ·  L 监看  ·  I / O 入出点  ·  R 校正对照  ·  F 全屏', 'muted')
        self.tabs = QTabWidget()
        self.tabs.setFixedWidth(294)
        body.addWidget(self.tabs)

        def tab(title):
            w, t = column()
            sc = QScrollArea()
            sc.setWidgetResizable(True)
            sc.setWidget(w)
            self.tabs.addTab(sc, title)
            return t
        t = tab('增稳')
        label(t, '运动处理', 'title')
        self.mode = combo(t, [])
        for name, mode in MODE_CHOICES.items():
            self.mode.addItem(name, mode)
        self.mode.setCurrentIndex(self.mode.findData(AIRCRAFT['mode']))
        self.mode.setToolTip('飞机锁定跟紧单机或整队，适合航展。\n自然跟随保留缓慢运镜。两者都使用固定倍率。\n全局增稳按画面整体运动减轻抖动。')
        self.target = combo(t, TARGETS)
        self.target.setToolTip('自动识别多机时按整队取景。只跟一架时可框选指定机体。')
        self.target.currentIndexChanged.connect(self.switch_target)
        self.target_note = label(t, '分析后显示锁定对象', 'muted')
        self.quality = combo(t, ['快速分析', '标准分析', '精细分析'])
        self.quality.setCurrentIndex(1)
        self.rolling = slider(t, '滚动快门校正', 0, 100, AIRCRAFT['rolling'])
        self.rolling.setToolTip('飞机锁定和自然跟随适用。仅处理能验证读出时间的 Sony 素材。0% 为纯平移。')
        self.rolling.valueChanged.connect(self.changed)
        self.controls = {}
        for key, title, lo, hi in [('strength', '平滑强度', 0, 100), ('crop', '最大放大倍率', 100, 300), ('x', '构图中心 X', 0, 100), ('y', '构图中心 Y', 0, 100)]:
            self.controls[key] = slider(t, title, lo, hi, AIRCRAFT[key])
        for s in self.controls.values():
            s.valueChanged.connect(self.changed)
        self.mode.currentIndexChanged.connect(lambda _: self.switch_mode(self.mode.currentData()))
        self.quality.currentIndexChanged.connect(self.changed)
        r = row(t)
        button(r, '框选区域', self.box)
        button(r, '清除框选', lambda: self.set_roi([]))
        r = row(t)
        button(r, '添加关键帧', lambda: self.keyframe(True))
        button(r, '删除关键帧', lambda: self.keyframe(False))
        r = row(t)
        button(r, '撤销', lambda: self.history(False))
        button(r, '重做', lambda: self.history(True))
        button(r, '重置', lambda: self.replace_params(copy.deepcopy(AIRCRAFT)))
        button(t, '将参数应用到勾选素材', self.apply_checked)
        r = row(t)
        button(r, '设入点', lambda: self.boundary(True))
        button(r, '设出点', lambda: self.boundary(False))
        r = row(t)
        self.span_label = label(r, '整段', 'muted')
        self.span_label.setWordWrap(True)
        r.addStretch()
        self.range_button = button(r, '输入帧号', self.input_span)
        self.range_button.setToolTip('Ctrl+G 精确输入起止帧。已抽查的素材会预填建议区间。')
        self.span_preview = check(t, '按入出点独立取景预览')
        self.span_preview.toggled.connect(self.recalc)
        r = row(t)
        button(r, '清除区间', self.clear_span)
        button(r, '导出此区间', lambda: self.launch(True, True, trim=True))
        r = row(t)
        button(r, '区间模式', self.region)
        button(r, '局部精析', self.remeasure)
        self.detail = label(t, '', 'muted')
        self.detail.setWordWrap(True)
        t.addStretch()
        t = tab('色彩')
        label(t, '监看转换', 'title')
        self.lut = combo(t, ['S-Log3 → 709 柔和高光'])
        button(t, '导入 .cube', self.load_cube)
        self.amount = slider(t, 'LUT 强度', 0, 100, 100)
        self.lut.currentIndexChanged.connect(self.paint_frame)
        self.amount.valueChanged.connect(self.paint_frame)
        self.burn = check(t, '将所选 LUT 烧录到导出视频')
        label(t, '默认仅影响预览。烧录会改变颜色，\n请勿在剪辑软件中重复套用。', 'muted')
        t.addStretch()
        t = tab('导出')
        label(t, '输出预设', 'title')
        self.preset = combo(t, PRESETS)
        self.codec = combo(t, CODECS)
        self.codec.hide()
        self.preset.currentIndexChanged.connect(lambda i: self.codec.setVisible(i == 5))
        self.size = combo(t, SIZES)
        label(t, 'HEVC / H.264 质量值（越低越清晰）')
        self.cq = QSpinBox()
        self.cq.setRange(10, 35)
        self.cq.setValue(18)
        t.addWidget(self.cq)
        self.cpu = check(t, '使用软件编码')
        button(t, '仅导出当前素材', lambda: self.launch(True, True), True)
        label(t, '工程与代理', 'title')
        self.height = combo(t, ['1080p 代理', '720p 代理', '原片预览'])
        self.height.currentIndexChanged.connect(self.change_height)
        label(t, '代理缓存上限（GiB）')
        self.budget = QSpinBox()
        self.budget.setRange(1, 2000)
        self.budget.setValue(50)
        t.addWidget(self.budget)
        button(t, '清理本工程代理', self.cleanup)
        button(t, '选择工程与输出根目录', self.choose_out)
        self.location = label(t, '', 'muted')
        self.location.setWordWrap(True)
        t.addStretch()
        timeline = row(l)
        self.clock = label(timeline, '00:00.000', 'number')
        self.zoom = label(timeline, '', 'muted')
        timeline.addStretch()
        label(timeline, '青色 · 运动     橙色 · 待复核     黄色 · 关键帧', 'muted')
        button(timeline, '下一异常', self.next_alert)
        button(timeline, '轨迹曲线', self.curves)
        self.line = Timeline()
        self.line.seek.connect(self.seek)
        l.addWidget(self.line)
        bottom = row(l)
        self.status = label(bottom, '就绪', 'muted')
        self.status.setMinimumWidth(300)
        bottom.addStretch()
        self.hardware = label(bottom, '', 'muted')
        self.load_meter = QTimer(self)
        self.load_meter.timeout.connect(self.read_meter)
        self.load_meter.start(4000)
        self.meter_proc = None
        self.stage_key = None
        self.progress = QProgressBar()
        self.progress.setFixedSize(195, 16)
        bottom.addWidget(self.progress)
        self.pause = button(bottom, '暂停', self.pause_job)
        button(bottom, '取消任务', self.cancel)
        for seq, fn in [('Space', self.toggle), ('F', self.full), ('L', self.lut_enable.toggle), ('Ctrl+Z', lambda: self.history(False)), ('Ctrl+Y', lambda: self.history(True)), ('Right', lambda: self.seek(self.line.index+1)), ('Left', lambda: self.seek(self.line.index-1))]:
            QShortcut(QKeySequence(seq), self, activated=fn)
        QShortcut(QKeySequence('I'), self, activated=lambda: self.boundary(True))
        QShortcut(QKeySequence('O'), self, activated=lambda: self.boundary(False))
        QShortcut(QKeySequence('R'), self, activated=self.toggle_rolling)
        QShortcut(QKeySequence('Ctrl+G'), self, activated=self.input_span)
        self.thumbs = QTimer(self)
        self.thumbs.timeout.connect(self.thumbnail)

    def toggle_rolling(self):
        if self.m and self.params['mode'] in (7, 8):
            current = self.rolling.value()
            if current:
                self.last_rolling = current
            self.rolling.setValue(0 if current else getattr(self, 'last_rolling', AIRCRAFT['rolling']))
            self.status.setText('滚动快门校正  ' + str(self.rolling.value()) + '%')

    def read_meter(self):
        if self.timer.isActive():
            return
        if self.meter_proc is not None:
            if self.meter_proc.poll() is None:
                return
            output = self.meter_proc.communicate()[0]
            if self.meter_proc.returncode:
                self.load_meter.stop()
                self.meter_proc = None
                return
            fields = output.decode(errors='replace').strip().splitlines()
            if fields:
                v = fields[0].split(', ')
                if len(v) == 3:
                    self.hardware.setText(f'GPU  {v[0]}%     显存  {v[1]} / {v[2]} MiB')
        try:
            self.meter_proc = sp.Popen(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,memory.total',
                                       '--format=csv,noheader,nounits'], stdout=sp.PIPE, stderr=sp.DEVNULL, creationflags=HIDDEN)
        except OSError:
            self.load_meter.stop()

    def error(self, msg):
        self.stop()
        QMessageBox.warning(self, '航稳', str(msg))

    def keyPressEvent(self, e):
        if e.key() == Qt.Key_B and not e.isAutoRepeat():
            self.hold = True
            self.paint_frame()
        elif e.key() == Qt.Key_Escape and self.isFullScreen():
            self.full()
        else:
            super().keyPressEvent(e)

    def keyReleaseEvent(self, e):
        if e.key() == Qt.Key_B and not e.isAutoRepeat():
            self.hold = False
            self.paint_frame()
        else:
            super().keyReleaseEvent(e)

    def full(self):
        state = self.isFullScreen()
        self.left.setVisible(state)
        self.tabs.setVisible(state)
        if state:
            self.showNormal()
        else:
            self.showFullScreen()

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        p = Path(e.mimeData().urls()[0].toLocalFile())
        self.open(p if p.is_dir() else p.parent, focus=p)

    def pick(self):
        p = QFileDialog.getExistingDirectory(self, '打开视频文件夹')
        if p:
            self.open(Path(p))

    def choose_out(self):
        if not self.m:
            return
        p = QFileDialog.getExistingDirectory(self, '选择工程存储位置')
        if p:
            self.open(self.folder, Path(p)/'AeroStab')

    def open(self, folder, out=None, focus=None):
        if self.worker:
            return self.error('请先结束当前任务')
        folder = Path(folder).resolve()
        if not folder.is_dir():
            return self.error('找不到素材目录')
        try:
            ms = scan(folder)
            if not ms:
                return self.error('未找到支持的视频')
            target = out or base(folder)
            if target.resolve() == folder or folder in target.resolve().parents:
                raise ValueError('请选择原片目录以外的工程目录')
            project = Project(target)
        except Exception as e:
            return self.error(e)
        self.stop()
        self.release()
        if self.project:
            self.project.close()
        self.folder = folder
        self.project = project
        self.out = project.out
        self.location.setText(str(self.out))
        self.loading = True
        self.budget.setValue(project.get('budget', 50))
        self.height.setCurrentIndex(project.get('height', 0))
        self.list.clear()
        self.items = {}
        self.clips = {}
        self.m = None
        self.group_ids.clear()
        self.count.setText(f'素材库   /   {len(ms)}')
        self.filter.setCurrentIndex(0)
        self.loading = False
        for m in ms:
            k = m['id']
            self.clips[k] = m
            item = QListWidgetItem(self.list)
            item.setData(Qt.UserRole, k)
            item.setCheckState(Qt.Unchecked)
            item.setSizeHint(QSize(198, 58))
            self.items[k] = item
            saved = project.get('v13-state'+k, '未分析')
            params = self.get_params(k)
            row = project.review.get(k, {}) if self.resolution(m) == 1080 else {}
            if not isinstance(row, dict):
                row = {}
            self.framing_badge(k, params)
            if saved == '未分析' and track_path(m, self.out, params, self.resolution(m)).exists():
                saved = '已分析 · 复核' if params == AIRCRAFT and row.get('review') else '已分析'
            self.set_state(k, saved)
            if saved == '失败':
                item.setToolTip(project.get('v13-reason'+k, ''))
        self.resume.setVisible(bool(project.get('v13-pending')))
        self.todo = list(self.clips)
        self.thumbs.start(150)
        self.list.setCurrentRow(next((i for i, m in enumerate(ms) if Path(m['path']) == focus), 0))
        self.status.setText('已载入   ·   '+str(folder.name))

    def thumbnail(self):
        if not self.todo:
            self.thumbs.stop()
            return
        if self.timer.isActive():
            return
        k = self.todo.pop(0)
        m = self.clips[k]
        path = self.out/'Cache'/f"{k}-{self.resolution(m)}.mp4"
        if not path.exists():
            return
        try:
            with av.open(str(path)) as c:
                f = next(c.decode(video=0))
                self.items[k].setIcon(
                    QIcon(pix(f.reformat(width=112, height=64, format='rgb24').to_ndarray())))
        except Exception:
            pass

    def framing_badge(self, k, params):
        self.group_ids.discard(k)
        if params.get('mode') != 8 or params.get('roi') or params.get('target') == 1:
            return
        if params.get('target') == 2:
            self.group_ids.add(k)
            return
        m = self.clips[k]
        path = track_path(m, self.out, params, self.resolution(m))
        if path.exists():
            try:
                with np.load(path) as z:
                    if bool(z['automatic']):
                        self.group_ids.add(k)
            except (OSError, KeyError, ValueError):
                pass

    def set_state(self, k, state):
        it = self.items[k]
        it.setData(Qt.UserRole+1, state)
        group = '   编队' if k in self.group_ids else ''
        it.setText(Path(self.clips[k]['path']).stem+group+'\n'+state)
        it.setForeground(QColor('#ffac80' if '失败' in state or '复核' in state else '#c5d5e5'))

    def mark(self, value):
        for it in self.items.values():
            if not it.isHidden():
                it.setCheckState(Qt.Checked if value else Qt.Unchecked)

    def filter_list(self):
        for it in self.items.values():
            it.setHidden(['', '复核', '未分析', '失败'][self.filter.currentIndex()] not in it.data(Qt.UserRole+1))

    def checked(self): return [k for k, it in self.items.items()
                               if it.checkState() == Qt.Checked and not it.isHidden()]

    def resolution(self, m): return [1080, 720, m['h']][self.height.currentIndex()]
    def get_params(self, k): return self.project.get('v13-params'+k, copy.deepcopy(AIRCRAFT))

    def release(self):
        self.stop()
        if self.reader:
            self.reader.close()
            self.reader = None

    def select(self, it, old=None):
        if not it or self.loading:
            return
        self.stop()
        self.debounce.stop()
        self.release()
        k = it.data(Qt.UserRole)
        self.m = m = self.clips[k]
        self.line.index = 0
        self.line.n = max(1, m['n'])
        self.span = [0, self.line.n-1]
        self.span_label.setText('整段')
        self.range_button.setText('建议帧号' if self.project.suggestion(k) else '输入帧号')
        self.span_preview.blockSignals(True)
        self.span_preview.setChecked(False)
        self.span_preview.blockSignals(False)
        self.undo_stack.clear()
        self.redo_stack.clear()
        self.viewer.box = False
        self.line.plan = None
        self.data = None
        self.viewer.image = None
        self.update_controls(self.get_params(k))
        self.heading.setText(Path(m['path']).name[:42] +
                             f"    /    {m['w']} × {m['h']}    ·    {float(Fraction(m['fps'])):.2f}p")
        self.meta.setText(
            f"{m['codec'].upper()}   ·   {m['pix']}\n{m['gamma']}    {m['gamut']}\n"+('RTMD 运动数据' if m['rtmd'] else '视觉分析'))
        self.lut_enable.setChecked(self.project.get('monitor', 's-log3' in m['gamma']))
        self.load_reader()

    def load_reader(self):
        self.release()
        if not self.m:
            return
        m = self.m
        path = self.out/'Cache'/f"{m['id']}-{self.resolution(m)}.mp4"
        try:
            self.reader = Reader(path if path.exists() else m['path'])
        except Exception as e:
            return self.error(e)
        self.reload()

    def reload(self):
        self.data = None
        m = self.m
        if not m:
            return
        h = self.resolution(m)
        if track_path(m, self.out, self.params, h).exists():
            try:
                self.data = analyze(m, self.out, self.params, height=h)
            except Exception as e:
                return self.error(e)
        self.recalc()

    def recalc(self):
        if not self.m:
            return
        self.line.plan = None
        self.target_note.setText('分析后显示锁定对象')
        self.target_note.setToolTip('')
        self.line.keys = self.params['keys']
        self.line.span = self.span.copy() if self.span_preview.isChecked() else None
        if self.data:
            try:
                if self.span_preview.isChecked():
                    p = solve_span(self.m, self.data, self.params, self.span[0], self.span[1]+1)
                else:
                    p = solve(self.m, self.data, self.params)
                if self.params['mode'] == 8:
                    raw = self.data[0]
                    p['subject_box'] = raw[:, [8,9,5,6]] / ([self.m['w'], self.m['h']]*2)
                    if self.span_preview.isChecked():
                        p['subject_box'][:self.span[0]] = 0
                        p['subject_box'][self.span[1]+1:] = 0
                self.line.plan = p
                corr = self.data[2]['correlation']
                if self.params['mode'] in (7, 8):
                    if self.params['mode'] == 8:
                        note = '当前取景   ·   '+self.tracking_label()
                        if 's-log3' in self.m.get('gamma','').lower() and not self.params.get('roi'):
                            count = self.data[2].get('lut_frames', 0)
                            note += '   ·   LUT 辅助' if count else ''
                            self.target_note.setToolTip(
                                f'S-Log3 识别 LUT 在整条素材中补充了 {count} 帧的轮廓。独立于监看与导出。')
                        self.target_note.setText(note)
                    rs = '已启用' if np.any(p['skew']) else '未启用'
                    self.detail.setText(f"固定倍率   ·   逐行校正{rs}\n待复核 {p['warn'].sum()} 帧")
                    self.paint_frame()
                    return
                self.detail.setText(
                    f"同步相关度  X {corr[0]:.2f}   Y {corr[1]:.2f}\n待复核 {p['warn'].sum()} 帧   ·   关键帧 {len(self.line.keys)}")
            except Exception as e:
                self.detail.setText(str(e))
        else:
            self.detail.setText('点击「分析当前」生成运动轨迹')
        self.paint_frame()

    def selected_lut(self):
        return '709' if self.lut.currentIndex() == 0 else self.custom

    def view_options(self):
        mode = 0 if self.hold else self.view.currentIndex()
        lut = self.selected_lut() if self.lut_enable.isChecked() else ''
        return mode, lut, self.amount.value()

    def paint_frame(self):
        if not self.reader:
            return
        # 用户切换画面或参数时，舍弃按旧参数预取的内容，从当前帧继续。
        resume = self.timer.isActive()
        if resume:
            self.stop()
        try:
            i = self.line.index
            f = self.reader.at(i, 896 if resume else 1920)
            self.viewer.render(f, self.m, self.line.plan, i, *self.view_options())
            self.frame_status()
            if resume:
                self.toggle()
        except Exception as e:
            self.stop()
            self.status.setText('预览异常  '+str(e)[:72])

    def frame_status(self):
        i = self.line.index
        fps = self.reader.fps
        self.clock.setText(f'{int(i/fps/60):02d}:{i/fps % 60:06.3f}    {i+1} / {self.line.n}')
        q = self.line.plan
        if self.span_preview.isChecked() and not self.span[0] <= i <= self.span[1]:
            self.zoom.setText('  区间外  ·  原片预览')
        elif q is not None:
            z = q['zoom'][i]
            size = f"{round(self.m['w']/z)}×{round(self.m['h']/z)}"
            flag = '  ·  待复核' if q['warn'][i] else ''
            tracking = f"可信度 {q['confidence'][i]:.0%}"
            if self.params['mode'] in (7, 8) and not q['protected'][i]:
                tracking = '未完整锁定'
            elif self.params['mode'] == 8:
                tracking = self.tracking_label()
            self.zoom.setText(f"  {z*100:.1f}%   ·   有效 {size}   ·   {tracking}"+flag)
        else:
            self.zoom.setText('  原片预览')
        self.line.update()

    def tracking_label(self):
        if self.params.get('roi'):
            return '手动框选'
        raw = self.data[0]
        return '编队' if raw.shape[1]>=12 and raw[0,11] else '单机'

    def seek(self, i):
        self.stop()
        self.line.index = max(0, min(i, self.line.n-1))
        self.paint_frame()

    def stop(self):
        self.timer.stop()
        if self.playback is not None:
            self.playback.close()
            self.playback = None
        self.play.setText('播放')

    def toggle(self):
        if not self.reader:
            return
        if self.timer.isActive():
            self.stop()
            self.paint_frame()
            return
        a, b = self.span if self.span_preview.isChecked() else (0, self.line.n-1)
        if not a <= self.line.index < b:
            self.seek(a)
        if a == b:
            return
        self.playback = Playback(self.reader.path, self.m, self.line.plan, self.line.index+1, b,
                                 *self.view_options(), self.viewer.cut)
        self.deadline = None
        self.timer.start(3)
        self.play.setText('暂停')

    def tick(self):
        if self.playback is None:
            return
        try:
            frame = self.playback.take(self.deadline is None)
            if frame is None:
                self.timer.start(2)
                return
            i, rgb = frame
            # 使用绝对截止时间消除帧率取整误差。负载高时顺延，禁止按墙钟跳过帧。
            now = time.monotonic()
            period = 1/self.reader.fps
            if self.deadline is None or now-self.deadline > period*.6:
                self.deadline = now
            self.deadline += period
            self.line.index = i
            self.viewer.present(rgb, self.playback.mode)
            self.frame_status()
            if i == self.playback.end:
                self.stop()
                self.paint_frame()
                return
            self.timer.start(max(1, round((self.deadline-time.monotonic())*1000)))
        except Exception as e:
            self.stop()
            self.status.setText('预览异常  '+str(e)[:72])

    def curves(self):
        self.line.graph = not self.line.graph
        self.line.update()

    def next_alert(self):
        if self.line.plan is None:
            return
        mask = self.line.plan['warn']
        starts = np.flatnonzero(mask & ~np.r_[False, mask[:-1]])
        if len(starts):
            self.seek(int(next((x for x in starts if x > self.line.index), starts[0])))

    def update_controls(self, p):
        self.loading = True
        self.params = p
        index = self.mode.findData(p['mode'])
        # 旧模式只在当前素材上提示，调其他参数时不会自动切换算法。
        self.mode.setPlaceholderText('旧版 · '+MODES[p['mode']] if index < 0 else '')
        self.mode.setCurrentIndex(index)
        self.quality.setCurrentIndex(p['quality'])
        self.target.setCurrentIndex(p.get('target', 0))
        self.target.setVisible(p['mode'] == 8)
        self.target_note.setVisible(p['mode'] == 8)
        self.rolling.setEnabled(p['mode'] in (7, 8))
        self.rolling.setValue(p.get('rolling', 85))
        for k, s in self.controls.items():
            s.setValue(p[k])
        self.loading = False

    def replace_params(self, p, remember=True):
        if not self.m or p == self.params:
            return
        if remember:
            self.undo_stack.append(self.params)
            self.undo_stack = self.undo_stack[-120:]
            self.redo_stack.clear()
        again = any(p.get(k) != self.params.get(k) for k in ('mode', 'target', 'quality', 'roi', 'local'))
        self.update_controls(p)
        self.project.set('v13-params'+self.m['id'], p)
        if again:
            key = self.m['id']
            self.framing_badge(key, p)
            self.set_state(key, self.items[key].data(Qt.UserRole+1))
            self.reload()
        else:
            self.debounce.start(80)

    def switch_mode(self, mode):
        if self.loading or not self.m or mode is None:
            return
        options = dict(self.params, mode=mode)
        if mode == 6:
            options.update(strength=100, crop=300)
        elif mode in (7, 8):
            options.update(strength=AIRCRAFT['strength'], crop=AIRCRAFT['crop'])
        elif self.params['mode'] in (6, 7, 8):
            options.update(strength=DEFAULTS['strength'], crop=DEFAULTS['crop'])
        self.replace_params(options)

    def switch_target(self, target):
        if self.loading or not self.m:
            return
        self.replace_params(dict(self.params, target=target, roi=None))

    def changed(self):
        if self.loading or not self.m:
            return
        self.replace_params(dict(self.params, target=self.target.currentIndex(),
                                 quality=self.quality.currentIndex(), rolling=self.rolling.value(),
                                 **{k: s.value() for k, s in self.controls.items()}))

    def history(self, redo):
        src, dst = (self.redo_stack, self.undo_stack) if redo else (self.undo_stack, self.redo_stack)
        if src:
            dst.append(self.params)
            self.replace_params(src.pop(), False)

    def keyframe(self, add):
        if not self.m:
            return
        i = self.line.index
        keys = [k for k in self.params['keys'] if k['frame'] != i]
        if add:
            keys.append(dict(frame=i, **{k: s.value() for k, s in self.controls.items()}))
        self.replace_params(dict(self.params, keys=sorted(keys, key=lambda k: k['frame'])))

    def boundary(self, start):
        if not self.m:
            return
        self.span[0 if start else 1] = self.line.index
        if self.span[0] > self.span[1]:
            self.span[1 if start else 0] = self.line.index
        self.refresh_span()

    def input_span(self):
        if not self.m:
            return
        self.stop()
        a, b = self.span
        suggested = self.project.suggestion(self.m['id']) if self.span == [0, self.line.n-1] else None
        initial = suggested or f'{a+1}-{b+1}'
        hint = '已预填抽查区间，可修改。' if suggested else ''
        value, ok = QInputDialog.getText(self, '精确取景', hint+'输入起止帧，含两端（例如 814-1233）', text=initial)
        if not ok:
            return
        try:
            self.span = parse_span(value, self.line.n)
        except ValueError as exc:
            return self.error(str(exc))
        self.line.index = self.span[0]
        self.refresh_span()

    def refresh_span(self):
        self.span_label.setText(f'{self.span[0]+1} – {self.span[1]+1} 帧')
        if self.span_preview.isChecked():
            self.recalc()
        else:
            self.span_preview.setChecked(True)

    def clear_span(self):
        self.span = [0, self.line.n-1]
        self.span_label.setText('整段')
        self.span_preview.setChecked(False)

    def region(self):
        if not self.m:
            return
        items = [*MODE_CHOICES, '保持原片', '清除所有区间']
        name, ok = QInputDialog.getItem(self, '区间处理', '选择此范围的增稳模式', items, 0, False)
        if not ok:
            return
        regions = list(self.params.get('regions', []))
        if name == '清除所有区间':
            regions = []
        else:
            options = {'mode': MODE_CHOICES[name]} if name in MODE_CHOICES else {'mode': 0, 'strength': 0}
            regions.append(dict(range=self.span.copy(), options=options))
        self.replace_params(dict(self.params, regions=regions))

    def remeasure(self):
        if not self.m or self.worker:
            return
        self.replace_params(dict(self.params, local=self.span.copy()))
        self.launch(False, True)

    def box(self):
        if not self.m:
            return
        self.stop()
        self.view.setCurrentIndex(0)
        self.viewer.box = True
        self.status.setText('在原片画面上拖动框选，松开后点击分析当前')

    def set_roi(self, values):
        if not self.m:
            return
        options = dict(self.params, roi=([self.line.index]+values) if values else None)
        if options['mode'] == 8:
            options['target'] = 1 if values else 0
        self.replace_params(options)
        self.view.setCurrentIndex(1)

    def apply_checked(self):
        if not self.m:
            return
        for k in self.checked():
            if k != self.m['id']:
                synced = dict(self.params, keys=[], roi=None, regions=[], local=None)
                self.project.set('v13-params'+k, synced)
                self.framing_badge(k, synced)
                self.set_state(k, self.items[k].data(Qt.UserRole+1))
        self.status.setText('已同步基础增稳参数，不复制框选与关键帧')

    def load_cube(self):
        name, _ = QFileDialog.getOpenFileName(self, '加载 3D LUT', '', 'LUT (*.cube *.CUBE)')
        if not name:
            return
        try:
            cube(name, Path(name).stat().st_mtime_ns)
        except Exception as e:
            return self.error(e)
        self.custom = name
        if self.lut.count() > 1:
            self.lut.removeItem(1)
        self.lut.addItem(Path(name).name)
        self.lut.setCurrentIndex(1)
        self.lut_enable.setChecked(True)

    def change_height(self):
        if self.loading or not self.project:
            return
        self.project.set('height', self.height.currentIndex())
        self.stop()
        self.load_reader()

    def cleanup(self):
        if not self.project or self.worker:
            return
        if QMessageBox.question(self, '清理代理', '仅删除本工程自动生成的预览代理，保留分析轨迹和所有原片。继续吗？') != QMessageBox.Yes:
            return
        self.stop()
        self.release()
        self.project.prune(0)
        self.load_reader()

    def settings(self):
        return dict(preset=self.preset.currentIndex(), size=self.size.currentIndex(), codec=self.codec.currentIndex(), cq=self.cq.value(), burn=self.burn.isChecked(), cpu=self.cpu.isChecked(), lut=self.selected_lut(), amount=self.amount.value())

    def launch(self, export, current=False, keys=None, trim=False):
        if not self.m or self.worker:
            return
        keys = keys if keys is not None else ([self.m['id']] if current else self.checked())
        if not keys:
            return self.error('请先勾选至少一条素材')
        if self.project.get('v13-pending'):
            if QMessageBox.question(self, '未完成队列', '已有未完成任务。用新队列替换旧队列吗？') != QMessageBox.Yes:
                return
        jobs = [dict(media=self.clips[k], params=self.get_params(k), settings=self.settings(),
                     height=self.resolution(self.clips[k]), export=export) for k in keys]
        if trim:
            jobs[0]['settings'].update(start=self.span[0], end=self.span[1]+1)
        self.start(jobs)

    def start(self, jobs):
        if not jobs or self.worker:
            return
        self.jobs = jobs
        self.total = len(jobs)
        self.project.set('budget', self.budget.value())
        self.project.set('v13-pending', jobs)
        self.resume.hide()
        self.worker = Worker(jobs.copy(), self.out)
        self.worker.status.connect(self.job_status)
        self.worker.result.connect(self.done)
        self.worker.failed.connect(self.failed)
        self.worker.finished.connect(self.finished)
        self.worker.start()

    def job_status(self, k, msg, f):
        stage = msg+f' {f:.0%}'
        self.set_state(k, stage)
        self.progress.setValue(int(f*100))
        if (k, msg) != self.stage_key:
            self.stage_key = (k, msg)
            self.stage_time = time.monotonic()
        elapsed = time.monotonic()-self.stage_time
        eta = ''
        if f > .001 and elapsed > .8:
            rate = self.clips[k]['n']*f/elapsed
            remain = int(elapsed*(1-f)/f)
            eta = f'   ·   {rate:.1f} fps   余 {remain//60}:{remain % 60:02d}'
        self.status.setText(
            f"{self.total-len(self.jobs)+1}/{self.total}    {Path(self.clips[k]['path']).stem}   ·   {stage}"+eta)

    def dequeue(self, k):
        self.jobs = [j for j in self.jobs if j['media']['id'] != k]
        self.project.set('v13-pending', self.jobs)

    def done(self, k, stats):
        self.framing_badge(k, self.get_params(k))
        state = '已导出' if 'dest' in stats else '已分析'
        if stats['alerts'] > stats['frames']*.1 or stats['before'] is None or stats['after'] >= stats['before']:
            state += ' · 复核'
        self.set_state(k, state)
        self.project.set('v13-state'+k, state)
        self.dequeue(k)
        self.todo.append(k)
        self.thumbs.start(150)
        if self.m['id'] == k:
            self.load_reader()

    def failed(self, k, reason):
        self.set_state(k, '失败')
        self.items[k].setToolTip(reason)
        self.project.set('v13-state'+k, '失败')
        if self.jobs:
            self.project.set('v13-failure'+k, self.jobs[0])
        self.project.set('v13-reason'+k, reason)
        self.dequeue(k)
        self.status.setText('失败 · '+reason[:65])

    def retry(self):
        if not self.project or self.worker:
            return
        if self.project.get('v13-pending'):
            return self.error('请先恢复未完成队列')
        jobs = [self.project.get('v13-failure'+k) for k, i in self.items.items() if '失败' in i.data(Qt.UserRole+1)]
        self.start([j for j in jobs if j])

    def recover(self):
        if not self.project:
            return
        jobs = self.project.get('v13-pending', [])
        if any(j['media']['id'] not in self.clips for j in jobs):
            return self.error('源文件已更改，请重新选择任务')
        self.start(jobs)

    def finished(self):
        self.worker.deleteLater()
        self.worker = None
        self.pause.setText('暂停')
        self.resume.setVisible(bool(self.jobs))
        self.progress.setValue(0 if self.jobs else 100)
        self.status.setText(('队列中止，可恢复' if self.jobs else '队列结束')+'   ·   失败 ' +
                            str(sum('失败' in i.data(Qt.UserRole+1) for i in self.items.values())))
        self.project.prune(self.budget.value(), [self.m['id']])
        self.filter_list()

    def pause_job(self):
        if not self.worker:
            return
        c = self.worker.control
        c.paused = not c.paused
        self.pause.setText('继续' if c.paused else '暂停')

    def cancel(self):
        if self.worker:
            self.worker.control.cancel = True

    def closeEvent(self, e):
        if self.worker:
            self.cancel()
            self.status.setText('正在保存队列，任务停止后关闭')
            QTimer.singleShot(350, self.close)
            e.ignore()
            return
        self.stop()
        self.release()
        if self.project:
            self.project.set('budget', self.budget.value())
            self.project.set('monitor', self.lut_enable.isChecked())
            self.project.close()
        e.accept()


def main():
    app = QApplication(sys.argv)
    app.setApplicationName('AeroStab')
    app.setStyle('Fusion')
    app.setStyleSheet((ROOT/'assets/theme.qss').read_text('utf8'))
    lock = QLockFile(str(Path(QStandardPaths.writableLocation(
        QStandardPaths.TempLocation))/'AeroStab-session.lock'))
    if not lock.tryLock(150):
        QMessageBox.information(None, '航稳', '已有实例正在运行，请切换到该窗口。')
        return
    window = Window()
    window.showMaximized()
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT
    if folder is not None and folder.is_dir():
        QTimer.singleShot(50, lambda: window.open(folder))
    app.exec()
    lock.unlock()


if __name__ == '__main__':
    if '--check' in sys.argv:
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            db = Project(Path(tmp))
            db.set('test', 1)
            assert db.get('test') == 1
            db.close()
        assert run([tool(), '-version'])
        if '--layout' in sys.argv:
            os.environ['QT_QPA_PLATFORM'] = 'offscreen'
            qt = QApplication([])
            from PySide6.QtGui import QFontDatabase
            QFontDatabase.addApplicationFont('C:/Windows/Fonts/msyh.ttc')
            qt.setStyle('Fusion')
            qt.setStyleSheet((ROOT/'assets/theme.qss').read_text('utf8'))
            ui = Window()
            assert ui.mode.currentData() == AIRCRAFT['mode']
            assert [ui.mode.itemData(i) for i in range(ui.mode.count())] == [8, 7, 3]
            assert not ui.grab().isNull()
            if DEFAULT is None:
                assert not any(b.text() == '载入航展' for b in ui.findChildren(QPushButton))
        if '--media' in sys.argv:
            source = Path(sys.argv[sys.argv.index('--media')+1])
            m = inspect(source)
            out = base(source.parent)
            if '--layout' in sys.argv:
                ui.open(source.parent, focus=source)
                assert ui.m['id'] == m['id'] and ui.reader is not None
                assert ui.viewer.image is not None and ui.line.plan is not None
                assert not ui.grab().isNull()
                if m['n'] >= 30:
                    ui.span = parse_span('6-25', ui.line.n)
                    ui.refresh_span()
                    ref = solve_span(m, ui.data, ui.params, 5, 25)
                    for key in ('zoom', 'shift', 'skew'):
                        np.testing.assert_allclose(ui.line.plan[key], ref[key])
                    ui.clear_span()
                ui.release()
                ui.project.close()
            r = Reader(proxy(m, out))
            f = r.at(0)
            r.close()
            assert monitor(f).shape == f.shape
            data = analyze(m, out, AIRCRAFT)
            start = m['n']//2
            end = min(m['n'], start+8)
            plan = solve_span(m, data, AIRCRAFT, start, end)
            assert len(plan['shift']) == m['n']
            with tempfile.TemporaryDirectory() as tmp:
                dest = export(m, Path(tmp), plan, dict(start=start, end=end))
                result = inspect(dest)
                assert result['pix'] == 'yuv422p10le' and result['n'] == end-start
        sys.exit(0)
    main()
