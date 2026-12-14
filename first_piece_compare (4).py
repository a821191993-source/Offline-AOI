# -*- coding: utf-8 -*-
"""
首顆自動比對 原型 v0.1
PySide6 + OpenCV + numpy
- Recipe（拚板參數 / 座標檔自適應 / 板序規則 / 對照表）存 NAS：<root>/<BD>/recipe.json
- 標準件：<root>/<BD>/<機台>/golden/  (unit.png + refs/<REF>/main.png, alt_*.png)
- 比對結果：<root>/<BD>/<機台>/results/<時間>_<圖檔名>.json/.csv/.png
"""
import os, sys, re, json, csv, math, time, socket, shutil
import numpy as np
import cv2
from PySide6.QtCore import Qt, QRectF, QPointF, Signal, QSize
from PySide6.QtGui import (QIcon, QPixmap, QImage, QPen, QBrush, QColor, QPainter, QFont,
                           QAction, QDragEnterEvent, QDropEvent)
from PySide6.QtWidgets import (QInputDialog, QListWidget, QListWidgetItem, QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
                               QGridLayout, QLabel, QLineEdit, QPushButton, QComboBox, QSpinBox,
                               QDoubleSpinBox, QCheckBox, QTabWidget, QTableWidget, QTableWidgetItem,
                               QGraphicsView, QGraphicsScene, QGraphicsRectItem, QGraphicsTextItem, QGraphicsLineItem,
                               QFileDialog, QMessageBox, QGroupBox, QSplitter, QTextEdit, QHeaderView,
                               QAbstractItemView, QProgressBar, QMenu)

APP_BUILD = "proto 2026-09-26h"

# ======================================================================
#  核心邏輯（不依賴 Qt，可單獨測試）
# ======================================================================

def norm_header(s):
    return re.sub(r"[\s_\-\(\)\[\]\.:/]+", "", str(s)).upper()

REF_KEYS = ["REFDES", "REF", "DESIGNATOR", "CHIPNUMBER", "LOCATION", "位號", "REFERENCE", "COMPNAME", "COMPONENT", "PARTREF"]
X_KEYS = ["X"]
Y_KEYS = ["Y"]
ROT_KEYS = ["ROTATE", "ROTATION", "ROT", "ANGLE", "角度", "THETA"]
SIDE_KEYS = ["SIDE", "LAYER", "TB", "面"]

def guess_roles(headers):
    """回傳 {'ref':idx,'x':idx,'y':idx,'rot':idx,'side':idx}"""
    roles = {}
    H = [norm_header(h) for h in headers]
    for i, h in enumerate(H):
        if 'ref' not in roles and any(k in h for k in [norm_header(k) for k in REF_KEYS]):
            roles['ref'] = i; continue
    for i, h in enumerate(H):
        if 'rot' not in roles and any(k in h for k in ROT_KEYS):
            roles['rot'] = i
    for i, h in enumerate(H):
        if 'side' not in roles and i not in roles.values() and any(h == k or h.endswith(k) for k in SIDE_KEYS):
            roles['side'] = i
    # X / Y：欄名為 X、或含 X 且含 CENTER/POS/COORD/MID，且不是 ROT 欄
    def axis_match(h, ax):
        if h == ax: return True
        if ax in h and any(k in h for k in ["CENTER", "POS", "COORD", "MID", "LOC"]) and not any(k in h for k in ROT_KEYS):
            return True
        if h.endswith(ax) and len(h) <= 6 and not any(k in h for k in ROT_KEYS):  # e.g. CX, POSX
            return True
        return False
    for ax, key in (("X", "x"), ("Y", "y")):
        for i, h in enumerate(H):
            if i in roles.values(): continue
            if axis_match(h, ax):
                roles[key] = i; break
    return roles

def split_line(line):
    if "\t" in line: return line.rstrip("\r\n").split("\t")
    if "," in line:  return [c.strip() for c in line.rstrip("\r\n").split(",")]
    return re.split(r"\s{1,}", line.strip())

def read_text_any(path):
    raw = open(path, "rb").read()
    for enc in ("utf-8-sig", "utf-8", "cp950", "big5", "gbk", "latin-1"):
        try: return raw.decode(enc)
        except Exception: pass
    return raw.decode("latin-1", "ignore")

def parse_coords(path):
    """自適應座標檔。回傳 (rows[list of dict], info dict)"""
    if path.lower().endswith((".xlsx", ".xls", ".xlsm")):
        try:
            import openpyxl
            wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
            ws = wb.worksheets[0]
            lines = [[("" if v is None else str(v)) for v in r] for r in ws.iter_rows(values_only=True)]
        except Exception as e:
            raise RuntimeError("讀取 Excel 失敗：%s" % e)
    else:
        txt = read_text_any(path)
        lines = [split_line(l) for l in txt.splitlines() if l.strip()]
    # 找標題列：第一列能對到 X 與 Y 的
    hdr_idx = -1; roles = {}
    for i, cells in enumerate(lines[:30]):
        r = guess_roles(cells)
        if 'x' in r and 'y' in r and 'ref' in r:
            hdr_idx = i; roles = r; break
    if hdr_idx < 0:
        raise RuntimeError("找不到同時含 位號/X/Y 的標題列")
    headers = lines[hdr_idx]
    rows = []
    for cells in lines[hdr_idx + 1:]:
        if not cells: continue
        # 分隔線（---- / ====）跳過
        joined = "".join(cells).strip()
        if joined and len(set(joined)) == 1 and joined[0] in "-=_*":
            continue
        try:
            x = float(cells[roles['x']]); y = float(cells[roles['y']])
        except Exception:
            continue
        ref = cells[roles['ref']].strip()
        if not ref: continue
        rot = 0.0
        if 'rot' in roles and roles['rot'] < len(cells):
            try: rot = float(cells[roles['rot']])
            except Exception: rot = 0.0
        side = cells[roles['side']].strip() if 'side' in roles and roles['side'] < len(cells) else ""
        rows.append({"ref": ref, "x": x, "y": y, "rot": rot, "side": side})
    if not rows:
        raise RuntimeError("標題找到了但沒有資料列")
    xs = [r["x"] for r in rows]; ys = [r["y"] for r in rows]
    span = max(max(xs) - min(xs), max(ys) - min(ys))
    # 單位推測：跨度 > 2000 → um；> 200 → mil；否則 mm
    if span > 2000: unit = "um"
    elif span > 200: unit = "mil"
    else: unit = "mm"
    info = {"headers": headers, "roles": {k: headers[v] for k, v in roles.items()},
            "unit_guess": unit, "count": len(rows),
            "span_x": max(xs) - min(xs), "span_y": max(ys) - min(ys),
            "min_x": min(xs), "max_x": max(xs), "min_y": min(ys), "max_y": max(ys)}
    return rows, info

UNIT_TO_MM = {"um": 0.001, "mil": 0.0254, "mm": 1.0}

# ---------------- 板序 ----------------
def unit_numbering(rows, cols, blocks, start_corner, col_first, serpentine, mirror, block_continuous):
    """回傳 dict {(r,c): number}，r=0 為最上列、c=0 為最左欄（影像座標）。
    start_corner: 'LT','RT','LB','RB'；mirror=True 時整張左右翻。"""
    cpb = max(1, cols // max(1, blocks))
    from_right = start_corner.startswith("R")
    from_bottom = start_corner.endswith("B")
    if mirror: from_right = not from_right
    col_order = list(range(cols - 1, -1, -1)) if from_right else list(range(cols))
    row_order = list(range(rows - 1, -1, -1)) if from_bottom else list(range(rows))
    # 依 block 分組（欄群）
    block_ids = [c // cpb for c in range(cols)]
    blocks_in_order = []
    for c in col_order:
        b = block_ids[c]
        if b not in blocks_in_order: blocks_in_order.append(b)
    out = {}
    n = 0
    for bi, b in enumerate(blocks_in_order):
        if not block_continuous: n = 0
        bcols = [c for c in col_order if block_ids[c] == b]
        if col_first:
            for k, c in enumerate(bcols):
                ro = row_order if (not serpentine or k % 2 == 0) else row_order[::-1]
                for r in ro:
                    n += 1; out[(r, c)] = n
        else:
            for k, r in enumerate(row_order):
                co = bcols if (not serpentine or k % 2 == 0) else bcols[::-1]
                for c in co:
                    n += 1; out[(r, c)] = n
    return out

# ---------------- 自動偵測陣列 ----------------
def _runs(profile, thr, min_len):
    on = profile > thr; runs=[]; s=None
    for i,v in enumerate(on):
        if v and s is None: s=i
        if not v and s is not None:
            if i-s>=min_len: runs.append((s,i))
            s=None
    if s is not None and len(on)-s>=min_len: runs.append((s,len(on)))
    return runs
def _merge(runs, gap):
    out=[]
    for r in runs:
        if out and r[0]-out[-1][1] < gap: out[-1]=(out[-1][0], r[1])
        else: out.append(r)
    return out
def _pick(runs, n, expected_len=None):
    """取最像的 n 段：長度接近且均勻"""
    if len(runs)==n: return runs
    if len(runs)<n: return None
    # 依長度排序取前 n 大再依位置排
    runs=sorted(runs,key=lambda r:r[1]-r[0],reverse=True)[:n]
    return sorted(runs)
def detect_grid(img, rows, cols, roi=None):
    g = img if img.ndim==2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if roi is not None:
        x0,y0,x1,y1=[int(v) for v in roi]; g=g[y0:y1,x0:x1]; ox,oy=x0,y0
    else: ox,oy=0,0
    g=cv2.GaussianBlur(g,(5,5),0)
    # 背景為近黑，板體即使暗也 >~20；用低門檻抓板體而非亮標籤
    bg=np.percentile(g,5); t=max(bg+12, np.percentile(g,50)*0.5)
    b=(g>t).astype(np.float32)
    H,W=b.shape
    colp=b.sum(axis=0)/H; rowp=b.sum(axis=1)/W
    def find(profile, n, total):
        best=None
        # 由低門檻往高找：最低且剛好 n 段、長度一致者最完整
        for frac in (0.03,0.05,0.08,0.12,0.18,0.25,0.35,0.5,0.6):
            thr=profile.max()*frac
            runs=_merge(_runs(profile,thr,max(3,total//(n*8))), max(2,total//(n*80)))
            if len(runs)<n: continue
            cand=_pick(runs,n); lens=[r[1]-r[0] for r in cand]
            cv=np.std(lens)/max(1e-6,np.mean(lens))
            if len(runs)==n and cv<0.2: return cand
            if best is None or cv<best[0]: best=(cv,cand)
        return best[1] if best else None
    cs=find(colp,cols,W)
    if cs is None: return None
    # rows：只看欄範圍內
    sub=b[:,cs[0][0]:cs[-1][1]]; rowp=sub.sum(axis=1)/sub.shape[1]
    rs=find(rowp,rows,H)
    if rs is None: return None
    cs=[(a+ox,b_+ox) for a,b_ in cs]; rs=[(a+oy,b_+oy) for a,b_ in rs]
    return cs, rs

# ---------------- 幾何 ----------------
class Geometry:
    """比例（ppm_x/ppm_y）永遠來自比例尺定義；位置來自 自動偵測(grid) 或 手動對角(box)；單片框用圖面 W/H"""
    def __init__(self, recipe, ppm_x, ppm_y, box=None, grid=None):
        p = recipe["panel"]
        self.rows = int(p["rows"]); self.cols = int(p["cols"]); self.blocks = max(1, int(p["blocks"]))
        self.cpb = max(1, self.cols // self.blocks)
        self.unit_w = float(p["unit_w"]); self.unit_h = float(p["unit_h"]); self.bar = float(p["bar_mm"])
        self.ppm_x = float(ppm_x); self.ppm_y = float(ppm_y); self.ppm = (self.ppm_x + self.ppm_y) / 2
        self.grid = grid; self.box_in = box
        wpx = self.unit_w * self.ppm_x; hpx = self.unit_h * self.ppm_y
        if grid is not None:
            cs, rs = grid
            self.ccent = [(c[0] + c[1]) / 2 for c in cs]; self.rcent = [(r[0] + r[1]) / 2 for r in rs]
        else:
            x0, y0, x1, y1 = box; x0, x1 = sorted((x0, x1)); y0, y1 = sorted((y0, y1))
            # 對角兩點＝左上片左上角、右下片右下角 → 反推間距（含 Block Spacing）
            span_x = (x1 - x0) - wpx - (self.blocks - 1) * self.bar * self.ppm_x
            span_y = (y1 - y0) - hpx
            ppx = span_x / (self.cols - 1) if self.cols > 1 else 0.0
            ppy = span_y / (self.rows - 1) if self.rows > 1 else 0.0
            self.ccent = [x0 + wpx / 2 + c * ppx + (c // self.cpb) * self.bar * self.ppm_x for c in range(self.cols)]
            self.rcent = [y0 + hpx / 2 + r * ppy for r in range(self.rows)]
        self.pitch_x = float(np.mean(np.diff(self.ccent))) / self.ppm_x if self.cols > 1 else self.unit_w
        self.pitch_y = float(np.mean(np.diff(self.rcent))) / self.ppm_y if self.rows > 1 else self.unit_h
        self.x0 = self.ccent[0] - wpx / 2; self.y0 = self.rcent[0] - hpx / 2
        self.total_w_mm = (self.ccent[-1] + wpx / 2 - self.x0) / self.ppm_x; self.total_h_mm = (self.rcent[-1] + hpx / 2 - self.y0) / self.ppm_y
    def box(self):
        return [self.x0, self.y0, self.x0 + self.total_w_mm * self.ppm_x, self.y0 + self.total_h_mm * self.ppm_y]
    def unit_rect(self, r, c):
        w = self.unit_w * self.ppm_x; h = self.unit_h * self.ppm_y
        return (self.ccent[c] - w / 2, self.rcent[r] - h / 2, w, h)
    def comp_center(self, urect, xmm, ymm, coord_cfg):
        """座標(mm) → 該片內像素。coord_cfg: origin(center/lb/lt), flip_x, flip_y, rot90, off_x, off_y(mm)"""
        ox, oy, w, h = urect
        x, y = xmm + coord_cfg.get("off_x", 0), ymm + coord_cfg.get("off_y", 0)
        if coord_cfg.get("rot90"): x, y = -y, x
        if coord_cfg.get("flip_x"): x = -x
        if coord_cfg.get("flip_y"): y = -y
        origin = coord_cfg.get("origin", "center")
        if origin == "center":
            px = ox + w / 2 + x * self.ppm_x; py = oy + h / 2 - y * self.ppm_y
        elif origin == "lb":
            px = ox + x * self.ppm_x; py = oy + h - y * self.ppm_y
        else:  # lt, y 向下
            px = ox + x * self.ppm_x; py = oy + y * self.ppm_y
        return px, py

def solve_scale(measures):
    """measures: [{'dx':px,'dy':px,'mm':實際距離}] → (ppm_x, ppm_y, note)
    水平線只定 X、垂直線只定 Y；只有一個方向時另一方向假設相同（正方像素）"""
    xs = []; ys = []; diag = []
    for m in measures:
        dx, dy, mm = abs(m["dx"]), abs(m["dy"]), float(m["mm"])
        if mm <= 0: continue
        if dx >= 4 * dy: xs.append(dx / mm)
        elif dy >= 4 * dx: ys.append(dy / mm)
        else: diag.append((dx, dy, mm))
    px = np.mean(xs) if xs else None; py = np.mean(ys) if ys else None
    if diag and (px is None or py is None):
        # 斜線：用另一軸已知值解出未知軸；兩軸都未知則假設正方
        for dx, dy, mm in diag:
            if px is not None and py is None:
                rest = mm ** 2 - (dx / px) ** 2; py = dy / math.sqrt(rest) if rest > 0 else px
            elif py is not None and px is None:
                rest = mm ** 2 - (dy / py) ** 2; px = dx / math.sqrt(rest) if rest > 0 else py
            elif px is None and py is None:
                v = math.hypot(dx, dy) / mm; px = py = v
    if px is None and py is None: return None
    note = ""
    if px is None: px = py; note = "只有 Y 方向量測，X 暫用同值（假設正方像素）"
    if py is None: py = px; note = "只有 X 方向量測，Y 暫用同值（假設正方像素）"
    return float(px), float(py), note

def crop_size_mm(ref, table):
    """依位號字首查切圖尺寸(mm)"""
    m = re.match(r"([A-Za-z]+)", ref)
    pre = m.group(1).upper() if m else ""
    for k in sorted(table.keys(), key=len, reverse=True):
        if k != "*" and pre.startswith(k.upper()):
            return float(table[k])
    return float(table.get("*", 1.5))

def safe_crop(img, cx, cy, w, h):
    H, W = img.shape[:2]
    x0 = int(round(cx - w / 2)); y0 = int(round(cy - h / 2))
    x1 = x0 + int(round(w)); y1 = y0 + int(round(h))
    pad = [max(0, -x0), max(0, -y0), max(0, x1 - W), max(0, y1 - H)]
    sub = img[max(0, y0):min(H, y1), max(0, x0):min(W, x1)]
    if any(pad):
        sub = cv2.copyMakeBorder(sub, pad[1], pad[3], pad[0], pad[2], cv2.BORDER_CONSTANT, value=0)
    return sub

def to_gray(img):
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

def align_shift(golden_unit, target_unit):
    """整片粗對位（平移），回傳 (dx,dy) 使 target 需要移動的量"""
    g = to_gray(golden_unit).astype(np.float32); t = to_gray(target_unit).astype(np.float32)
    h = min(g.shape[0], t.shape[0]); w = min(g.shape[1], t.shape[1])
    g = g[:h, :w]; t = t[:h, :w]
    win = cv2.createHanningWindow((w, h), cv2.CV_32F)
    (dx, dy), resp = cv2.phaseCorrelate(g, t, win)
    if not np.isfinite(dx) or not np.isfinite(dy) or abs(dx) > w * 0.2 or abs(dy) > h * 0.2:
        return 0.0, 0.0, 0.0
    return float(dx), float(dy), float(resp)

def match_score(ref_patch, target_area):
    """在 target_area 內搜尋 ref_patch，回傳 (最高分, dx, dy)"""
    r = to_gray(ref_patch); t = to_gray(target_area)
    if t.shape[0] < r.shape[0] or t.shape[1] < r.shape[1]:
        return -1.0, 0, 0
    res = cv2.matchTemplate(t, r, cv2.TM_CCOEFF_NORMED)
    _, mx, _, loc = cv2.minMaxLoc(res)
    cx = loc[0] + r.shape[1] / 2 - t.shape[1] / 2
    cy = loc[1] + r.shape[0] / 2 - t.shape[0] / 2
    return float(mx), float(cx), float(cy)

def default_recipe(bd=""):
    return {
        "bd": bd, "build": APP_BUILD,
        "panel": {"rows": 3, "cols": 10, "blocks": 1, "bar_mm": 0.0,
                  "unit_w": 10.0, "unit_h": 40.0,
                  "start_corner": "RB", "col_first": True, "serpentine": False,
                  "mirror": False, "block_continuous": True, "skip_units": []},
        "coords": {"file": "", "unit": "um", "origin": "center", "flip_x": False, "flip_y": False,
                   "rot90": False, "off_x": 0.0, "off_y": 0.0, "rows": []},
        "crop_mm": {"C": 1.0, "R": 1.0, "L": 1.6, "U": 3.0, "Y": 2.5, "RT": 1.0, "*": 1.5},
        "compare": {"threshold": 0.6, "search_mm": 0.3},
        "compmap": {},           # Compname -> "REF1,REF2"
        "machines": {},          # 機台名 -> {"ppm":..., "box":[...], "image":...}
        "history": []
    }

# ======================================================================
#  Qt 介面
# ======================================================================
def np2pix(img):
    if img is None: return QPixmap()
    if img.ndim == 2:
        h, w = img.shape; q = QImage(img.data, w, h, w, QImage.Format_Grayscale8)
    else:
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB); h, w, _ = rgb.shape
        q = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888)
    return QPixmap.fromImage(q.copy())

def imread_any(path):
    data = np.fromfile(path, dtype=np.uint8)   # 支援中文路徑
    return cv2.imdecode(data, cv2.IMREAD_COLOR)

def imwrite_any(path, img):
    ext = os.path.splitext(path)[1] or ".png"
    ok, buf = cv2.imencode(ext, img)
    if ok: buf.tofile(path)
    return ok

class ImageView(QGraphicsView):
    """可縮放/平移、可用兩次點擊框選陣列範圍"""
    boxPicked = Signal(float, float, float, float)
    clicked = Signal(float, float)
    def __init__(self):
        super().__init__()
        self.scene_ = QGraphicsScene(self); self.setScene(self.scene_)
        self.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        self.setDragMode(QGraphicsView.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.pix_item = None; self.overlay = []
        self.pick_mode = False; self.pick_first = None; self.pick_target = "box"
        self.rubber = None; self.box_item = None; self.setMouseTracking(True)
    def _pen(self, color, width, dashed=False):
        p = QPen(QColor(color), width); p.setCosmetic(True)   # 線寬不隨縮放變細
        if dashed: p.setStyle(Qt.DashLine)
        return p
    def add_line(self, x0, y0, x1, y1, color="#ff00ff", width=2, label=None):
        it = QGraphicsLineItem(x0, y0, x1, y1); it.setPen(self._pen(color, width)); it.setZValue(8)
        self.scene_.addItem(it); self.overlay.append(it)
        if label:
            t = QGraphicsTextItem(label); t.setDefaultTextColor(QColor(color)); f = QFont(); f.setPointSize(12); f.setBold(True); t.setFont(f)
            t.setPos((x0 + x1) / 2, (y0 + y1) / 2); t.setZValue(8); self.scene_.addItem(t); self.overlay.append(t)
    def show_box(self, x0, y0, x1, y1):
        """已確定的框：實線、永遠留在畫面上直到重新框選/換圖"""
        if self.box_item is not None:
            try: self.scene_.removeItem(self.box_item)
            except Exception: pass
        self.box_item = QGraphicsRectItem(QRectF(QPointF(x0, y0), QPointF(x1, y1)).normalized())
        self.box_item.setPen(self._pen("#ff00ff", 3)); self.box_item.setZValue(8); self.scene_.addItem(self.box_item)
    def mouseMoveEvent(self, e):
        if self.pick_mode and self.pick_first is not None and self.pix_item is not None:
            p = self.mapToScene(e.position().toPoint())
            if self.pick_target == "measure":
                if self.rubber is None:
                    self.rubber = QGraphicsLineItem(); self.rubber.setPen(self._pen("#ff00ff", 3, True)); self.rubber.setZValue(9)
                    self.scene_.addItem(self.rubber)
                self.rubber.setLine(self.pick_first.x(), self.pick_first.y(), p.x(), p.y())
            else:
                r = QRectF(self.pick_first, p).normalized()
                if self.rubber is None:
                    self.rubber = QGraphicsRectItem(); self.rubber.setPen(self._pen("#ff00ff", 3, True)); self.rubber.setZValue(9)
                    self.rubber.setBrush(QBrush(QColor(255, 0, 255, 40))); self.scene_.addItem(self.rubber)
                self.rubber.setRect(r)
        super().mouseMoveEvent(e)
    def _end_rubber(self):
        if self.rubber is not None:
            try: self.scene_.removeItem(self.rubber)
            except Exception: pass
            self.rubber = None
    def set_image(self, pix):
        self.scene_.clear(); self.overlay = []; self.rubber = None; self.box_item = None
        self.pix_item = self.scene_.addPixmap(pix)
        self.setSceneRect(QRectF(pix.rect()))
        self.fitInView(self.sceneRect(), Qt.KeepAspectRatio)
    def clear_overlay(self):
        self._end_rubber()
        for it in self.overlay:
            try: self.scene_.removeItem(it)
            except Exception: pass
        self.overlay = []
    def add_rect(self, x, y, w, h, color, width=2, label=None, fontsize=14):
        it = QGraphicsRectItem(x, y, w, h); it.setPen(QPen(QColor(color), width)); it.setZValue(5)
        self.scene_.addItem(it); self.overlay.append(it)
        if label is not None:
            t = QGraphicsTextItem(str(label)); t.setDefaultTextColor(QColor(color))
            f = QFont(); f.setPointSize(fontsize); f.setBold(True); t.setFont(f)
            t.setPos(x + 2, y + 2); t.setZValue(6)
            self.scene_.addItem(t); self.overlay.append(t)
    def wheelEvent(self, e):
        f = 1.15 if e.angleDelta().y() > 0 else 1 / 1.15
        self.scale(f, f)
    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton and self.pix_item is not None:
            p = self.mapToScene(e.position().toPoint())
            if self.pick_mode:
                if self.pick_first is None:
                    self.pick_first = p
                    # 第一點畫十字
                    for dx, dy, w, h in ((-12, -1, 24, 2), (-1, -12, 2, 24)):
                        it = QGraphicsRectItem(p.x() + dx, p.y() + dy, w, h); it.setPen(self._pen("#ff00ff", 2)); it.setZValue(9)
                        self.scene_.addItem(it); self.overlay.append(it)
                else:
                    a = self.pick_first; self.pick_first = None; self.pick_mode = False
                    self.setDragMode(QGraphicsView.ScrollHandDrag); self._end_rubber()
                    if self.pick_target == "box": self.show_box(a.x(), a.y(), p.x(), p.y())
                    self.boxPicked.emit(a.x(), a.y(), p.x(), p.y())
                return
        if e.button() == Qt.RightButton and self.pick_mode:   # 右鍵取消
            self.pick_mode = False; self.pick_first = None; self._end_rubber(); self.setDragMode(QGraphicsView.ScrollHandDrag); return
            self.clicked.emit(p.x(), p.y())
        super().mousePressEvent(e)
    def start_pick(self, target="box"):
        self.pick_mode = True; self.pick_first = None; self.pick_target = target; self.setDragMode(QGraphicsView.NoDrag)

class DropLine(QLineEdit):
    dropped = Signal(str)
    def __init__(self, ph=""):
        super().__init__(); self.setAcceptDrops(True); self.setPlaceholderText(ph)
    def dragEnterEvent(self, e: QDragEnterEvent):
        if e.mimeData().hasUrls(): e.acceptProposedAction()
    def dropEvent(self, e: QDropEvent):
        for u in e.mimeData().urls():
            self.setText(u.toLocalFile()); self.dropped.emit(u.toLocalFile()); break

class Main(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("首顆自動比對 原型  " + APP_BUILD)
        self.resize(1500, 900)
        self.recipe = default_recipe()
        self.img = None; self.img_path = ""
        self.geo = None; self.numbering = {}; self.grid = None; self.box = None
        self.measures = []; self.ppm_x = None; self.ppm_y = None
        self.golden = None   # {"unit":img, "ppm":.., "refs":{ref:[imgs]}, "coords":[...]}
        self.results = []
        self.machine = socket.gethostname()
        self._build_ui()
        self.setAcceptDrops(True)

    # ---------- UI ----------
    def _build_ui(self):
        top = QWidget(); self.setCentralWidget(top)
        lay = QVBoxLayout(top)
        # 頂列：NAS / BD / 機台
        bar = QHBoxLayout()
        bar.addWidget(QLabel("公用槽根目錄"))
        self.ed_root = DropLine(r"\\NAS\AOI_Golden 或本機測試資料夾"); bar.addWidget(self.ed_root, 3)
        b = QPushButton("瀏覽"); b.clicked.connect(self.pick_root); bar.addWidget(b)
        b = QPushButton("重新整理"); b.clicked.connect(self.refresh_bd); bar.addWidget(b)
        bar.addWidget(QLabel("程式名稱")); self.cb_bd = QComboBox(); self.cb_bd.setEditable(True)
        self.cb_bd.setMinimumWidth(220); bar.addWidget(self.cb_bd)
        b = QPushButton("開啟"); b.clicked.connect(self.load_recipe); bar.addWidget(b)
        b = QPushButton("儲存 recipe"); b.clicked.connect(self.save_recipe); bar.addWidget(b)
        bar.addWidget(QLabel("機台")); self.ed_machine = QLineEdit(self.machine); self.ed_machine.setMaximumWidth(140)
        self.ed_machine.setToolTip("標準件與比對結果依機台分開存放：<根目錄>/<程式名稱>/<機台>/…\n不同機台解析度/光源不同，各自建立標準件最穩；預設為本機電腦名稱")
        bar.addWidget(self.ed_machine)
        lay.addLayout(bar)

        split = QSplitter(Qt.Horizontal); lay.addWidget(split, 1)
        self.tabs = QTabWidget(); split.addWidget(self.tabs)
        right = QWidget(); rl = QVBoxLayout(right); split.addWidget(right)
        split.setSizes([620, 880])
        self.view = ImageView(); rl.addWidget(self.view, 3)
        self.view.boxPicked.connect(self.on_box_picked)
        self.view.clicked.connect(self.on_view_clicked)
        vb = QHBoxLayout()
        self.ed_img = DropLine("拖入 AOI 大圖（png/jpg/bmp）"); vb.addWidget(self.ed_img, 3)
        self.ed_img.dropped.connect(self.load_image)
        b = QPushButton("開圖"); b.clicked.connect(self.pick_image); vb.addWidget(b)
        b = QPushButton("自動偵測陣列"); b.setToolTip("需先做比例尺定義；若先手動框過範圍會只在框內找"); b.clicked.connect(self.auto_grid); vb.addWidget(b)
        b = QPushButton("手動對角定位"); b.setToolTip("點【左上角那一片】的左上角，再點【右下角那一片】的右下角；移動滑鼠會有洋紅虛線框跟著，右鍵取消")
        b.clicked.connect(self.start_box_pick); vb.addWidget(b)
        b = QPushButton("② 畫板序"); b.clicked.connect(self.draw_units); vb.addWidget(b)
        b = QPushButton("③ 疊元件座標"); b.clicked.connect(self.draw_comps); vb.addWidget(b)
        b = QPushButton("清除"); b.clicked.connect(self.view.clear_overlay); vb.addWidget(b)
        rl.addLayout(vb)
        self.lb_status = QLabel("—"); rl.addWidget(self.lb_status)
        # 小圖對照區
        cmp = QHBoxLayout()
        self.lb_gold = QLabel("標準件小圖"); self.lb_gold.setFixedSize(220, 220); self.lb_gold.setAlignment(Qt.AlignCenter)
        self.lb_gold.setStyleSheet("border:1px solid #888")
        self.lb_tgt = QLabel("待測小圖"); self.lb_tgt.setFixedSize(220, 220); self.lb_tgt.setAlignment(Qt.AlignCenter)
        self.lb_tgt.setStyleSheet("border:1px solid #888")
        self.lb_cmpinfo = QLabel(""); self.lb_cmpinfo.setWordWrap(True)
        cmp.addWidget(self.lb_gold); cmp.addWidget(self.lb_tgt); cmp.addWidget(self.lb_cmpinfo, 1)
        rl.addLayout(cmp)

        self.tabs.addTab(self._tab_recipe(), "1 Recipe")
        self.tabs.addTab(self._tab_golden(), "2 標準件")
        self.tabs.addTab(self._tab_compare(), "3 比對")
        self.tabs.addTab(self._tab_ng(), "4 NG 清單切圖")
        self.log = QTextEdit(); self.log.setReadOnly(True); self.log.setMaximumHeight(120)
        lay.addWidget(self.log)

    def _tab_recipe(self):
        w = QWidget(); g = QGridLayout(w); r = 0
        def add(label, widget, col=0):
            nonlocal r
            g.addWidget(QLabel(label), r, col * 2); g.addWidget(widget, r, col * 2 + 1)
        p = self.recipe["panel"]
        self.sp_rows = QSpinBox(); self.sp_rows.setRange(1, 200); self.sp_rows.setValue(p["rows"])
        self.sp_cols = QSpinBox(); self.sp_cols.setRange(1, 200); self.sp_cols.setValue(p["cols"])
        add("列數 (Y)", self.sp_rows); add("欄數 (X，全部 Block 合計)", self.sp_cols, 1); r += 1
        self.sp_blocks = QSpinBox(); self.sp_blocks.setRange(1, 20); self.sp_blocks.setValue(p["blocks"])
        self.sp_bar = QDoubleSpinBox(); self.sp_bar.setRange(0, 50); self.sp_bar.setValue(p["bar_mm"]); self.sp_bar.setSuffix(" mm")
        add("Block 數", self.sp_blocks); add("Block Spacing", self.sp_bar, 1); r += 1
        self.sp_uw = QDoubleSpinBox(); self.sp_uw.setRange(0.1, 1000); self.sp_uw.setDecimals(3); self.sp_uw.setValue(p["unit_w"]); self.sp_uw.setSuffix(" mm")
        self.sp_uh = QDoubleSpinBox(); self.sp_uh.setRange(0.1, 1000); self.sp_uh.setDecimals(3); self.sp_uh.setValue(p["unit_h"]); self.sp_uh.setSuffix(" mm")
        add("單片寬 W", self.sp_uw); add("單片高 H", self.sp_uh, 1); r += 1
        self.lb_pitch = QLabel("間距（由陣列定位反推）：—"); g.addWidget(self.lb_pitch, r, 0, 1, 4); r += 1
        g.addWidget(QLabel("— 比例尺定義（每台機台做一次；先做這個才能定位陣列）—"), r, 0, 1, 4); r += 1
        h = QHBoxLayout(); h.addWidget(QLabel("實際距離"))
        self.sp_cal_mm = QDoubleSpinBox(); self.sp_cal_mm.setRange(0.01, 10000); self.sp_cal_mm.setDecimals(3); self.sp_cal_mm.setValue(40.95); self.sp_cal_mm.setSuffix(" mm"); h.addWidget(self.sp_cal_mm)
        b = QPushButton("量測：在圖上點兩點（有預覽線）"); b.clicked.connect(self.start_measure); h.addWidget(b)
        b = QPushButton("刪除選取"); b.clicked.connect(self.cal_delete); h.addWidget(b)
        b = QPushButton("驗證：量任兩點看 mm"); b.setToolTip("用目前比例尺把兩點距離換成 mm，不加入比例尺；拿去跟 DWG 量到的值比"); b.clicked.connect(self.start_verify); h.addWidget(b)
        g.addLayout(h, r, 0, 1, 4); r += 1
        self.tb_cal = QTableWidget(0, 4); self.tb_cal.setHorizontalHeaderLabels(["方向", "像素距離", "實際 mm", "um/px"])
        self.tb_cal.setMaximumHeight(110); self.tb_cal.setEditTriggers(QAbstractItemView.NoEditTriggers); self.tb_cal.setSelectionBehavior(QAbstractItemView.SelectRows)
        g.addWidget(self.tb_cal, r, 0, 1, 4); r += 1
        self.lb_cal = QLabel("尚未定義比例尺（建議量一條水平＋一條垂直，例如單片寬與單片高，或兩片同一角點的距離）"); self.lb_cal.setWordWrap(True)
        g.addWidget(self.lb_cal, r, 0, 1, 4); r += 1
        self.cb_corner = QComboBox(); self.cb_corner.addItems(["右下 RB", "左下 LB", "右上 RT", "左上 LT"])
        self.cb_dir = QComboBox(); self.cb_dir.addItems(["先直排（欄）", "先橫排（列）"])
        add("起點角落", self.cb_corner); add("走向", self.cb_dir, 1); r += 1
        self.ck_serp = QCheckBox("蛇行（下一欄從另一端回頭）"); self.ck_serp.setChecked(p["serpentine"])
        self.ck_mirror = QCheckBox("鏡像（背面）"); self.ck_mirror.setChecked(p["mirror"])
        self.ck_blockc = QCheckBox("Block 連續編號"); self.ck_blockc.setChecked(p["block_continuous"])
        h = QHBoxLayout(); h.addWidget(self.ck_serp); h.addWidget(self.ck_mirror); h.addWidget(self.ck_blockc)
        g.addLayout(h, r, 0, 1, 4); r += 1
        self.ed_skip = QLineEdit(); self.ed_skip.setPlaceholderText("略過片號，逗號分隔，例如 1,2,20")
        add("略過 unit", self.ed_skip); r += 1
        g.addWidget(QLabel("— 座標檔 —"), r, 0, 1, 4); r += 1
        self.ed_coord = DropLine("拖入座標檔（txt/csv/xlsx，自適應欄位）"); self.ed_coord.dropped.connect(self.load_coords)
        b = QPushButton("選檔"); b.clicked.connect(self.pick_coords)
        g.addWidget(self.ed_coord, r, 0, 1, 3); g.addWidget(b, r, 3); r += 1
        self.lb_coordinfo = QLabel("尚未載入"); self.lb_coordinfo.setWordWrap(True)
        g.addWidget(self.lb_coordinfo, r, 0, 1, 4); r += 1
        self.cb_unit = QComboBox(); self.cb_unit.addItems(["um", "mil", "mm"])
        self.cb_origin = QComboBox(); self.cb_origin.addItems(["中心 center", "左下 lb", "左上 lt"])
        add("座標單位", self.cb_unit); add("原點", self.cb_origin, 1); r += 1
        self.ck_fx = QCheckBox("翻轉 X"); self.ck_fy = QCheckBox("翻轉 Y"); self.ck_r90 = QCheckBox("旋轉 90°")
        h = QHBoxLayout(); h.addWidget(self.ck_fx); h.addWidget(self.ck_fy); h.addWidget(self.ck_r90)
        for c in (self.ck_fx, self.ck_fy, self.ck_r90): c.stateChanged.connect(lambda _=0: self.draw_comps(quiet=True))
        g.addLayout(h, r, 0, 1, 4); r += 1
        self.sp_ox = QDoubleSpinBox(); self.sp_ox.setRange(-1000, 1000); self.sp_ox.setDecimals(3); self.sp_ox.setSuffix(" mm")
        self.sp_oy = QDoubleSpinBox(); self.sp_oy.setRange(-1000, 1000); self.sp_oy.setDecimals(3); self.sp_oy.setSuffix(" mm")
        add("平移 X", self.sp_ox); add("平移 Y", self.sp_oy, 1); r += 1
        b = QPushButton("用單片尺寸自動估算平移（讓元件範圍置中）"); b.clicked.connect(self.auto_offset)
        g.addWidget(b, r, 0, 1, 4); r += 1
        g.addWidget(QLabel("— 切圖尺寸（依位號字首，mm）—"), r, 0, 1, 4); r += 1
        self.ed_crop = QLineEdit("C=1.0, R=1.0, L=1.6, U=3.0, Y=2.5, RT=1.0, *=1.5")
        g.addWidget(self.ed_crop, r, 0, 1, 4); r += 1
        g.setRowStretch(r, 1)
        return w

    def _tab_golden(self):
        w = QWidget(); v = QVBoxLayout(w)
        h = QHBoxLayout()
        h.addWidget(QLabel("以第幾片當標準件（首顆）"))
        self.sp_gold_unit = QSpinBox(); self.sp_gold_unit.setRange(1, 9999); self.sp_gold_unit.setValue(1); h.addWidget(self.sp_gold_unit)
        b = QPushButton("建立標準件（此機台）"); b.clicked.connect(self.build_golden); h.addWidget(b)
        b = QPushButton("載入既有標準件"); b.clicked.connect(self.load_golden); h.addWidget(b)
        v.addLayout(h)
        self.lb_goldinfo = QLabel("尚無標準件"); self.lb_goldinfo.setWordWrap(True); v.addWidget(self.lb_goldinfo)
        v.addWidget(QLabel("參考小圖（每位號：主料 + 代料數）"))
        self.tb_refs = QTableWidget(0, 3); self.tb_refs.setHorizontalHeaderLabels(["位號", "參考圖數", "檔案"])
        self.tb_refs.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        self.tb_refs.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.tb_refs.cellClicked.connect(self.show_ref)
        v.addWidget(self.tb_refs, 1)
        v.addWidget(QLabel("— 代料管理（選上方位號後操作）—"))
        self.lst_alt = QListWidget(); self.lst_alt.setViewMode(QListWidget.IconMode); self.lst_alt.setIconSize(QSize(96, 96))
        self.lst_alt.setFixedHeight(150); self.lst_alt.setResizeMode(QListWidget.Adjust); v.addWidget(self.lst_alt)
        h = QHBoxLayout()
        h.addWidget(QLabel("料號")); self.ed_partno = QLineEdit(); self.ed_partno.setPlaceholderText("加入代料必填"); h.addWidget(self.ed_partno, 1)
        v.addLayout(h)
        h = QHBoxLayout()
        b = QPushButton("從目前大圖加入代料（取指定片號的該位號）"); b.clicked.connect(self.alt_from_image); h.addWidget(b)
        b = QPushButton("從圖檔加入代料"); b.clicked.connect(self.alt_from_file); h.addWidget(b)
        b = QPushButton("刪除選取參考圖"); b.clicked.connect(self.alt_delete); h.addWidget(b)
        v.addLayout(h)
        h = QHBoxLayout(); h.addWidget(QLabel("取自第幾片")); self.sp_alt_unit = QSpinBox(); self.sp_alt_unit.setRange(1, 9999); h.addWidget(self.sp_alt_unit); h.addStretch(1)
        v.addLayout(h)
        return w

    # ---------- 代料 ----------
    def ref_dir(self, ref):
        d = os.path.join(self.mach_dir("golden"), "refs", ref); os.makedirs(d, exist_ok=True); return d
    def ref_meta(self, ref):
        p = os.path.join(self.ref_dir(ref), "meta.json")
        return json.load(open(p, encoding="utf-8")) if os.path.isfile(p) else {}
    def ref_meta_save(self, ref, meta):
        json.dump(meta, open(os.path.join(self.ref_dir(ref), "meta.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    def cur_ref(self):
        it = self.tb_refs.item(self.tb_refs.currentRow(), 0)
        return it.text() if it else None
    def fill_alts(self, ref):
        self.lst_alt.clear()
        if not self.golden or not ref: return
        d = self.ref_dir(ref); meta = self.ref_meta(ref)
        for f in sorted(os.listdir(d)):
            if not f.lower().endswith(".png"): continue
            im = imread_any(os.path.join(d, f))
            if im is None: continue
            m = meta.get(f, {})
            label = "主料" if f == "main.png" else "代料 %s" % m.get("part_no", "?")
            it = QListWidgetItem(QIcon(np2pix(im).scaled(96, 96, Qt.KeepAspectRatio)), label)
            it.setData(Qt.UserRole, f); it.setToolTip("%s\n%s %s\n來源 %s" % (f, m.get("t", ""), m.get("by", ""), m.get("src", "")))
            self.lst_alt.addItem(it)
    def _reload_ref(self, ref):
        d = self.ref_dir(ref); imgs = []
        for f in sorted(os.listdir(d)):
            if f.lower().endswith(".png"):
                im = imread_any(os.path.join(d, f))
                if im is not None: imgs.append(im)
        self.golden["refs"][ref] = imgs; self.fill_refs(); self.fill_alts(ref)
        for r in range(self.tb_refs.rowCount()):
            if self.tb_refs.item(r, 0).text() == ref: self.tb_refs.selectRow(r)
    def add_alt(self, ref, patch, part_no, src):
        if not part_no.strip():
            QMessageBox.warning(self, "料號", "加入代料必須填料號，才能日後回溯"); return False
        fn = "alt_%s.png" % time.strftime("%Y%m%d%H%M%S%f")[:-3]
        imwrite_any(os.path.join(self.ref_dir(ref), fn), patch)
        meta = self.ref_meta(ref); meta[fn] = {"part_no": part_no.strip(), "by": self.ed_machine.text(), "t": time.strftime("%Y-%m-%d %H:%M:%S"), "src": src}
        self.ref_meta_save(ref, meta)
        self.recipe["history"].append({"t": meta[fn]["t"], "by": self.ed_machine.text(), "action": "add alt", "ref": ref, "part_no": part_no.strip(), "file": fn, "src": src})
        self._reload_ref(ref); self.logmsg("代料已加入：%s 料號 %s（%s）" % (ref, part_no, fn)); return True
    def alt_from_image(self):
        ref = self.cur_ref()
        if not ref or not self.golden: QMessageBox.warning(self, "代料", "先載入標準件並選一個位號"); return
        if not self.ensure_geo(): return
        urect = self.unit_rect_by_no(self.sp_alt_unit.value())
        if urect is None: QMessageBox.warning(self, "片號", "沒有這片"); return
        for r, cx, cy, s in self.comp_px_list(urect):
            if r == ref:
                sx, sy = self.scale_xy()
                patch = self.to_golden_res(safe_crop(self.img, cx, cy, s / sx * ((sx + sy) / 2), s / sy * ((sx + sy) / 2)))
                self.add_alt(ref, patch, self.ed_partno.text(), "%s 第%d片" % (os.path.basename(self.img_path), self.sp_alt_unit.value())); return
        QMessageBox.warning(self, "代料", "座標檔裡沒有 " + ref)
    def alt_from_file(self):
        ref = self.cur_ref()
        if not ref or not self.golden: QMessageBox.warning(self, "代料", "先載入標準件並選一個位號"); return
        p, _ = QFileDialog.getOpenFileName(self, "代料小圖", "", "影像 (*.png *.jpg *.bmp)")
        if not p: return
        im = imread_any(p)
        if im is None: return
        g = self.golden["refs"].get(ref, [None])[0]
        if g is not None and im.shape[:2] != g.shape[:2]:
            im = cv2.resize(im, (g.shape[1], g.shape[0]))
        self.add_alt(ref, im, self.ed_partno.text(), os.path.basename(p))
    def alt_delete(self):
        ref = self.cur_ref(); it = self.lst_alt.currentItem()
        if not ref or not it: return
        f = it.data(Qt.UserRole)
        if f == "main.png": QMessageBox.warning(self, "刪除", "主料不能刪；要換主料請重建標準件"); return
        if QMessageBox.question(self, "刪除", "刪除 %s 的 %s？" % (ref, it.text())) != QMessageBox.Yes: return
        try: os.remove(os.path.join(self.ref_dir(ref), f))
        except Exception as e: QMessageBox.critical(self, "刪除", str(e)); return
        meta = self.ref_meta(ref); meta.pop(f, None); self.ref_meta_save(ref, meta)
        self.recipe["history"].append({"t": time.strftime("%Y-%m-%d %H:%M:%S"), "by": self.ed_machine.text(), "action": "delete alt", "ref": ref, "file": f})
        self._reload_ref(ref); self.logmsg("已刪除 %s / %s" % (ref, f))

    def _tab_compare(self):
        w = QWidget(); v = QVBoxLayout(w)
        h = QHBoxLayout()
        h.addWidget(QLabel("門檻（相似度 0~1）"))
        self.sp_thr = QDoubleSpinBox(); self.sp_thr.setRange(0, 1); self.sp_thr.setSingleStep(0.05); self.sp_thr.setValue(0.6); h.addWidget(self.sp_thr)
        h.addWidget(QLabel("搜尋範圍"))
        self.sp_search = QDoubleSpinBox(); self.sp_search.setRange(0, 5); self.sp_search.setDecimals(2); self.sp_search.setValue(0.3); self.sp_search.setSuffix(" mm"); h.addWidget(self.sp_search)
        b = QPushButton("開始比對（整張大圖）"); b.clicked.connect(self.run_compare); h.addWidget(b)
        self.ck_only_ng = QCheckBox("只列異常"); self.ck_only_ng.setChecked(True); self.ck_only_ng.stateChanged.connect(self.fill_results); h.addWidget(self.ck_only_ng)
        v.addLayout(h)
        self.pb = QProgressBar(); v.addWidget(self.pb)
        self.lb_cmpsum = QLabel("—"); v.addWidget(self.lb_cmpsum)
        self.tb_res = QTableWidget(0, 6); self.tb_res.setHorizontalHeaderLabels(["片", "位號", "相似度", "偏移(px)", "判定", "覆判"])
        self.tb_res.setSelectionBehavior(QAbstractItemView.SelectRows); self.tb_res.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.tb_res.cellClicked.connect(self.show_result)
        self.tb_res.setContextMenuPolicy(Qt.CustomContextMenu); self.tb_res.customContextMenuRequested.connect(self.res_menu)
        v.addWidget(self.tb_res, 1)
        h = QHBoxLayout()
        b = QPushButton("覆判 OK"); b.clicked.connect(lambda: self.override("OK")); h.addWidget(b)
        b = QPushButton("覆判 OK 並加入參考（代料/學習）"); b.clicked.connect(lambda: self.override("OK+REF")); h.addWidget(b)
        b = QPushButton("覆判 NG"); b.clicked.connect(lambda: self.override("NG")); h.addWidget(b)
        b = QPushButton("匯出結果到 NAS"); b.clicked.connect(self.export_results); h.addWidget(b)
        v.addLayout(h)
        return w

    def _tab_ng(self):
        w = QWidget(); v = QVBoxLayout(w)
        h = QHBoxLayout()
        self.ed_ng = DropLine("拖入 NG 清單（csv/txt/xlsx）"); self.ed_ng.dropped.connect(self.load_ng); h.addWidget(self.ed_ng, 1)
        b = QPushButton("選檔"); b.clicked.connect(self.pick_ng); h.addWidget(b)
        v.addLayout(h)
        self.lb_nginfo = QLabel("—"); self.lb_nginfo.setWordWrap(True); v.addWidget(self.lb_nginfo)
        h = QHBoxLayout()
        h.addWidget(QLabel("片號欄")); self.cb_ng_unit = QComboBox(); h.addWidget(self.cb_ng_unit)
        h.addWidget(QLabel("元件名欄")); self.cb_ng_comp = QComboBox(); h.addWidget(self.cb_ng_comp)
        h.addWidget(QLabel("條號欄")); self.cb_ng_bar = QComboBox(); h.addWidget(self.cb_ng_bar)
        v.addLayout(h)
        v.addWidget(QLabel("Compname → REFDES 對照表（可手動編輯；一對多用逗號）"))
        self.tb_map = QTableWidget(0, 2); self.tb_map.setHorizontalHeaderLabels(["Compname", "REFDES"])
        self.tb_map.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        v.addWidget(self.tb_map, 1)
        h = QHBoxLayout()
        b = QPushButton("新增一列"); b.clicked.connect(lambda: self.tb_map.insertRow(self.tb_map.rowCount())); h.addWidget(b)
        b = QPushButton("刪除選取列"); b.clicked.connect(lambda: self.tb_map.removeRow(self.tb_map.currentRow())); h.addWidget(b)
        b = QPushButton("自動建議"); b.clicked.connect(self.auto_map); h.addWidget(b)
        b = QPushButton("存入 recipe"); b.clicked.connect(self.map_to_recipe); h.addWidget(b)
        b = QPushButton("另存 CSV"); b.clicked.connect(self.map_export); h.addWidget(b)
        b = QPushButton("匯入 CSV"); b.clicked.connect(self.map_import); h.addWidget(b)
        v.addLayout(h)
        b = QPushButton("依 NG 清單切圖（輸出總覽圖 + 小圖到 results）"); b.clicked.connect(self.ng_crop); v.addWidget(b)
        return w

    # ---------- 共用 ----------
    def logmsg(self, s):
        self.log.append(time.strftime("%H:%M:%S ") + s)
    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls(): e.acceptProposedAction()
    def dropEvent(self, e):
        for u in e.mimeData().urls():
            p = u.toLocalFile(); ext = os.path.splitext(p)[1].lower()
            if ext in (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"): self.ed_img.setText(p); self.load_image(p)
            elif ext in (".txt", ".csv", ".xlsx", ".xls"):
                if self.tabs.currentIndex() == 3: self.ed_ng.setText(p); self.load_ng(p)
                else: self.ed_coord.setText(p); self.load_coords(p)
            elif os.path.isdir(p): self.ed_root.setText(p); self.refresh_bd()
    def root(self): return self.ed_root.text().strip()
    def bd(self): return self.cb_bd.currentText().strip()
    def bd_dir(self):
        if not self.root() or not self.bd(): return ""
        d = os.path.join(self.root(), self.bd()); os.makedirs(d, exist_ok=True); return d
    def mach_dir(self, sub=""):
        d = os.path.join(self.bd_dir(), self.ed_machine.text().strip() or "machine", sub)
        os.makedirs(d, exist_ok=True); return d

    def pick_root(self):
        d = QFileDialog.getExistingDirectory(self, "選公用槽根目錄")
        if d: self.ed_root.setText(d); self.refresh_bd()
    def refresh_bd(self):
        cur = self.bd(); self.cb_bd.clear()
        if os.path.isdir(self.root()):
            for n in sorted(os.listdir(self.root())):
                if os.path.isfile(os.path.join(self.root(), n, "recipe.json")): self.cb_bd.addItem(n)
        self.cb_bd.setEditText(cur)
        self.logmsg("程式清單：%d 個" % self.cb_bd.count())

    # ---------- recipe ----------
    def ui_to_recipe(self):
        p = self.recipe["panel"]
        p.update(rows=self.sp_rows.value(), cols=self.sp_cols.value(), blocks=self.sp_blocks.value(), bar_mm=self.sp_bar.value(),
                 unit_w=self.sp_uw.value(), unit_h=self.sp_uh.value(),
                 start_corner=self.cb_corner.currentText().split()[-1], col_first=self.cb_dir.currentIndex() == 0,
                 serpentine=self.ck_serp.isChecked(), mirror=self.ck_mirror.isChecked(), block_continuous=self.ck_blockc.isChecked(),
                 skip_units=[int(x) for x in re.findall(r"\d+", self.ed_skip.text())])
        c = self.recipe["coords"]
        c.update(unit=self.cb_unit.currentText(), origin=self.cb_origin.currentText().split()[-1],
                 flip_x=self.ck_fx.isChecked(), flip_y=self.ck_fy.isChecked(), rot90=self.ck_r90.isChecked(),
                 off_x=self.sp_ox.value(), off_y=self.sp_oy.value())
        tbl = {}
        for part in self.ed_crop.text().split(","):
            if "=" in part:
                k, v = part.split("=", 1)
                try: tbl[k.strip()] = float(v)
                except Exception: pass
        if tbl: self.recipe["crop_mm"] = tbl
        self.recipe["compare"] = {"threshold": self.sp_thr.value(), "search_mm": self.sp_search.value()}
        self.recipe["bd"] = self.bd()
        return self.recipe
    def recipe_to_ui(self):
        p = self.recipe["panel"]
        self.sp_rows.setValue(p["rows"]); self.sp_cols.setValue(p["cols"]); self.sp_blocks.setValue(p["blocks"]); self.sp_bar.setValue(p["bar_mm"])
        self.sp_uw.setValue(p["unit_w"]); self.sp_uh.setValue(p["unit_h"])
        idx = {"RB": 0, "LB": 1, "RT": 2, "LT": 3}.get(p["start_corner"], 0); self.cb_corner.setCurrentIndex(idx)
        self.cb_dir.setCurrentIndex(0 if p["col_first"] else 1)
        self.ck_serp.setChecked(p["serpentine"]); self.ck_mirror.setChecked(p["mirror"]); self.ck_blockc.setChecked(p["block_continuous"])
        self.ed_skip.setText(",".join(str(x) for x in p.get("skip_units", [])))
        c = self.recipe["coords"]
        self.cb_unit.setCurrentText(c["unit"]); self.cb_origin.setCurrentIndex({"center": 0, "lb": 1, "lt": 2}.get(c["origin"], 0))
        self.ck_fx.setChecked(c["flip_x"]); self.ck_fy.setChecked(c["flip_y"]); self.ck_r90.setChecked(c["rot90"])
        self.sp_ox.setValue(c["off_x"]); self.sp_oy.setValue(c["off_y"])
        self.ed_coord.setText(c.get("file", ""))
        self.lb_coordinfo.setText("座標 %d 顆（來自 recipe）" % len(c.get("rows", [])))
        self.ed_crop.setText(", ".join("%s=%g" % (k, v) for k, v in self.recipe["crop_mm"].items()))
        cp = self.recipe.get("compare", {}); self.sp_thr.setValue(cp.get("threshold", 0.6)); self.sp_search.setValue(cp.get("search_mm", 0.3))
        self.tb_map.setRowCount(0)
        for k, v in self.recipe.get("compmap", {}).items(): self._map_add(k, v)
    def save_recipe(self):
        if not self.bd_dir(): QMessageBox.warning(self, "缺資料", "請先填公用槽根目錄與程式名稱"); return
        self.ui_to_recipe(); self.map_to_recipe(quiet=True)
        m = self.ed_machine.text().strip()
        if self.geo is not None:
            self.recipe.setdefault("machines", {})[m] = {"box": self.box, "grid": self.grid, "ppm": self.geo.ppm,
                                                         "measures": self.measures, "ppm_x": self.ppm_x, "ppm_y": self.ppm_y,
                                                         "image": os.path.basename(self.img_path)}
        self.recipe["history"].append({"t": time.strftime("%Y-%m-%d %H:%M:%S"), "by": m, "action": "save recipe"})
        path = os.path.join(self.bd_dir(), "recipe.json")
        lock = path + ".lock"
        if os.path.exists(lock) and time.time() - os.path.getmtime(lock) < 300:
            QMessageBox.warning(self, "鎖定中", "有人正在編輯此 recipe（%s）" % open(lock).read()); return
        open(lock, "w").write(m)
        try:
            json.dump(self.recipe, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        finally:
            try: os.remove(lock)
            except Exception: pass
        self.logmsg("recipe 已存：" + path); self.refresh_bd()
    def load_recipe(self):
        path = os.path.join(self.root(), self.bd(), "recipe.json")
        if not os.path.isfile(path): QMessageBox.warning(self, "找不到", path); return
        self.recipe = default_recipe(); self.recipe.update(json.load(open(path, encoding="utf-8")))
        self.recipe_to_ui(); self.logmsg("已開啟 recipe：" + path)
        mach = self.recipe.get("machines", {}).get(self.ed_machine.text().strip())
        if mach and self.img is not None: self.apply_machine(mach)
    def apply_machine(self, mach):
        if mach.get("measures"):
            self.measures = list(mach["measures"]); self.cal_refresh(); self.logmsg("已套用此機台的比例尺定義")
        if mach.get("grid"):
            self.grid = (mach["grid"][0], mach["grid"][1]); self.box = mach.get("box"); self.rebuild_geo(); self.draw_units()
            self.logmsg("已套用此機台先前偵測的陣列（若換了掃描範圍請重新偵測）")
        elif mach.get("box"):
            self.box = tuple(mach["box"]); self.rebuild_geo(); self.draw_units(); self.logmsg("已套用此機台先前的手動對角定位")

    # ---------- 座標檔 ----------
    def pick_coords(self):
        p, _ = QFileDialog.getOpenFileName(self, "座標檔", "", "座標 (*.txt *.csv *.xlsx *.xls);;所有 (*)")
        if p: self.ed_coord.setText(p); self.load_coords(p)
    def load_coords(self, path):
        try: rows, info = parse_coords(path)
        except Exception as e: QMessageBox.critical(self, "座標檔", str(e)); return
        self.recipe["coords"]["rows"] = rows; self.recipe["coords"]["file"] = path
        self.cb_unit.setCurrentText(info["unit_guess"])
        self.lb_coordinfo.setText("讀到 %d 顆｜欄位對應：%s｜推測單位 %s｜X 跨 %.1f、Y 跨 %.1f（%s）" % (
            info["count"], "、".join("%s→%s" % (k, v) for k, v in info["roles"].items()), info["unit_guess"],
            info["span_x"], info["span_y"], info["unit_guess"]))
        self.logmsg("座標檔載入：%s（%d 顆）" % (os.path.basename(path), info["count"]))
        # 若單片尺寸還是預設，用座標範圍估一個
        k = UNIT_TO_MM[info["unit_guess"]]
        est_w = info["span_x"] * k + 1.0; est_h = info["span_y"] * k + 1.0
        self.logmsg("依元件分布估算單片約 %.2f × %.2f mm（含 0.5mm 邊）— 若沒有實際尺寸可先用此值" % (est_w, est_h))
    def auto_offset(self):
        rows = self.recipe["coords"]["rows"]
        if not rows: return
        k = UNIT_TO_MM[self.cb_unit.currentText()]
        xs = [r["x"] * k for r in rows]; ys = [r["y"] * k for r in rows]
        cx = (max(xs) + min(xs)) / 2; cy = (max(ys) + min(ys)) / 2
        if self.cb_origin.currentIndex() == 0:
            self.sp_ox.setValue(-cx); self.sp_oy.setValue(-cy)
        else:
            self.sp_ox.setValue(self.sp_uw.value() / 2 - cx); self.sp_oy.setValue(self.sp_uh.value() / 2 - cy)
        self.draw_comps(quiet=True)

    # ---------- 影像 / 幾何 ----------
    def pick_image(self):
        p, _ = QFileDialog.getOpenFileName(self, "AOI 大圖", "", "影像 (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)")
        if p: self.ed_img.setText(p); self.load_image(p)
    def load_image(self, path):
        img = imread_any(path)
        if img is None: QMessageBox.critical(self, "影像", "讀不到：" + path); return
        self.img = img; self.img_path = path
        self.view.set_image(np2pix(img)); self.geo = None; self.grid = None; self.box = None
        self.measures = []; self.cal_refresh()
        self.lb_status.setText("影像 %d × %d px｜① 比例尺定義 → ② 自動偵測陣列 或 手動對角定位 → ③ 疊元件座標" % (img.shape[1], img.shape[0]))
        self.logmsg("影像載入：" + os.path.basename(path))
        mach = self.recipe.get("machines", {}).get(self.ed_machine.text().strip())
        if mach: self.apply_machine(mach)
    def start_box_pick(self):
        if self.img is None: QMessageBox.warning(self, "缺影像", "先載入大圖"); return
        if self.ppm_x is None: QMessageBox.warning(self, "缺比例尺", "先在 Recipe 分頁做「比例尺定義」"); return
        self.lb_status.setText("陣列對角：第 1 點＝【左上角那一片】的左上角；第 2 點＝【右下角那一片】的右下角。滾輪放大再點，右鍵取消")
        self.view.start_pick("box")
    def start_measure(self):
        if self.img is None: QMessageBox.warning(self, "缺影像", "先載入大圖"); return
        self.lb_status.setText("比例尺：點兩個實際距離＝%.3f mm 的點（水平或垂直最好；例如單片左緣→右緣、或相鄰兩片同一角點）。右鍵取消" % self.sp_cal_mm.value())
        self.view.start_pick("measure")
    def start_verify(self):
        if self.img is None or self.ppm_x is None: QMessageBox.warning(self, "驗證", "先載圖並定義比例尺"); return
        self.lb_status.setText("驗證：點任兩點，會用目前比例尺算出 mm（不會加入比例尺）"); self.view.start_pick("verify")
    def cal_refresh(self):
        self.tb_cal.setRowCount(0)
        for m in self.measures:
            d = "X 水平" if abs(m["dx"]) >= 4 * abs(m["dy"]) else ("Y 垂直" if abs(m["dy"]) >= 4 * abs(m["dx"]) else "斜線")
            px = math.hypot(m["dx"], m["dy"]); r = self.tb_cal.rowCount(); self.tb_cal.insertRow(r)
            vals = [d, "%.1f" % px, "%.3f" % m["mm"], "%.2f" % (m["mm"] * 1000 / px)]
            if px < 150: vals[1] += " ⚠短"
            for c, v in enumerate(vals):
                it = QTableWidgetItem(v)
                if px < 150: it.setForeground(QBrush(QColor("#ff3030")))
                self.tb_cal.setItem(r, c, it)
        res = solve_scale(self.measures)
        if res is None:
            self.ppm_x = self.ppm_y = None; self.lb_cal.setText("尚未定義比例尺"); return
        self.ppm_x, self.ppm_y, note = res
        txt = "比例尺：X %.3f um/px、Y %.3f um/px（像素長寬比 %.3f）%s" % (1000 / self.ppm_x, 1000 / self.ppm_y, self.ppm_x / self.ppm_y, ("｜" + note) if note else "")
        # 各筆與結果的偏差（抓點錯的那筆）
        bad = []
        for m in self.measures:
            dx, dy = abs(m["dx"]), abs(m["dy"]); mm_calc = math.hypot(dx / self.ppm_x, dy / self.ppm_y)
            if abs(mm_calc - m["mm"]) / m["mm"] > 0.05: bad.append("%.3f→算得%.3f" % (m["mm"], mm_calc))
        if bad: txt += "｜⚠ 有量測彼此矛盾：" + "、".join(bad) + "（刪掉點錯的那筆）"
        short = sum(1 for m in self.measures if math.hypot(m["dx"], m["dy"]) < 150)
        if short: txt += "｜⚠ %d 筆線太短（<150 px），1 px 誤差就 >0.7%%，請量 ≥10 mm 的距離" % short
        self.lb_cal.setText(txt)
        if self.geo is not None: self.rebuild_geo(); self.draw_units()
    def cal_delete(self):
        r = self.tb_cal.currentRow()
        if 0 <= r < len(self.measures): self.measures.pop(r); self.cal_refresh()
    def on_box_picked(self, x0, y0, x1, y1):
        if self.view.pick_target == "verify":
            dx, dy = x1 - x0, y1 - y0; mm = math.hypot(dx / self.ppm_x, dy / self.ppm_y)
            self.view.add_line(x0, y0, x1, y1, "#00ff80", 2, "%.3f mm" % mm)
            msg = "驗證：%.1f px → %.3f mm（X 分量 %.3f、Y 分量 %.3f mm）。跟 DWG 量的值比，差多少比例尺就差多少" % (math.hypot(dx, dy), mm, abs(dx) / self.ppm_x, abs(dy) / self.ppm_y)
            self.lb_status.setText(msg); self.logmsg(msg); return
        if self.view.pick_target == "measure":
            if math.hypot(x1 - x0, y1 - y0) < 2: return
            self.measures.append({"dx": x1 - x0, "dy": y1 - y0, "mm": self.sp_cal_mm.value(), "x0": x0, "y0": y0, "x1": x1, "y1": y1})
            self.view.add_line(x0, y0, x1, y1, "#ff00ff", 2, "%.3f mm" % self.sp_cal_mm.value())
            self.cal_refresh(); self.logmsg("比例尺量測：%.1f px = %.3f mm" % (math.hypot(x1 - x0, y1 - y0), self.sp_cal_mm.value()))
            self.lb_status.setText(self.lb_cal.text()); return
        self.ui_to_recipe()
        self.box = (x0, y0, x1, y1); self.grid = None
        self.rebuild_geo()
        if self.geo is None: return
        self.lb_pitch.setText("間距（由陣列定位反推）：X %.3f / Y %.3f mm" % (self.geo.pitch_x, self.geo.pitch_y))
        self.lb_status.setText("手動對角定位：反推間距 X %.3f / Y %.3f mm｜單片框 %.2f×%.2f mm" % (self.geo.pitch_x, self.geo.pitch_y, self.geo.unit_w, self.geo.unit_h))
        self.logmsg(self.lb_status.text()); self.draw_units()
    def ensure_geo(self):
        if self.img is None: QMessageBox.warning(self, "缺影像", "先載入大圖"); return False
        if self.ppm_x is None: QMessageBox.warning(self, "缺比例尺", "先在 Recipe 分頁做「比例尺定義」"); return False
        if self.grid is None and self.box is None: QMessageBox.warning(self, "缺定位", "先按「自動偵測陣列」或「手動對角定位」"); return False
        self.rebuild_geo()
        p = self.recipe["panel"]
        self.numbering = unit_numbering(p["rows"], p["cols"], p["blocks"], p["start_corner"], p["col_first"],
                                        p["serpentine"], p["mirror"], p["block_continuous"])
        return True
    def rebuild_geo(self):
        self.ui_to_recipe()
        if self.ppm_x is None: self.geo = None; return
        try:
            if self.grid is not None: self.geo = Geometry(self.recipe, self.ppm_x, self.ppm_y, grid=self.grid)
            elif self.box is not None: self.geo = Geometry(self.recipe, self.ppm_x, self.ppm_y, box=self.box)
        except Exception as e:
            self.geo = None; QMessageBox.critical(self, "幾何", str(e))
    def auto_grid(self):
        if self.img is None: QMessageBox.warning(self, "缺影像", "先載入大圖"); return
        if self.ppm_x is None: QMessageBox.warning(self, "缺比例尺", "先在 Recipe 分頁做「比例尺定義」"); return
        self.ui_to_recipe(); p = self.recipe["panel"]
        res = detect_grid(self.img, p["rows"], p["cols"], self.box)
        if res is None and self.box is not None: res = detect_grid(self.img, p["rows"], p["cols"], None)
        if res is None:
            QMessageBox.warning(self, "自動偵測", "找不到 %d 列 × %d 欄，請確認列數/欄數，或改用手動對角定位" % (p["rows"], p["cols"])); return
        self.grid = res; self.rebuild_geo()
        if self.geo is None: return
        ws = [c[1] - c[0] for c in res[0]]; hs = [r[1] - r[0] for r in res[1]]
        self.lb_pitch.setText("間距（由陣列定位反推）：X %.3f / Y %.3f mm" % (self.geo.pitch_x, self.geo.pitch_y))
        msg = "自動偵測 %d 欄 × %d 列：反推間距 X %.3f / Y %.3f mm；亮區約 %.2f×%.2f mm（圖面單片 %.2f×%.2f）" % (
            p["cols"], p["rows"], self.geo.pitch_x, self.geo.pitch_y, np.mean(ws) / self.ppm_x, np.mean(hs) / self.ppm_y, p["unit_w"], p["unit_h"])
        self.lb_status.setText(msg); self.logmsg(msg); self.draw_units()
    def unit_rect_by_no(self, n):
        for rc, num in self.numbering.items():
            if num == n: return self.geo.unit_rect(*rc)
        return None
    def draw_units(self):
        if not self.ensure_geo(): return
        self.view.clear_overlay()
        skip = set(self.recipe["panel"]["skip_units"])
        x, y, w, h = self.geo.unit_rect(0, 0)
        fs = int(max(6, min(w * 0.35, h * 0.15, 48)))
        for (r, c), n in self.numbering.items():
            x, y, w, h = self.geo.unit_rect(r, c)
            self.view.add_rect(x, y, w, h, "#888888" if n in skip else "#00d0ff", 1, n, fs)
        self.logmsg("板序已畫：%d 片" % len(self.numbering))
    def comp_px_list(self, urect):
        """回傳 [(ref, cx, cy, size_px)]"""
        c = self.recipe["coords"]; k = UNIT_TO_MM[c["unit"]]
        out = []
        for r in c["rows"]:
            cx, cy = self.geo.comp_center(urect, r["x"] * k, r["y"] * k, c)
            s = crop_size_mm(r["ref"], self.recipe["crop_mm"]) * self.geo.ppm
            out.append((r["ref"], cx, cy, s))
        return out
    def draw_comps(self, quiet=False):
        if self.geo is None or self.img is None:
            if not quiet: QMessageBox.warning(self, "缺資料", "先載入大圖並按 ① 框選陣列範圍")
            return
        if not self.ensure_geo(): return
        rows = self.recipe["coords"]["rows"]
        if not rows:
            if not quiet: QMessageBox.warning(self, "缺座標", "先載入座標檔")
            return
        c = self.recipe["coords"]; k = UNIT_TO_MM[c["unit"]]
        xs = [r["x"] * k for r in rows]; ys = [r["y"] * k for r in rows]
        span_x = max(xs) - min(xs); span_y = max(ys) - min(ys)
        p = self.recipe["panel"]
        # 座標檔長邊與單片長邊方向不同 → 建議旋轉 90°
        if not quiet or True:
            coord_landscape = span_x > span_y; unit_landscape = p["unit_w"] > p["unit_h"]
            if coord_landscape != unit_landscape and not self.ck_r90.isChecked():
                self.ck_r90.blockSignals(True); self.ck_r90.setChecked(True); self.ck_r90.blockSignals(False)
                self.ui_to_recipe()
                self.logmsg("座標檔範圍 %.1f×%.1f mm 與單片 %.1f×%.1f mm 方向相反，已自動勾「旋轉 90°」" % (span_x, span_y, p["unit_w"], p["unit_h"]))
        self.view.clear_overlay()
        n0 = self.sp_gold_unit.value()
        urect = self.unit_rect_by_no(n0) or self.geo.unit_rect(0, 0)
        x, y, w, h = urect; self.view.add_rect(x, y, w, h, "#ff00ff", 3, n0, 12)
        outside = 0
        for ref, cx, cy, s in self.comp_px_list(urect):
            if not (x <= cx <= x + w and y <= cy <= y + h): outside += 1
            s2 = max(s, 6)
            self.view.add_rect(cx - s2 / 2, cy - s2 / 2, s2, s2, "#ff00ff", 2)
            self.view.add_rect(cx - 2, cy - 2, 4, 4, "#ff0000", 2)
        self.view.fitInView(QRectF(x - w * 0.3, y - h * 0.3, w * 1.6, h * 1.6), Qt.KeepAspectRatio)
        msg = "第 %d 片疊上 %d 顆；落在單片外 %d 顆" % (n0, len(rows), outside)
        if outside > len(rows) * 0.3:
            msg += " → 方向或原點不對，試 翻轉X/翻轉Y/旋轉90°，或按「自動估算平移」"
        elif outside == 0:
            msg += " → 全部在片內，看黃框是否套住元件；偏了就微調平移"
        self.lb_status.setText(msg); self.logmsg(msg)
    def on_view_clicked(self, x, y):
        if self.geo is None: return
        for rc, n in self.numbering.items():
            ux, uy, uw, uh = self.geo.unit_rect(*rc)
            if ux <= x <= ux + uw and uy <= y <= uy + uh:
                self.lb_status.setText("點到第 %d 片（列 %d 欄 %d）" % (n, rc[0] + 1, rc[1] + 1)); return

    # ---------- 標準件 ----------
    def build_golden(self):
        if not self.ensure_geo(): return
        if not self.recipe["coords"]["rows"]: QMessageBox.warning(self, "缺座標", "先載入座標檔"); return
        n = self.sp_gold_unit.value(); urect = self.unit_rect_by_no(n)
        if urect is None: QMessageBox.warning(self, "片號", "沒有第 %d 片" % n); return
        gdir = self.mach_dir("golden"); rdir = os.path.join(gdir, "refs")
        if os.path.isdir(rdir): shutil.rmtree(rdir)
        os.makedirs(rdir)
        x, y, w, h = urect
        unit_img = safe_crop(self.img, x + w / 2, y + h / 2, w, h)
        imwrite_any(os.path.join(gdir, "unit.png"), unit_img)
        refs = {}
        for ref, cx, cy, s in self.comp_px_list(urect):
            patch = safe_crop(self.img, cx, cy, s, s)
            d = os.path.join(rdir, ref); os.makedirs(d, exist_ok=True)
            imwrite_any(os.path.join(d, "main.png"), patch); refs[ref] = [patch]
        meta = {"unit": n, "ppm": self.geo.ppm, "ppm_x": self.geo.ppm_x, "ppm_y": self.geo.ppm_y, "image": os.path.basename(self.img_path), "build": APP_BUILD,
                "t": time.strftime("%Y-%m-%d %H:%M:%S"), "unit_px": [w, h], "coords_file": self.recipe["coords"]["file"]}
        json.dump(meta, open(os.path.join(gdir, "golden.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        self.golden = {"unit": unit_img, "ppm": self.geo.ppm, "ppm_x": self.geo.ppm_x, "ppm_y": self.geo.ppm_y, "refs": refs, "meta": meta,
                       "comp_local": [(ref, cx - x, cy - y, s) for ref, cx, cy, s in self.comp_px_list(urect)]}
        self.lb_goldinfo.setText("標準件＝第 %d 片，%d 顆參考圖，%.1f um/px，存於 %s" % (n, len(refs), 1000 / self.geo.ppm, gdir))
        self.fill_refs(); self.logmsg("標準件建立完成")
    def load_golden(self):
        gdir = self.mach_dir("golden"); mp = os.path.join(gdir, "golden.json")
        if not os.path.isfile(mp): QMessageBox.warning(self, "標準件", "此程式／機台尚無標準件：" + gdir); return
        meta = json.load(open(mp, encoding="utf-8"))
        unit_img = imread_any(os.path.join(gdir, "unit.png"))
        refs = {}
        rdir = os.path.join(gdir, "refs")
        for ref in os.listdir(rdir):
            d = os.path.join(rdir, ref); imgs = []
            for f in sorted(os.listdir(d)):
                if f.lower().endswith(".png"):
                    im = imread_any(os.path.join(d, f))
                    if im is not None: imgs.append(im)
            if imgs: refs[ref] = imgs
        self.golden = {"unit": unit_img, "ppm": meta["ppm"], "ppm_x": meta.get("ppm_x", meta["ppm"]), "ppm_y": meta.get("ppm_y", meta["ppm"]),
                       "refs": refs, "meta": meta, "comp_local": None}
        self.lb_goldinfo.setText("已載入標準件：第 %d 片，%d 顆位號，%.1f um/px（%s）" % (meta["unit"], len(refs), 1000 / meta["ppm"], meta["t"]))
        self.fill_refs(); self.logmsg("標準件載入")
    def fill_refs(self):
        self.tb_refs.setRowCount(0)
        if not self.golden: return
        for ref, imgs in sorted(self.golden["refs"].items()):
            r = self.tb_refs.rowCount(); self.tb_refs.insertRow(r)
            self.tb_refs.setItem(r, 0, QTableWidgetItem(ref)); self.tb_refs.setItem(r, 1, QTableWidgetItem(str(len(imgs))))
            self.tb_refs.setItem(r, 2, QTableWidgetItem("refs/%s/" % ref))
    def show_ref(self, r, c):
        ref = self.tb_refs.item(r, 0).text(); imgs = self.golden["refs"].get(ref, [])
        if imgs: self.lb_gold.setPixmap(np2pix(imgs[0]).scaled(216, 216, Qt.KeepAspectRatio))
        self.lb_cmpinfo.setText("%s：%d 張參考圖" % (ref, len(imgs))); self.fill_alts(ref)
    def golden_comp_local(self):
        """標準件內每顆的局部像素座標（以 golden 的 ppm）"""
        if self.golden.get("comp_local"): return self.golden["comp_local"]
        # 從 recipe 座標重算：以 golden unit 尺寸為 unit rect
        gu = self.golden["unit"]; h, w = gu.shape[:2]
        fake = Geometry(self.recipe, self.golden["ppm_x"], self.golden["ppm_y"], box=(0, 0, w * self.geo.cols, h * self.geo.rows))
        c = self.recipe["coords"]; k = UNIT_TO_MM[c["unit"]]; out = []
        for r in c["rows"]:
            cx, cy = fake.comp_center((0, 0, w, h), r["x"] * k, r["y"] * k, c)
            out.append((r["ref"], cx, cy, crop_size_mm(r["ref"], self.recipe["crop_mm"]) * self.golden["ppm"]))
        self.golden["comp_local"] = out; return out

    # ---------- 比對 ----------
    def scale_xy(self):
        """待測圖 → 標準件解析度 的 X/Y 縮放倍率（跨機台、非正方像素皆可）"""
        return self.golden["ppm_x"] / self.geo.ppm_x, self.golden["ppm_y"] / self.geo.ppm_y
    def to_golden_res(self, img):
        sx, sy = self.scale_xy()
        if abs(sx - 1) < 1e-3 and abs(sy - 1) < 1e-3: return img
        return cv2.resize(img, (max(1, int(round(img.shape[1] * sx))), max(1, int(round(img.shape[0] * sy)))),
                          interpolation=cv2.INTER_AREA if (sx < 1 or sy < 1) else cv2.INTER_LINEAR)
    def run_compare(self):
        if not self.ensure_geo(): return
        if not self.golden: QMessageBox.warning(self, "缺標準件", "先建立或載入標準件"); return
        thr = self.sp_thr.value(); search_px = self.sp_search.value() * self.golden["ppm"]
        sx, sy = self.scale_xy()
        self.logmsg("待測 X %.2f / Y %.2f um/px → 標準件 X %.2f / Y %.2f um/px，縮放 X %.3f / Y %.3f" % (
            1000 / self.geo.ppm_x, 1000 / self.geo.ppm_y, 1000 / self.golden["ppm_x"], 1000 / self.golden["ppm_y"], sx, sy))
        if max(sx, sy) > 1.3:
            self.logmsg("注意：待測圖解析度比標準件低 %.0f%%，放大後細節不足，門檻可能要放寬或改在此機台重建標準件" % ((max(sx, sy) - 1) * 100))
        skip = set(self.recipe["panel"]["skip_units"])
        comps = self.golden_comp_local()
        self.results = []; total = len(self.numbering); done = 0
        self.pb.setMaximum(total); self.view.clear_overlay()
        t0 = time.time()
        for rc, n in sorted(self.numbering.items(), key=lambda kv: kv[1]):
            done += 1; self.pb.setValue(done); QApplication.processEvents()
            if n in skip: continue
            x, y, w, h = self.geo.unit_rect(*rc)
            tu = self.to_golden_res(safe_crop(self.img, x + w / 2, y + h / 2, w, h))   # 換算到標準件解析度（X/Y 各自）
            dx, dy, resp = align_shift(self.golden["unit"], tu)
            n_ng = 0
            for ref, cx, cy, s in comps:
                refs = self.golden["refs"].get(ref)
                if not refs: continue
                area = safe_crop(tu, cx + dx, cy + dy, s + 2 * search_px, s + 2 * search_px)
                best = (-1.0, 0.0, 0.0)
                for rp in refs:
                    sc, ox, oy = match_score(rp, area)
                    if sc > best[0]: best = (sc, ox, oy)
                status = "OK" if best[0] >= thr else "NG"
                if status == "NG": n_ng += 1
                # 大圖上的座標（原解析度）
                gx = x + (cx + dx + best[1]) / sx; gy = y + (cy + dy + best[2]) / sy
                self.results.append({"unit": n, "ref": ref, "score": round(best[0], 3), "off": round(math.hypot(best[1], best[2]), 1),
                                     "status": status, "override": "", "gx": gx, "gy": gy, "s": s / ((sx + sy) / 2), "sx": s / sx, "sy": s / sy,
                                     "align": [round(dx, 1), round(dy, 1)]})
            color = "#ff3030" if n_ng else "#30ff60"
            self.view.add_rect(x, y, w, h, color, 2, "%d%s" % (n, (" NG%d" % n_ng) if n_ng else ""), max(8, int(h * 0.18)))
        ng = sum(1 for r in self.results if r["status"] == "NG")
        self.lb_cmpsum.setText("比對 %d 片 %d 顆，異常 %d 顆，%.1f 秒" % (len(self.numbering) - len(skip), len(self.results), ng, time.time() - t0))
        self.logmsg(self.lb_cmpsum.text()); self.fill_results()
    def fill_results(self):
        self.tb_res.setRowCount(0); only = self.ck_only_ng.isChecked()
        for i, r in enumerate(self.results):
            if only and r["status"] == "OK" and not r["override"]: continue
            row = self.tb_res.rowCount(); self.tb_res.insertRow(row)
            vals = [str(r["unit"]), r["ref"], "%.3f" % r["score"], "%.1f" % r["off"], r["status"], r["override"]]
            for c, v in enumerate(vals):
                it = QTableWidgetItem(v); it.setData(Qt.UserRole, i)
                if c == 4 and v == "NG": it.setForeground(QBrush(QColor("#ff3030")))
                self.tb_res.setItem(row, c, it)
    def cur_result(self):
        it = self.tb_res.item(self.tb_res.currentRow(), 0)
        return self.results[it.data(Qt.UserRole)] if it else None
    def show_result(self, row, col):
        r = self.cur_result()
        if not r: return
        s = r["s"]
        tgt = safe_crop(self.img, r["gx"], r["gy"], r.get("sx", s) * 1.6, r.get("sy", s) * 1.6)
        self.lb_tgt.setPixmap(np2pix(tgt).scaled(216, 216, Qt.KeepAspectRatio))
        refs = self.golden["refs"].get(r["ref"], [])
        if refs: self.lb_gold.setPixmap(np2pix(refs[0]).scaled(216, 216, Qt.KeepAspectRatio))
        self.lb_cmpinfo.setText("第 %d 片 %s\n相似度 %.3f（門檻 %.2f）\n偏移 %.1f px\n整片對位 %s\n判定 %s %s" % (
            r["unit"], r["ref"], r["score"], self.sp_thr.value(), r["off"], r["align"], r["status"], r["override"]))
        # 在大圖上標示
        self.view.centerOn(QPointF(r["gx"], r["gy"]))
        self.view.add_rect(r["gx"] - s / 2, r["gy"] - s / 2, s, s, "#ffd000", 2)
    def res_menu(self, pos):
        m = QMenu(self)
        for label, key in (("覆判 OK", "OK"), ("覆判 OK 並加入參考", "OK+REF"), ("覆判 NG", "NG")):
            a = m.addAction(label); a.triggered.connect(lambda _=0, k=key: self.override(k))
        m.exec(self.tb_res.viewport().mapToGlobal(pos))
    def override(self, key):
        r = self.cur_result()
        if not r: return
        if key == "OK+REF":
            part_no, ok = QInputDialog.getText(self, "加入參考", "此顆的料號（必填，供回溯）：", text=self.ed_partno.text())
            if not ok or not part_no.strip(): return
            patch = self.to_golden_res(safe_crop(self.img, r["gx"], r["gy"], r.get("sx", r["s"]), r.get("sy", r["s"])))
            if not self.add_alt(r["ref"], patch, part_no, "%s 第%d片 覆判" % (os.path.basename(self.img_path), r["unit"])): return
            r["override"] = "OK(已學)"
        else:
            r["override"] = key
        self.fill_results()
    def export_results(self):
        if not self.results: return
        d = self.mach_dir("results"); base = time.strftime("%Y%m%d_%H%M%S") + "_" + os.path.splitext(os.path.basename(self.img_path))[0]
        json.dump({"bd": self.bd(), "machine": self.ed_machine.text(), "image": self.img_path, "threshold": self.sp_thr.value(),
                   "build": APP_BUILD, "results": self.results}, open(os.path.join(d, base + ".json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        with open(os.path.join(d, base + ".csv"), "w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f); w.writerow(["Unit", "REFDES", "Score", "Offset_px", "Status", "Override"])
            for r in self.results: w.writerow([r["unit"], r["ref"], r["score"], r["off"], r["status"], r["override"]])
        # 標紅圖
        vis = self.img.copy()
        for r in self.results:
            if r["status"] == "NG" and not r["override"].startswith("OK"):
                s = int(r["s"]); cv2.rectangle(vis, (int(r["gx"] - s / 2), int(r["gy"] - s / 2)), (int(r["gx"] + s / 2), int(r["gy"] + s / 2)), (0, 0, 255), 2)
        imwrite_any(os.path.join(d, base + "_ng.png"), vis)
        self.logmsg("結果已匯出：" + os.path.join(d, base + ".*"))

    # ---------- NG 清單 ----------
    def pick_ng(self):
        p, _ = QFileDialog.getOpenFileName(self, "NG 清單", "", "清單 (*.csv *.txt *.xlsx)")
        if p: self.ed_ng.setText(p); self.load_ng(p)
    def load_ng(self, path):
        try:
            if path.lower().endswith((".xlsx", ".xls")):
                import openpyxl
                ws = openpyxl.load_workbook(path, read_only=True, data_only=True).worksheets[0]
                lines = [[("" if v is None else str(v)) for v in r] for r in ws.iter_rows(values_only=True)]
            else:
                lines = [split_line(l) for l in read_text_any(path).splitlines() if l.strip()]
        except Exception as e:
            QMessageBox.critical(self, "NG 清單", str(e)); return
        if not lines: return
        self.ng_headers = lines[0]; self.ng_rows = lines[1:]
        H = [norm_header(h) for h in self.ng_headers]
        def find(keys):
            for i, h in enumerate(H):
                if any(k in h for k in keys): return i
            return 0
        for cb in (self.cb_ng_unit, self.cb_ng_comp, self.cb_ng_bar): cb.clear(); cb.addItems(self.ng_headers)
        self.cb_ng_unit.setCurrentIndex(find(["BOARDNO", "BOARDID", "UNITNO", "UNIT", "BOARD", "板序", "片"]))
        self.cb_ng_comp.setCurrentIndex(find(["COMPNAME", "COMPONENT", "REFDES", "DESIGNATOR", "REF", "位號", "元件"]))
        self.cb_ng_bar.setCurrentIndex(find(["條號", "BARCODE", "PANELID", "SERIAL", "LOT"]))
        self.lb_nginfo.setText("NG 清單 %d 列，%d 欄" % (len(self.ng_rows), len(self.ng_headers)))
        self.auto_map()
    def _map_add(self, k, v):
        r = self.tb_map.rowCount(); self.tb_map.insertRow(r)
        self.tb_map.setItem(r, 0, QTableWidgetItem(k)); self.tb_map.setItem(r, 1, QTableWidgetItem(v))
    def map_dict(self):
        d = {}
        for r in range(self.tb_map.rowCount()):
            k = self.tb_map.item(r, 0); v = self.tb_map.item(r, 1)
            if k and k.text().strip(): d[k.text().strip()] = v.text().strip() if v else ""
        return d
    def auto_map(self):
        if not hasattr(self, "ng_rows"): return
        ci = self.cb_ng_comp.currentIndex(); names = sorted({r[ci].strip() for r in self.ng_rows if ci < len(r) and r[ci].strip()})
        existing = self.map_dict(); refs = [r["ref"] for r in self.recipe["coords"]["rows"]]
        nref = {norm_header(x): x for x in refs}
        added = 0
        for n in names:
            if n in existing: continue
            guess = nref.get(norm_header(n), "")
            if not guess:   # 去掉尾端 _1、-A 之類再試
                base = re.sub(r"[_\-\.](\w{1,3})$", "", n); guess = nref.get(norm_header(base), "")
            self._map_add(n, guess); added += 1
        self.lb_nginfo.setText(self.lb_nginfo.text() + "｜新增 %d 個待對照元件名" % added)
    def map_to_recipe(self, quiet=False):
        self.recipe["compmap"] = self.map_dict()
        if not quiet: self.logmsg("對照表已存入 recipe（%d 筆），記得按「儲存 recipe」寫回 NAS" % len(self.recipe["compmap"]))
    def map_export(self):
        p, _ = QFileDialog.getSaveFileName(self, "另存對照表", "compmap.csv", "CSV (*.csv)")
        if not p: return
        with open(p, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f); w.writerow(["Compname", "REFDES"])
            for k, v in self.map_dict().items(): w.writerow([k, v])
        self.logmsg("對照表已另存：" + p)
    def map_import(self):
        p, _ = QFileDialog.getOpenFileName(self, "匯入對照表", "", "CSV (*.csv *.txt)")
        if not p: return
        existing = self.map_dict(); n = 0
        for cells in [split_line(l) for l in read_text_any(p).splitlines()][1:]:
            if len(cells) >= 2 and cells[0].strip() and cells[0].strip() not in existing:
                self._map_add(cells[0].strip(), cells[1].strip()); n += 1
        self.logmsg("匯入 %d 筆（已存在的不覆蓋）" % n)
    def ng_crop(self):
        if not self.ensure_geo() or not hasattr(self, "ng_rows"): return
        if not self.recipe["coords"]["rows"]: QMessageBox.warning(self, "缺座標", "先載入座標檔"); return
        m = self.map_dict(); ui = self.cb_ng_unit.currentIndex(); ci = self.cb_ng_comp.currentIndex()
        tiles = []; miss = set()
        for row in self.ng_rows:
            if max(ui, ci) >= len(row): continue
            try: n = int(float(row[ui]))
            except Exception: continue
            refs = [x.strip() for x in m.get(row[ci].strip(), "").split(",") if x.strip()]
            if not refs: miss.add(row[ci].strip()); continue
            urect = self.unit_rect_by_no(n)
            if urect is None: continue
            plist = {ref: (cx, cy, s) for ref, cx, cy, s in self.comp_px_list(urect)}
            for ref in refs:
                if ref not in plist: miss.add(ref); continue
                cx, cy, s = plist[ref]
                tile = safe_crop(self.img, cx, cy, s * 1.6, s * 1.6)
                tile = cv2.resize(tile, (160, 160), interpolation=cv2.INTER_AREA)
                cv2.putText(tile, "%d %s" % (n, ref), (3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
                g = self.golden["refs"].get(ref, [None])[0] if self.golden else None
                if g is not None:
                    gt = cv2.resize(g, (160, 160), interpolation=cv2.INTER_AREA)
                    cv2.putText(gt, "GOLD", (3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
                    tile = np.hstack([gt, tile])
                tiles.append(tile)
        if not tiles: QMessageBox.information(self, "切圖", "沒有切到任何位置；未對照：%s" % ", ".join(sorted(miss))[:300]); return
        w = max(t.shape[1] for t in tiles); tiles = [cv2.copyMakeBorder(t, 0, 0, 0, w - t.shape[1], cv2.BORDER_CONSTANT) for t in tiles]
        per = 6; rows = []
        for i in range(0, len(tiles), per):
            chunk = tiles[i:i + per]
            while len(chunk) < per: chunk.append(np.zeros_like(tiles[0]))
            rows.append(np.hstack(chunk))
        sheet = np.vstack(rows)
        d = self.mach_dir("results"); fn = os.path.join(d, time.strftime("%Y%m%d_%H%M%S") + "_nglist_sheet.png")
        imwrite_any(fn, sheet)
        self.lb_tgt.setPixmap(np2pix(sheet).scaled(216, 216, Qt.KeepAspectRatio))
        self.logmsg("NG 清單切圖 %d 張 → %s%s" % (len(tiles), fn, ("｜未對照：" + ", ".join(sorted(miss))) if miss else ""))

def main():
    app = QApplication(sys.argv); w = Main(); w.show(); sys.exit(app.exec())

if __name__ == "__main__":
    main()
