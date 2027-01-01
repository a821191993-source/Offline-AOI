# -*- coding: utf-8 -*-
"""
首顆自動比對系統 v4.0（Google 簡約淺色風）
PySide6 + OpenCV + numpy (+ openpyxl 支援 Excel)

架構與資料路徑（NAS 公用槽，資料夾 + JSON，不使用 SQLite）：
- 本機設定：<exe 同層目錄>/first_piece_compare_config.json（打包成 .exe 後緊鄰 .exe）
- 共用選項：<root>/_config/program_options.json
- Recipe  ：<root>/<Device>-<製程>-<製程種類>/recipe.json
- 標準件  ：<root>/<Device>-<製程>-<製程種類>/golden/ (unit.png + golden.json + refs/<REF>/)
- 對位樣板：<root>/<Device>-<製程>-<製程種類>/align/ (panel_mark_*.png, unit_mark_*.png)
- 比對結果：<root>/<Device>-<製程>-<製程種類>/results/
- 審核紀錄：<root>/_audit_log.jsonl（記錄程式／圖片覆判、異常位號與代料新增歷程）

介面架構：
- 強制 Fusion + 淺色 QPalette + Google 簡約淺色 QSS（不受 Windows 深／淺主題影響）
- 固定視窗、無左欄總覽、無 1~5 主分頁；主畫面為「比對」與「程式建立」兩大模式按鈕
- 頂部「程式名稱」支援即時模糊搜尋，最關聯項目自動上提至下拉選單頂端
- 「維護選項」改為獨立浮動視窗，右上角 × 可直接關閉
- 「比對」模式右側為審核／異常 Log 紀錄面板（顯示哪支程式的哪張圖被覆判、哪些位號異常／加代料）
- 「程式建立」模式右側為 AOI 預覽大圖區（僅於程式維護介面顯示大圖）
"""
import os
import io
import sys
import re
import json
import csv
import math
import time
import socket
import shutil
import hashlib
import tempfile
import zipfile
from concurrent.futures import ThreadPoolExecutor
from difflib import SequenceMatcher
import numpy as np
import cv2

from PySide6.QtCore import Qt, QRectF, QPoint, QPointF, Signal, QSize, QTimer, QUrl, QObject, QEvent
from PySide6.QtGui import (
    QIcon, QPixmap, QImage, QPen, QBrush, QColor, QPainter, QPainterPath, QPolygonF, QFont,
    QPalette, QDragEnterEvent, QDropEvent, QLinearGradient
)
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QGridLayout,
    QLabel, QLineEdit, QPushButton, QComboBox, QSpinBox, QDoubleSpinBox,
    QAbstractSpinBox, QCheckBox, QTabWidget, QTableWidget, QTableWidgetItem,
    QListWidget, QListWidgetItem, QGraphicsView, QGraphicsScene, QGraphicsRectItem,
    QGraphicsEllipseItem, QGraphicsTextItem, QGraphicsLineItem, QGraphicsPathItem, QFileDialog,
    QGroupBox, QTextEdit, QHeaderView, QAbstractItemView, QProgressBar,
    QScrollArea, QFrame, QStackedWidget, QSizePolicy, QSplitter
)

APP_BUILD = "cc 2026-12-15 v6.0"
DEFAULT_MACHINE_MODELS = ["ALL", "PARMI", "TRI"]
DEFAULT_PROCESSES = ["SMT", "SMT1", "SMT2", "SMT3"]
DEFAULT_PROCESS_TYPES = ["未切割", "Re-con", "單顆"]


def get_app_dir():
    """回傳執行檔 (.exe) 或腳本 (.py) 所在資料夾，讓本機設定檔緊鄰 .exe。"""
    if getattr(sys, "frozen", False):
        return os.path.dirname(os.path.abspath(sys.executable))
    return os.path.dirname(os.path.abspath(__file__))


def get_bundled_dir():
    """回傳 PyInstaller --onefile 單一執行檔內嵌資源解壓目錄 (sys._MEIPASS)，讓模型直接封裝在 .exe 內跟著走。"""
    return getattr(sys, "_MEIPASS", get_app_dir())


LOCAL_CONFIG_PATH = os.path.join(get_app_dir(), "first_piece_compare_config.json")
LOCAL_MODELS_DIR = os.path.join(get_app_dir(), "models")
RESERVED_DIRS = {"_config", ".git", "__pycache__", "models"}

RGB_CHANNELS = [
    ("gray", "RGB 灰階"),
    ("R", "R 低角紅光"),
    ("G", "G 中角綠光"),
    ("B", "B 高角藍光"),
    ("R-G", "R-G 紅綠差"),
    ("B-R", "B-R 藍紅差"),
    ("V", "HSV 亮度 V"),
    ("NO_GREEN", "去綠漆光 (R+B-2G)"),
    ("CYAN_CAP", "青銀帽光 (G+B-2R)"),
    ("GOLD_PAD", "黃銅金點光 (R+G-2B)"),
    ("SPEC_FREE", "偏光去眩光 (抑反光)"),
    ("DARK_GAMMA", "暗場提亮 (Gamma)"),
    ("DARKFIELD", "暗場浮雕邊緣 (DoG)"),
]

VISION_MODELS = [
    ("hybrid_aoi", "離線AOI多模態引擎 v6（CLAHE+梯度+Lab色度+SSIM）"),
    ("edge_pin1", "高敏極性/絲印梯度引擎（抗反光/雷雕/PIN1專用）"),
    ("onnx_hybrid", "本機ONNX深度特徵 + AOI混合引擎（100%離線）"),
    ("legacy_zncc", "傳統單通道灰階 ZNCC（舊版相容）"),
]

MULTI_LIGHT_CHANNELS = [
    ("CLAHE", "同軸去反光 (CLAHE)"),
    ("R", "低角紅光 (R 焊點/本體)"),
    ("G", "中角綠光 (G 綠漆/銅箔)"),
    ("B", "高角藍光 (B 雷雕/PIN1)"),
    ("B-R", "抑眩光色差光 (B-R)"),
    ("R-G", "極性色差光 (R-G)"),
    ("NO_GREEN", "去綠漆光 (R+B-2G)"),
    ("CYAN_CAP", "青銀帽光 (G+B-2R)"),
    ("GOLD_PAD", "黃銅焊盤光 (R+G-2B)"),
    ("SPEC_FREE", "偏光去眩光 (抑反光)"),
    ("DARK_GAMMA", "暗場提亮 (Gamma)"),
    ("DARKFIELD", "暗場浮雕邊緣 (DoG)"),
]
MULTI_LIGHT_SPECTRAL_KEYS = {"R", "G", "B", "B-R", "R-G", "NO_GREEN", "CYAN_CAP", "GOLD_PAD", "SPEC_FREE"}

BIN_MODES = [
    ("manual", "手動門檻"),
    ("otsu", "Otsu 自動"),
    ("manual_inv", "手動反相(暗點)"),
    ("otsu_inv", "Otsu 反相(暗點)"),
]

ALIGN_MODES = [
    ("panel_first", "大板優先（吃不到→小板）"),
    ("dual", "雙重校正（大板＋小板）"),
    ("panel_only", "僅大板對位"),
    ("unit_only", "僅小板對位"),
    ("off", "關閉對位點（相位對位）"),
]

IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
TABULAR_EXTS = (".txt", ".csv", ".tsv", ".xlsx", ".xls", ".xlsm", ".smd")


# ======================================================================
#  核心工具：模糊搜尋排序 ＆ UNC 路徑正規化
# ======================================================================

def fuzzy_score_program(query, candidate):
    """計算模糊搜尋關聯度分數（越高越關聯，0 表示無關）。"""
    q = str(query or "").strip().lower()
    c = str(candidate or "").strip().lower()
    if not q:
        return 1.0
    if not c:
        return 0.0
    if c == q:
        return 2000.0
    if c.startswith(q):
        return 1500.0 - len(c) * 0.1

    pos = c.find(q)
    if pos >= 0:
        return 1000.0 - pos * 2.0 - len(c) * 0.05

    # 多關鍵字（以空白或 '-' 拆開，全部命中則高分）
    tokens = [t for t in re.split(r"[\s\-_]+", q) if t]
    if len(tokens) > 1 and all(t in c for t in tokens):
        first_pos = sum(c.find(t) for t in tokens)
        return 800.0 - first_pos * 0.5

    # 順序子序列模糊匹配（如 "6ug1" 匹配 "6-33ug79-smt1-re-con"）
    qi = 0
    first_hit = -1
    last_hit = -1
    for ci, ch in enumerate(c):
        if qi < len(q) and ch == q[qi]:
            if first_hit < 0:
                first_hit = ci
            last_hit = ci
            qi += 1
    if qi == len(q):
        span = max(1, last_hit - first_hit + 1)
        return 450.0 + (len(q) / span) * 150.0 - first_hit * 0.5

    # 序列相似度備援（容許打錯 1~2 個字）
    ratio = SequenceMatcher(None, q, c).ratio()
    if ratio >= 0.35:
        return ratio * 250.0
    return 0.0


def fuzzy_rank_programs(query, names, keep_all=False):
    """依模糊搜尋關聯度排序程式名稱，最關聯的項目排在最前面；keep_all=True 時保留其餘程式於後方供下拉瀏覽。"""
    q = str(query or "").strip()
    uniq = list(dict.fromkeys(names or []))
    if not q:
        return sorted(uniq)
    scored, rest = [], []
    for n in uniq:
        sc = fuzzy_score_program(q, n)
        if sc > 0:
            scored.append((sc, n))
        elif keep_all:
            rest.append(n)
    scored.sort(key=lambda kv: (-kv[0], kv[1]))
    out = [n for _, n in scored]
    if keep_all:
        out.extend(sorted(rest))
    return out


def normalize_file_path(raw_text):
    if raw_text is None:
        return ""
    s = str(raw_text).strip()
    if not s:
        return ""
    if "\n" in s or "\r" in s:
        for line in s.splitlines():
            if line.strip():
                s = line.strip()
                break
    if len(s) >= 2 and ((s[0] == '"' and s[-1] == '"') or (s[0] == "'" and s[-1] == "'")):
        s = s[1:-1].strip()
    if s.lower().startswith("file://"):
        url = QUrl(s)
        local = url.toLocalFile()
        if local:
            s = local
        else:
            body = s[7:]
            s = ("\\\\" + body.lstrip("/").replace("/", "\\")) if os.name == "nt" else ("/" + body.lstrip("/"))
    if os.name == "nt" and s.startswith("//") and not s.startswith("///"):
        s = "\\\\" + s[2:].replace("/", "\\")
    return s


def extract_path_from_mime(mime_data):
    if mime_data is None:
        return ""
    if mime_data.hasUrls():
        for u in mime_data.urls():
            p = u.toLocalFile()
            if not p and u.scheme().lower() == "file":
                host = u.host()
                path = u.path()
                if host:
                    p = (f"\\\\{host}" + path.replace("/", "\\")) if os.name == "nt" else f"//{host}{path}"
                else:
                    p = path
            p = normalize_file_path(p)
            if p:
                return p
    if mime_data.hasText():
        p = normalize_file_path(mime_data.text())
        if p:
            return p
    return ""


# ======================================================================
#  審核／異常 Log 持久化（JSONL：記錄覆判、異常位號、代料新增）
# ======================================================================

def append_audit_event(root_dir, program_name, event_dict):
    """將比對異常／覆判／代料紀錄寫入公用槽 _audit_log.jsonl 與程式專屬 audit_log.jsonl。"""
    rec = dict(event_dict)
    rec.setdefault("t", time.strftime("%Y-%m-%d %H:%M:%S"))
    rec["program"] = program_name or ""
    line = json.dumps(rec, ensure_ascii=False) + "\n"
    targets = []
    if root_dir and os.path.isdir(root_dir):
        targets.append(os.path.join(root_dir, "_audit_log.jsonl"))
        if program_name:
            pdir = os.path.join(root_dir, program_name)
            if os.path.isdir(pdir):
                targets.append(os.path.join(pdir, "audit_log.jsonl"))
    for p in targets:
        try:
            with open(p, "a", encoding="utf-8") as f:
                f.write(line)
        except Exception:
            pass
    return rec


def load_audit_events(root_dir, limit=300):
    """讀取公用槽審核紀錄（最新在前；僅讀檔尾 256KB，避免長期累積 log 拖慢啟動）。"""
    if not root_dir:
        return []
    p = os.path.join(root_dir, "_audit_log.jsonl")
    out = []
    try:
        with open(p, "rb") as f:
            f.seek(0, os.SEEK_END)
            fsize = f.tell()
            tail_bytes = 262144
            if fsize > tail_bytes:
                f.seek(fsize - tail_bytes)
                f.readline()  # 略過可能被切半的第一行
            else:
                f.seek(0)
            raw_text = f.read().decode("utf-8", errors="ignore")
        for line in raw_text.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except Exception:
                pass
    except Exception:
        return []
    return list(reversed(out[-limit:]))


# ======================================================================
#  核心邏輯（不依賴 Qt，可單獨測試）
# ======================================================================

def norm_header(s):
    return re.sub(r"[\s_\-\(\)\[\]\.:/]+", "", str(s)).upper()


REF_KEYS = [
    "REFDES", "REF", "DESIGNATOR", "CHIPNUMBER", "LOCATION",
    "位號", "REFERENCE", "COMPNAME", "COMPONENT", "PARTREF"
]
ROT_KEYS = ["ROTATE", "ROTATION", "ROT", "ANGLE", "角度", "THETA"]
SIDE_KEYS = ["SIDE", "LAYER", "TB", "面"]


def sanitize_segment(text):
    s = str(text or "").strip()
    s = re.sub(r'[\\/:*?"<>|]+', "_", s)
    return s.strip()


def compose_program_name(device, machine_model, process, process_type, bd_code=""):
    """組合程式名稱：Device-BD-機型-製程-製程種類（若未填 BD 則相容四段 Device-機型-製程-製程種類）。"""
    d = sanitize_segment(device)
    b = sanitize_segment(bd_code)
    m = sanitize_segment(machine_model)
    p = sanitize_segment(process)
    t = sanitize_segment(process_type)
    if not d or not m or not p or not t:
        return ""
    return f"{d}-{b}-{m}-{p}-{t}" if b else f"{d}-{m}-{p}-{t}"


def _split_device_and_bd(rest):
    """從剩餘前段拆分 (device, bd_code)；避免將 '6-33UG79' 這類開頭單碼料號誤拆。"""
    s = str(rest or "").strip()
    if "-" not in s:
        return s, ""
    left, right = s.rsplit("-", 1)
    if len(left) >= 2 and right:
        return left, right
    return s, ""


def parse_program_name(full_name, machine_models=None, processes=None, process_types=None):
    """解析程式名稱 Device-BD-機型-製程-製程種類（向下相容舊四段與舊三段名稱）。
    回傳 (device, bd_code, machine_model, process, process_type)。
    """
    name = str(full_name or "").strip()
    if not name:
        return "", "", "", "", ""
    models = list(machine_models) if machine_models is not None else list(DEFAULT_MACHINE_MODELS)
    procs = list(processes) if processes is not None else list(DEFAULT_PROCESSES)
    ptypes = list(process_types) if process_types is not None else list(DEFAULT_PROCESS_TYPES)

    matched_type = ""
    rest = name
    for pt in sorted({p.strip() for p in ptypes if p and p.strip()}, key=len, reverse=True):
        suffix = "-" + pt
        if rest.endswith(suffix) and len(rest) > len(suffix):
            matched_type = pt
            rest = rest[:-len(suffix)]
            break

    matched_proc = ""
    if matched_type:
        for pr in sorted({p.strip() for p in procs if p and p.strip()}, key=len, reverse=True):
            suffix = "-" + pr
            if rest.endswith(suffix) and len(rest) > len(suffix):
                matched_proc = pr
                rest = rest[:-len(suffix)]
                break

    matched_model = ""
    if matched_type and matched_proc:
        for md in sorted({m.strip() for m in models if m and m.strip()}, key=len, reverse=True):
            suffix = "-" + md
            if rest.endswith(suffix) and len(rest) > len(suffix):
                matched_model = md
                rest = rest[:-len(suffix)]
                break
        if matched_model:
            dev, bd_code = _split_device_and_bd(rest)
            return dev, bd_code, matched_model, matched_proc, matched_type
        # 向下相容舊三段名稱（Device-製程-製程種類）
        dev, bd_code = _split_device_and_bd(rest)
        return dev, bd_code, "ALL", matched_proc, matched_type

    parts5 = name.rsplit("-", 4)
    if len(parts5) == 5 and all(parts5):
        return parts5[0], parts5[1], parts5[2], parts5[3], parts5[4]
    parts4 = name.rsplit("-", 3)
    if len(parts4) == 4 and all(parts4):
        return parts4[0], "", parts4[1], parts4[2], parts4[3]
    parts3 = name.rsplit("-", 2)
    if len(parts3) == 3 and all(parts3):
        return parts3[0], "", "ALL", parts3[1], parts3[2]
    return name, "", "ALL", "", ""


def filter_programs_by_segments(
    names, device_q="", bd_q="", machine_model="", process="", process_type="",
    machine_models=None, processes=None, process_types=None,
):
    """依 Device / BD / 機型 / 製程 / 製程種類 五段條件即時篩選並依關聯度排序程式名稱清單。
    - 機型／製程／製程種類為空字串代表「不限」；有值時精準比對該段。
    - Device／BD 支援不分大小寫的精準／前綴／子字串／字元子序列模糊搜尋，最關聯自動上提。
    """
    dq = str(device_q or "").strip().lower()
    bq = str(bd_q or "").strip().lower()
    mq = str(machine_model or "").strip().lower()
    pq = str(process or "").strip().lower()
    tq = str(process_type or "").strip().lower()

    def _text_score(query, field_val, full_val=""):
        if not query:
            return 0.0
        fl = field_val.lower()
        if fl == query:
            return 5.0
        if fl.startswith(query):
            return 4.0 + len(query) / max(len(fl), 1)
        if query in fl:
            return 3.0 + len(query) / max(len(fl), 1)
        # 子序列模糊命中（例：輸入 633 命中 6-33A）
        it = iter(fl)
        if all(ch in it for ch in query):
            return 2.0 + SequenceMatcher(None, query, fl).ratio()
        if full_val:
            ful = full_val.lower()
            if query in ful:
                return 1.2 + len(query) / max(len(ful), 1)
        return -1.0

    scored = []
    for p in (names or []):
        p_dev, p_bd, p_mod, p_proc, p_type = parse_program_name(
            p, machine_models=machine_models, processes=processes, process_types=process_types
        )
        if mq and p_mod.lower() != mq:
            continue
        if pq and p_proc.lower() != pq:
            continue
        if tq and p_type.lower() != tq:
            continue
        s_dev = _text_score(dq, p_dev, full_val=p)
        if dq and s_dev < 0:
            continue
        s_bd = _text_score(bq, p_bd, full_val="" if p_bd else p)
        if bq and s_bd < 0:
            continue
        scored.append((-(s_dev * 2.0 + s_bd), p.lower(), p))
    scored.sort()
    return [p for _, _, p in scored]


def _clean_option_list(items, fallback):
    out = []
    seen = set()
    for item in (items or []):
        s = sanitize_segment(item)
        if s and s not in seen:
            out.append(s)
            seen.add(s)
    return out if out else list(fallback)


def load_program_options(root_dir="", local_path=None):
    if local_path is None:
        local_path = LOCAL_CONFIG_PATH
    local_data = {}
    if local_path and os.path.isfile(local_path):
        try:
            with open(local_path, "r", encoding="utf-8") as f:
                local_data = json.load(f) or {}
        except Exception:
            local_data = {}

    nas_data = {}
    nas_path = ""
    if root_dir and os.path.isdir(root_dir):
        nas_path = os.path.join(root_dir, "_config", "program_options.json")
        if os.path.isfile(nas_path):
            try:
                with open(nas_path, "r", encoding="utf-8") as f:
                    nas_data = json.load(f) or {}
            except Exception:
                nas_data = {}

    src = nas_data if nas_data else local_data
    machine_models = _clean_option_list(src.get("machine_models"), DEFAULT_MACHINE_MODELS)
    processes = _clean_option_list(src.get("processes"), DEFAULT_PROCESSES)
    process_types = _clean_option_list(src.get("process_types"), DEFAULT_PROCESS_TYPES)
    last_root = local_data.get("last_root", "")
    last_program = local_data.get("last_program", "")
    return {
        "machine_models": machine_models,
        "processes": processes,
        "process_types": process_types,
        "last_root": last_root,
        "last_program": last_program,
        "source": nas_path if nas_data else (local_path if local_data else "default"),
    }


def save_program_options(processes, process_types, root_dir="", local_path=None, updated_by="", machine_models=None):
    if local_path is None:
        local_path = LOCAL_CONFIG_PATH
    models = _clean_option_list(machine_models, DEFAULT_MACHINE_MODELS)
    procs = _clean_option_list(processes, DEFAULT_PROCESSES)
    ptypes = _clean_option_list(process_types, DEFAULT_PROCESS_TYPES)
    payload = {
        "machine_models": models,
        "processes": procs,
        "process_types": ptypes,
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "updated_by": updated_by,
    }
    saved_paths = []
    if root_dir and os.path.isdir(root_dir):
        cfg_dir = os.path.join(root_dir, "_config")
        os.makedirs(cfg_dir, exist_ok=True)
        nas_path = os.path.join(cfg_dir, "program_options.json")
        with open(nas_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        saved_paths.append(nas_path)

    if local_path:
        local_payload = dict(payload)
        if root_dir:
            local_payload["last_root"] = root_dir
        elif os.path.isfile(local_path):
            try:
                with open(local_path, "r", encoding="utf-8") as f:
                    old = json.load(f) or {}
                if old.get("last_root"):
                    local_payload["last_root"] = old["last_root"]
            except Exception:
                pass
        try:
            parent = os.path.dirname(local_path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            with open(local_path, "w", encoding="utf-8") as f:
                json.dump(local_payload, f, ensure_ascii=False, indent=2)
            saved_paths.append(local_path)
        except Exception:
            pass
    return saved_paths


def guess_roles(headers):
    roles = {}
    H = [norm_header(h) for h in headers]
    norm_ref_keys = [norm_header(k) for k in REF_KEYS]
    for i, h in enumerate(H):
        if "ref" not in roles and any(k in h for k in norm_ref_keys):
            roles["ref"] = i
            continue
    for i, h in enumerate(H):
        if "rot" not in roles and any(k in h for k in ROT_KEYS):
            roles["rot"] = i
    for i, h in enumerate(H):
        if "side" not in roles and i not in roles.values() and any(h == k or h.endswith(k) for k in SIDE_KEYS):
            roles["side"] = i

    def axis_match(h, ax):
        if h == ax:
            return True
        if ax in h and any(k in h for k in ["CENTER", "POS", "COORD", "MID", "LOC"]) and not any(k in h for k in ROT_KEYS):
            return True
        if h.endswith(ax) and len(h) <= 6 and not any(k in h for k in ROT_KEYS):
            return True
        return False

    for ax, key in (("X", "x"), ("Y", "y")):
        for i, h in enumerate(H):
            if i in roles.values():
                continue
            if axis_match(h, ax):
                roles[key] = i
                break
    return roles


def split_line(line):
    if "\t" in line:
        return line.rstrip("\r\n").split("\t")
    if "," in line:
        return [c.strip() for c in line.rstrip("\r\n").split(",")]
    return re.split(r"\s+", line.strip())


def read_text_any(path):
    with open(path, "rb") as f:
        raw = f.read()
    for enc in ("utf-8-sig", "utf-8", "cp950", "big5", "gbk", "latin-1"):
        try:
            return raw.decode(enc)
        except Exception:
            pass
    return raw.decode("latin-1", "ignore")


def _fmt_excel_cell(v):
    if v is None:
        return ""
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    return str(v)


def read_tabular_lines(path):
    path = normalize_file_path(path)
    if path.lower().endswith((".xlsx", ".xls", ".xlsm")):
        try:
            import openpyxl
            wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
            try:
                ws = wb.worksheets[0]
                if hasattr(ws, "reset_dimensions"):
                    ws.reset_dimensions()
                rows = [[_fmt_excel_cell(v) for v in r] for r in ws.iter_rows(values_only=True)]
            finally:
                wb.close()
            # 某些 MES/ERP 匯出的 .xlsx 帶有錯誤 <dimension ref="A1:H1"/>，read_only 模式可能只讀到 1 列
            if len(rows) <= 1:
                wb2 = openpyxl.load_workbook(path, read_only=False, data_only=True)
                try:
                    ws2 = wb2.worksheets[0]
                    rows2 = [[_fmt_excel_cell(v) for v in r] for r in ws2.iter_rows(values_only=True)]
                    if len(rows2) > len(rows):
                        rows = rows2
                finally:
                    wb2.close()
            return [r for r in rows if any(str(c).strip() for c in r)]
        except Exception as e:
            raise RuntimeError("讀取 Excel 失敗：%s" % e)
    txt = read_text_any(path)
    return [split_line(l) for l in txt.splitlines() if l.strip()]


def is_smd_bom_file(path):
    """判斷檔案是否為 SMD BOM／打件與 Pin1 清單（含 SMD Type / SMD Chip Number / SMD Component Spec）。"""
    try:
        lines = read_tabular_lines(path)[:15]
    except Exception:
        return False
    for cells in lines:
        H = [norm_header(c) for c in cells]
        has_chip = any("CHIPNUMBER" in h or h in ("REFDESLIST", "CHIPNO", "SMDLINK", "LOCATION") for h in H)
        has_spec = any("COMPONENTSPEC" in h or "SMDTYPE" in h or "SMTREQUIRED" in h or "PIN1MARKING" in h for h in H)
        if has_chip and has_spec:
            return True
    return False


def parse_smd_bom(path):
    """解析 SMD 檔（如 ASE SMD_Import.xlsx）：擷取各 SMD Type（SMD_SUB1/SUB2）之打件位號、規格與 Pin1 標記料號。"""
    lines = read_tabular_lines(path)
    hdr_idx = -1
    cmap = {}
    for i, cells in enumerate(lines[:20]):
        H = [norm_header(c) for c in cells]
        m = {}
        for idx, h in enumerate(H):
            if "SMDTYPE" in h:
                m["smd_type"] = idx
            elif "ITEMTYPE" in h:
                m["item_type"] = idx
            elif "COMPONENTSPEC" in h or h in ("SPEC", "PARTSPEC"):
                m.setdefault("spec", idx)
            elif "CONSUMPTIONRATE" in h or h in ("QTY", "RATE"):
                m.setdefault("rate", idx)
            elif "SMTREQUIRED" in h or h in ("REQUIRED", "MOUNT"):
                m.setdefault("required", idx)
            elif "SMTORDER" in h or h == "ORDER":
                m.setdefault("order", idx)
            elif "CHIPNUMBER" in h or h in ("REFDESLIST", "CHIPNO", "LOCATION", "REFDES"):
                m.setdefault("chips", idx)
            elif "PIN1" in h:
                m.setdefault("pin1_pn", idx)
        if "chips" in m and ("smd_type" in m or "spec" in m or "pin1_pn" in m):
            hdr_idx = i
            cmap = m
            break
    if hdr_idx < 0:
        raise RuntimeError("找不到含 SMD Type / SMD Chip Number / SMD Component Spec 的 SMD 檔標題列")

    rows = []
    by_type = {}
    all_refs = {}
    smd_types_seen = []

    def cget(cells, key):
        idx = cmap.get(key)
        if idx is None or idx >= len(cells):
            return ""
        return str(cells[idx]).strip()

    for cells in lines[hdr_idx + 1:]:
        if not cells or not any(str(c).strip() for c in cells):
            continue
        chip_raw = cget(cells, "chips")
        refs = [r.strip() for r in re.split(r"[,;\s]+", chip_raw) if r.strip()]
        if not refs:
            continue
        smd_type = cget(cells, "smd_type") or "ALL"
        item_type = cget(cells, "item_type")
        spec = cget(cells, "spec")
        req_str = cget(cells, "required").upper()
        required = (req_str in ("", "Y", "YES", "1", "TRUE"))
        order_str = cget(cells, "order")
        rate_str = cget(cells, "rate")
        pin1_pn = cget(cells, "pin1_pn")
        if pin1_pn.lower() in ("none", "nan", "-", "n/a"):
            pin1_pn = ""
        need_pin1 = bool(pin1_pn)
        if smd_type not in smd_types_seen:
            smd_types_seen.append(smd_type)

        row_obj = {
            "smd_type": smd_type, "item_type": item_type, "spec": spec,
            "rate": rate_str, "required": required, "order": order_str,
            "refs": refs, "pin1_pn": pin1_pn, "need_pin1": need_pin1,
        }
        rows.append(row_obj)

    if not rows:
        raise RuntimeError("SMD 檔中沒有有效的元件與位號資料列")
    return build_smd_bom_index(rows, file_path=path, smd_types=smd_types_seen)


def build_smd_bom_index(rows, file_path="", smd_types=None):
    """從 SMD BOM 資料列建立 by_type 與 all_refs 索引（供匯入與載入 recipe 共用）。"""
    by_type = {}
    all_refs = {}
    types_seen = list(smd_types) if smd_types else []
    clean_rows = []
    for row in (rows or []):
        refs = [str(r).strip() for r in (row.get("refs") or []) if str(r).strip()]
        if not refs:
            continue
        smd_type = str(row.get("smd_type") or "ALL").strip() or "ALL"
        if smd_type not in types_seen:
            types_seen.append(smd_type)
        spec = str(row.get("spec") or "").strip()
        required = bool(row.get("required", True))
        order_str = str(row.get("order") or "").strip()
        pin1_pn = str(row.get("pin1_pn") or "").strip()
        need_pin1 = bool(row.get("need_pin1", bool(pin1_pn)))
        clean_rows.append({
            "smd_type": smd_type,
            "item_type": str(row.get("item_type") or "").strip(),
            "spec": spec,
            "rate": str(row.get("rate") or "").strip(),
            "required": required,
            "order": order_str,
            "refs": refs,
            "pin1_pn": pin1_pn,
            "need_pin1": need_pin1,
        })
        tmap = by_type.setdefault(smd_type, {})
        for rf in refs:
            meta = {
                "ref": rf, "smd_type": smd_type, "spec": spec,
                "required": required, "order": order_str,
                "pin1_pn": pin1_pn, "need_pin1": need_pin1,
            }
            tmap[rf] = meta
            all_refs[rf] = meta
    return {
        "file": file_path or "",
        "smd_types": types_seen,
        "rows": clean_rows,
        "by_type": by_type,
        "all_refs": all_refs,
    }


def detect_smd_type_from_filename(path, smd_types):
    if not path or not smd_types:
        return ""
    base = os.path.basename(path).upper()
    # 長名稱優先比對（避免 SMD_SUB1 與 SMD_SUB10 誤判）
    for st in sorted(smd_types, key=len, reverse=True):
        st_u = str(st).upper()
        if st_u and (base.startswith(st_u + "_") or base.startswith(st_u + "-") or f"_{st_u}_" in base or st_u in base):
            return st
    return ""


def parse_coords(path):
    lines = read_tabular_lines(path)
    hdr_idx = -1
    roles = {}
    for i, cells in enumerate(lines[:30]):
        r = guess_roles(cells)
        if "x" in r and "y" in r and "ref" in r:
            hdr_idx = i
            roles = r
            break
    if hdr_idx < 0:
        raise RuntimeError("找不到同時含 位號/X/Y 的標題列")

    headers = lines[hdr_idx]
    rows = []
    for cells in lines[hdr_idx + 1:]:
        if not cells:
            continue
        joined = "".join(cells).strip()
        if joined and len(set(joined)) == 1 and joined[0] in "-=_*":
            continue
        if max(roles["x"], roles["y"], roles["ref"]) >= len(cells):
            continue
        try:
            x = float(cells[roles["x"]])
            y = float(cells[roles["y"]])
        except Exception:
            continue
        ref = cells[roles["ref"]].strip()
        if not ref:
            continue
        rot = 0.0
        if "rot" in roles and roles["rot"] < len(cells):
            try:
                rot = float(cells[roles["rot"]])
            except Exception:
                rot = 0.0
        side = cells[roles["side"]].strip() if "side" in roles and roles["side"] < len(cells) else ""
        rows.append({"ref": ref, "x": x, "y": y, "rot": rot, "side": side})

    if not rows:
        raise RuntimeError("標題找到了但沒有資料列")
    xs = [r["x"] for r in rows]
    ys = [r["y"] for r in rows]
    span = max(max(xs) - min(xs), max(ys) - min(ys))
    unit = "um" if span > 2000 else ("mil" if span > 200 else "mm")
    info = {
        "headers": headers,
        "roles": {k: headers[v] for k, v in roles.items()},
        "unit_guess": unit,
        "count": len(rows),
        "span_x": max(xs) - min(xs),
        "span_y": max(ys) - min(ys),
        "min_x": min(xs), "max_x": max(xs), "min_y": min(ys), "max_y": max(ys),
    }
    return rows, info


UNIT_TO_MM = {"um": 0.001, "mil": 0.0254, "mm": 1.0}


# ---------------- 全板元件座標匯入、四角擬合與直接切圖 ----------------
def parse_fullboard_coords(path, dedup_lines=True):
    lines = read_tabular_lines(path)
    hdr_idx = -1
    col_map = {}
    for i, cells in enumerate(lines[:30]):
        H = [norm_header(c) for c in cells]
        cmap = {}
        for idx, h in enumerate(H):
            if h in ("GLOBALX", "GX", "PANELX"):
                cmap["gx"] = idx
            elif h in ("GLOBALY", "GY", "PANELY"):
                cmap["gy"] = idx
            elif h in ("UNITX", "UX"):
                cmap["ux"] = idx
            elif h in ("UNITY", "UY"):
                cmap["uy"] = idx
            elif h in ("NAME", "REFDES", "COMPNAME", "ID", "REF", "DESIGNATOR", "PART", "COMP"):
                cmap.setdefault("name", idx)
            elif h == "LAYER":
                cmap["layer"] = idx
            elif h == "TYPE":
                cmap["type"] = idx
            elif h in ("OBBL", "LENGTH", "L"):
                cmap.setdefault("obb_l", idx)
            elif h in ("OBBW", "WIDTH", "W"):
                cmap.setdefault("obb_w", idx)
            elif h in ("OBBANGLEDEG", "ANGLE", "ROTATE", "OBBANGLE", "ROT"):
                cmap.setdefault("angle", idx)
            elif h == "HANDLE":
                cmap["handle"] = idx
        # 若為一般 SMD 檔（欄位名為 X / Y / CenterX / PosX），作為 Global X/Y 備援
        if "gx" not in cmap or "gy" not in cmap:
            for idx, h in enumerate(H):
                if "gx" not in cmap and h in ("X", "CENTERX", "MIDX", "POSX", "XMM", "COORDX"):
                    cmap["gx"] = idx
                elif "gy" not in cmap and h in ("Y", "CENTERY", "MIDY", "POSY", "YMM", "COORDY"):
                    cmap["gy"] = idx
        if "gx" in cmap and "gy" in cmap and "name" in cmap:
            hdr_idx = i
            col_map = cmap
            break
    if hdr_idx < 0:
        raise RuntimeError("找不到含 Name / Global_X / Global_Y（或 Ref / X / Y）的 SMD／全板座標標題列")

    rows = []
    seen_pos = set()
    skipped_dup = 0
    for cells in lines[hdr_idx + 1:]:
        if not cells:
            continue
        joined = "".join(cells).strip()
        if joined and len(set(joined)) == 1 and joined[0] in "-=_*":
            continue
        if max(col_map["gx"], col_map["gy"], col_map["name"]) >= len(cells):
            continue
        try:
            gx = float(cells[col_map["gx"]])
            gy = float(cells[col_map["gy"]])
        except Exception:
            continue
        name = cells[col_map["name"]].strip()
        if not name:
            continue
        layer = cells[col_map["layer"]].strip() if "layer" in col_map and col_map["layer"] < len(cells) else ""
        etype = cells[col_map["type"]].strip() if "type" in col_map and col_map["type"] < len(cells) else ""

        def fget(key, default=0.0):
            if key in col_map and col_map[key] < len(cells):
                try:
                    return float(cells[col_map[key]])
                except Exception:
                    return default
            return default

        pos_key = (layer, round(gx, 4), round(gy, 4))
        if dedup_lines and etype.upper() == "LINE" and pos_key in seen_pos:
            skipped_dup += 1
            continue
        seen_pos.add(pos_key)
        rows.append({
            "name": name, "layer": layer, "type": etype,
            "gx": gx, "gy": gy, "ux": fget("ux", 0.0), "uy": fget("uy", 0.0),
            "obb_l": max(0.05, fget("obb_l", 1.0)), "obb_w": max(0.05, fget("obb_w", 1.0)),
            "angle": fget("angle", 0.0),
            "handle": cells[col_map["handle"]].strip() if "handle" in col_map and col_map["handle"] < len(cells) else "",
        })

    if not rows:
        raise RuntimeError("SMD／全板座標檔沒有有效資料列")
    gxs = [r["gx"] for r in rows]
    gys = [r["gy"] for r in rows]
    layers = sorted({r["layer"] for r in rows if r["layer"]})
    marks = [r for r in rows if "MARK" in r["layer"].upper() or "MARK" in r["name"].upper() or "FID" in r["name"].upper()]
    return rows, {
        "count": len(rows), "skipped_dup": skipped_dup, "layers": layers, "mark_count": len(marks), "marks": marks,
        "min_gx": min(gxs), "max_gx": max(gxs), "min_gy": min(gys), "max_gy": max(gys),
        "span_gx": max(gxs) - min(gxs), "span_gy": max(gys) - min(gys),
    }


def auto_pick_four_corners(rows):
    """無視 Mark / Unit 欄位，將長寬正規化至 [0,1]×[0,1] 後挑出最接近四個極端角落的 4 個獨立點位（避免狹長板挑到同側鄰近點）。"""
    if not rows:
        return []
    pool = list(rows)
    gxs = [r["gx"] for r in pool]
    gys = [r["gy"] for r in pool]
    min_x, max_x, min_y, max_y = min(gxs), max(gxs), min(gys), max(gys)
    span_x = max(max_x - min_x, 1e-6)
    span_y = max(max_y - min_y, 1e-6)
    chosen, used_names, used_pos = [], set(), set()
    targets = (("左上", 0.0, 1.0), ("右上", 1.0, 1.0), ("左下", 0.0, 0.0), ("右下", 1.0, 0.0))
    for label, ntx, nty in targets:
        cands = [
            r for r in pool
            if r["name"] not in used_names and (round(r["gx"], 4), round(r["gy"], 4)) not in used_pos
        ]
        if not cands:
            cands = [r for r in pool if r["name"] not in used_names] or pool
        best = min(
            cands,
            key=lambda r: math.hypot((r["gx"] - min_x) / span_x - ntx, (r["gy"] - min_y) / span_y - nty),
        )
        used_names.add(best["name"])
        used_pos.add((round(best["gx"], 4), round(best["gy"], 4)))
        chosen.append({
            "corner": label, "name": best["name"],
            "gx": best["gx"], "gy": best["gy"],
            "fx": None, "fy": None, "err_px": None,
        })
    return chosen


def project_fullboard_point(H, gx, gy):
    v = H @ np.array([float(gx), float(gy), 1.0], dtype=np.float64)
    w = v[2] if abs(v[2]) > 1e-12 else 1.0
    return float(v[0] / w), float(v[1] / w)


def detect_board_bbox_on_image(img):
    """快速偵測 AOI 大圖中的非黑邊板面範圍（將 40,000 px 大圖降採樣至 600 px 運算，< 3ms 完成）。"""
    H, W = img.shape[:2]
    sc = min(1.0, 600.0 / max(H, W, 1))
    small = cv2.resize(img, (max(8, int(round(W * sc))), max(8, int(round(H * sc)))), interpolation=cv2.INTER_AREA) if sc < 1.0 else img
    g = small if small.ndim == 2 else cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    mask = g > 20
    ratio = float(np.mean(mask))
    if 0.03 < ratio < 0.96:
        ys, xs = np.where(mask)
        x0 = float(np.percentile(xs, 1.5)) / sc
        x1 = float(np.percentile(xs, 98.5)) / sc
        y0 = float(np.percentile(ys, 1.5)) / sc
        y1 = float(np.percentile(ys, 98.5)) / sc
        pad_x = max(10.0, (x1 - x0) * 0.02)
        pad_y = max(10.0, (y1 - y0) * 0.02)
        if (x1 - x0) > W * 0.12 and (y1 - y0) > H * 0.12:
            return (x0 + pad_x, y0 + pad_y, x1 - pad_x, y1 - pad_y)
    return (W * 0.06, H * 0.06, W * 0.94, H * 0.94)


def _extract_image_axis_ppm(H, cx_mm, cy_mm):
    """計算影像座標軸方向的真實 Pixel 密度 (ppm_x: 影像水平 px/mm, ppm_y: 影像垂直 px/mm)。
    支援板面旋轉 90°，不會將 X/Y 比例尺對調。
    """
    p0x, p0y = project_fullboard_point(H, cx_mm, cy_mm)
    px1, py1 = project_fullboard_point(H, cx_mm + 1.0, cy_mm)
    px2, py2 = project_fullboard_point(H, cx_mm, cy_mm + 1.0)
    vx = (px1 - p0x, py1 - p0y)
    vy = (px2 - p0x, py2 - p0y)
    nx = float(math.hypot(*vx))
    ny = float(math.hypot(*vy))
    if abs(vx[0]) + abs(vy[1]) >= abs(vx[1]) + abs(vy[0]):
        return nx, ny
    return ny, nx


def _fullboard_is_rot90(H, cx_mm=0.0, cy_mm=0.0):
    """判斷全板變換矩陣 H 是否將 CAD X/Y 軸在影像上旋轉約 90°（CAD +X 沿影像垂直方向）。"""
    p0x, p0y = project_fullboard_point(H, cx_mm, cy_mm)
    px1, py1 = project_fullboard_point(H, cx_mm + 1.0, cy_mm)
    px2, py2 = project_fullboard_point(H, cx_mm, cy_mm + 1.0)
    vx = (px1 - p0x, py1 - p0y)
    vy = (px2 - p0x, py2 - p0y)
    return (abs(vx[1]) + abs(vy[0])) > (abs(vx[0]) + abs(vy[1]))


def _solve_least_squares_affine(src, dst):
    """對 3 點以上控制點求解最小平方法 6-DOF 仿射矩陣（完全無透視梯形變形，避免最上排 PIXEL 比例跑掉）。"""
    n = len(src)
    A = np.zeros((2 * n, 6), dtype=np.float64)
    b = np.zeros(2 * n, dtype=np.float64)
    for i in range(n):
        gx, gy = float(src[i, 0]), float(src[i, 1])
        A[2 * i, 0:3] = [gx, gy, 1.0]
        b[2 * i] = float(dst[i, 0])
        A[2 * i + 1, 3:6] = [gx, gy, 1.0]
        b[2 * i + 1] = float(dst[i, 1])
    params, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    return np.array([
        [params[0], params[1], params[2]],
        [params[3], params[4], params[5]],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)


def estimate_initial_fullboard_transform(rows, img, flip_x=False, flip_y=True, rot90=False):
    """尚未標定任何點位前，自動將全板座標外框對齊至右側畫布的板面區域，讓浮動呼吸點位立即顯示。"""
    if not rows or img is None:
        return None
    bx0, by0, bx1, by1 = detect_board_bbox_on_image(img)
    gxs = [r["gx"] for r in rows]
    gys = [r["gy"] for r in rows]
    min_x, max_x = min(gxs), max(gxs)
    min_y, max_y = min(gys), max(gys)

    # CAD 4 個外框角點：(min_x, max_y)=左上, (max_x, max_y)=右上, (min_x, min_y)=左下
    cad_pts = np.array([[min_x, max_y], [max_x, max_y], [min_x, min_y]], dtype=np.float32)
    tx0, tx1 = (bx1, bx0) if flip_x else (bx0, bx1)
    # CAD 預設 +Y 朝上，影像 +Y 朝下：flip_y=True 時 max_y 對應畫面頂部 by0
    ty_top, ty_bot = (by0, by1) if flip_y else (by1, by0)
    if not rot90:
        img_pts = np.array([[tx0, ty_top], [tx1, ty_top], [tx0, ty_bot]], dtype=np.float32)
    else:
        img_pts = np.array([[tx1, ty_top], [tx1, ty_bot], [tx0, ty_top]], dtype=np.float32)

    M = cv2.getAffineTransform(cad_pts, img_pts)
    H = np.vstack([M.astype(np.float64), [0.0, 0.0, 1.0]])
    cx_m, cy_m = (min_x + max_x) / 2.0, (min_y + max_y) / 2.0
    ppm_x, ppm_y = _extract_image_axis_ppm(H, cx_m, cy_m)
    ppm_x, ppm_y = max(1e-4, ppm_x), max(1e-4, ppm_y)
    return {
        "H": H, "ppm_x": ppm_x, "ppm_y": ppm_y,
        "errors": {}, "mean_err_px": 0.0,
        "mode": "初始預覽遮罩 (0點)", "is_preview": True,
    }


def solve_fullboard_transform(corner_bindings):
    valid = [c for c in (corner_bindings or []) if c.get("fx") is not None and c.get("fy") is not None]
    if len(valid) < 3:
        return None
    src = np.array([[c["gx"], c["gy"]] for c in valid], dtype=np.float64)
    dst = np.array([[c["fx"], c["fy"]] for c in valid], dtype=np.float64)
    H = None
    mode = ""
    if len(valid) >= 4:
        H_try, _ = cv2.findHomography(src, dst, method=0)
        use_homog = False
        if H_try is not None and np.all(np.isfinite(H_try)):
            # 檢查四個邊界角的透視分母與局部像素比例一致性，防止極端梯形畸變讓最上排／最下排 PIXEL 比例爆掉
            ws = [float((H_try @ np.array([pt[0], pt[1], 1.0]))[2]) for pt in src]
            if all(w > 1e-4 for w in ws) or all(w < -1e-4 for w in ws):
                corner_scales = []
                for pt in src:
                    sx_c, sy_c = _extract_image_axis_ppm(H_try, pt[0], pt[1])
                    if sx_c > 1e-6 and sy_c > 1e-6:
                        corner_scales.append((sx_c, sy_c))
                if len(corner_scales) == len(src):
                    xs_s = [s[0] for s in corner_scales]
                    ys_s = [s[1] for s in corner_scales]
                    rx = max(xs_s) / max(min(xs_s), 1e-9)
                    ry = max(ys_s) / max(min(ys_s), 1e-9)
                    if rx <= 1.35 and ry <= 1.35:
                        use_homog = True
        if use_homog:
            H = H_try
            mode = f"{len(valid)}點 Homography" if len(valid) > 4 else "4角 Homography"
        else:
            H = _solve_least_squares_affine(src, dst)
            mode = f"{len(valid)}點 穩健 Affine（已自動抑制最上排透視畸變）"
    else:
        H = _solve_least_squares_affine(src[:3], dst[:3])
        mode = "3點 Affine"
    if H is None or not np.all(np.isfinite(H)):
        return None
    errors = {c["name"]: float(math.hypot(*(np.array(project_fullboard_point(H, c["gx"], c["gy"])) - np.array([c["fx"], c["fy"]])))) for c in valid}
    mean_err = float(np.mean(list(errors.values())))
    cx_mm, cy_mm = float(np.mean(src[:, 0])), float(np.mean(src[:, 1]))
    ppm_x, ppm_y = _extract_image_axis_ppm(H, cx_mm, cy_mm)
    if ppm_x <= 1e-6 or ppm_y <= 1e-6:
        return None
    return {"H": H, "ppm_x": ppm_x, "ppm_y": ppm_y, "errors": errors, "mean_err_px": mean_err, "mode": mode, "is_preview": False}


def solve_fullboard_progressive(corner_bindings, base_transform=None):
    """漸進式整板 Teach-in 擬合：0點預覽 → 1點平移跟隨 → 2點縮放旋轉跟隨 → 3點仿射 → 4+點 Homography 形變拉伸。"""
    valid = [c for c in (corner_bindings or []) if c.get("fx") is not None and c.get("fy") is not None]
    if len(valid) >= 3:
        res = solve_fullboard_transform(corner_bindings)
        if res is not None:
            return res
    if base_transform is None:
        return None
    H_base = base_transform["H"]
    if len(valid) == 0:
        return dict(base_transform)
    if len(valid) == 1:
        c0 = valid[0]
        p0x, p0y = project_fullboard_point(H_base, c0["gx"], c0["gy"])
        T = np.array([[1.0, 0.0, c0["fx"] - p0x], [0.0, 1.0, c0["fy"] - p0y], [0.0, 0.0, 1.0]], dtype=np.float64)
        H = T @ H_base
        return {
            "H": H, "ppm_x": base_transform["ppm_x"], "ppm_y": base_transform["ppm_y"],
            "errors": {c0["name"]: 0.0}, "mean_err_px": 0.0,
            "mode": "1點平移跟隨（請續拉其餘角點）", "is_preview": True,
        }
    # len(valid) == 2：計算 2 點相似變換（平移 + 縮放 + 旋轉）疊加於初始遮罩
    c0, c1 = valid[0], valid[1]
    p0 = np.array(project_fullboard_point(H_base, c0["gx"], c0["gy"]), dtype=np.float64)
    p1 = np.array(project_fullboard_point(H_base, c1["gx"], c1["gy"]), dtype=np.float64)
    q0 = np.array([c0["fx"], c0["fy"]], dtype=np.float64)
    q1 = np.array([c1["fx"], c1["fy"]], dtype=np.float64)
    vp, vq = p1 - p0, q1 - q0
    lp, lq = float(np.linalg.norm(vp)), float(np.linalg.norm(vq))
    if lp > 1e-6 and lq > 1e-6:
        scale = lq / lp
        ang = math.atan2(vq[1], vq[0]) - math.atan2(vp[1], vp[0])
        ca, sa = scale * math.cos(ang), scale * math.sin(ang)
        R = np.array([[ca, -sa], [sa, ca]], dtype=np.float64)
        t = q0 - R @ p0
        S = np.array([[ca, -sa, t[0]], [sa, ca, t[1]], [0.0, 0.0, 1.0]], dtype=np.float64)
        H = S @ H_base
        ppm_x = base_transform["ppm_x"] * scale
        ppm_y = base_transform["ppm_y"] * scale
    else:
        T = np.array([[1.0, 0.0, q0[0] - p0[0]], [0.0, 1.0, q0[1] - p0[1]], [0.0, 0.0, 1.0]], dtype=np.float64)
        H = T @ H_base
        ppm_x, ppm_y = base_transform["ppm_x"], base_transform["ppm_y"]
    errs = {c["name"]: float(math.hypot(*(np.array(project_fullboard_point(H, c["gx"], c["gy"])) - np.array([c["fx"], c["fy"]])))) for c in valid}
    return {
        "H": H, "ppm_x": ppm_x, "ppm_y": ppm_y,
        "errors": errs, "mean_err_px": float(np.mean(list(errs.values()))),
        "mode": "2點縮放旋轉跟隨（請續拉第3、4點）", "is_preview": True,
    }


# ---------------- 板序、陣列、座標轉換、Teach-in 與幾何 ----------------
def normalize_block_cols(cols, blocks, block_cols=None):
    """回傳長度為 blocks 的各 Block X 欄數清單（由左至右），相容舊版均分設定。"""
    blocks = max(1, int(blocks or 1))
    cols = max(1, int(cols or 1))
    if block_cols is not None and len(block_cols) > 0:
        parsed = []
        for x in block_cols:
            try:
                v = int(x)
                if v > 0:
                    parsed.append(v)
            except Exception:
                pass
        if len(parsed) == blocks:
            return parsed
        if parsed:
            if len(parsed) > blocks:
                return parsed[:blocks]
            last_v = parsed[-1]
            return parsed + [last_v] * (blocks - len(parsed))
    if blocks == 1:
        return [cols]
    cpb = max(1, cols // blocks)
    if cols >= blocks:
        return [cpb] * (blocks - 1) + [cols - cpb * (blocks - 1)]
    return [1] * blocks


def unit_numbering(rows, cols, blocks, start_corner, col_first, serpentine, mirror, block_continuous, block_cols=None):
    bcols_list = normalize_block_cols(cols, blocks, block_cols)
    blocks = len(bcols_list)
    cols = sum(bcols_list)
    from_right = start_corner.startswith("R")
    from_bottom = start_corner.endswith("B")
    if mirror:
        from_right = not from_right
    col_order = list(range(cols - 1, -1, -1)) if from_right else list(range(cols))
    row_order = list(range(rows - 1, -1, -1)) if from_bottom else list(range(rows))
    block_ids = [b for b, cnt in enumerate(bcols_list) for _ in range(cnt)]
    blocks_in_order = []
    for c in col_order:
        b = block_ids[c]
        if b not in blocks_in_order:
            blocks_in_order.append(b)
    out, n = {}, 0
    for b in blocks_in_order:
        if not block_continuous:
            n = 0
        bcols = [c for c in col_order if block_ids[c] == b]
        if col_first:
            for k, c in enumerate(bcols):
                ro = row_order if (not serpentine or k % 2 == 0) else row_order[::-1]
                for r in ro:
                    n += 1
                    out[(r, c)] = n
        else:
            for k, r in enumerate(row_order):
                co = bcols if (not serpentine or k % 2 == 0) else bcols[::-1]
                for c in co:
                    n += 1
                    out[(r, c)] = n
    return out


def _runs(profile, thr, min_len):
    on = profile > thr
    runs, s = [], None
    for i, v in enumerate(on):
        if v and s is None:
            s = i
        if not v and s is not None:
            if i - s >= min_len:
                runs.append((s, i))
            s = None
    if s is not None and len(on) - s >= min_len:
        runs.append((s, len(on)))
    return runs


def _merge(runs, gap):
    out = []
    for r in runs:
        if out and r[0] - out[-1][1] < gap:
            out[-1] = (out[-1][0], r[1])
        else:
            out.append(r)
    return out


def _pick(runs, n):
    if len(runs) == n:
        return runs
    if len(runs) < n:
        return None
    return sorted(sorted(runs, key=lambda r: r[1] - r[0], reverse=True)[:n])


def detect_grid(img, rows, cols, roi=None):
    g = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if roi is not None:
        x0, y0, x1, y1 = [int(round(v)) for v in roi]
        x0, x1 = sorted((max(0, x0), min(g.shape[1], x1)))
        y0, y1 = sorted((max(0, y0), min(g.shape[0], y1)))
        if x1 - x0 < 10 or y1 - y0 < 10:
            return None
        g = g[y0:y1, x0:x1]
        ox, oy = x0, y0
    else:
        ox, oy = 0, 0
    g = cv2.GaussianBlur(g, (5, 5), 0)
    bg = np.percentile(g, 5)
    t = max(bg + 12, np.percentile(g, 50) * 0.5)
    b = (g > t).astype(np.float32)
    H, W = b.shape
    if H == 0 or W == 0:
        return None
    colp = b.sum(axis=0) / H

    def find(profile, n, total):
        pmax = float(profile.max()) if len(profile) else 0.0
        if pmax <= 0:
            return None
        best = None
        for frac in (0.03, 0.05, 0.08, 0.12, 0.18, 0.25, 0.35, 0.5, 0.6):
            runs = _merge(_runs(profile, pmax * frac, max(3, total // max(1, n * 8))), max(2, total // max(1, n * 80)))
            if len(runs) < n:
                continue
            cand = _pick(runs, n)
            if not cand:
                continue
            lens = [r[1] - r[0] for r in cand]
            cv = float(np.std(lens) / max(1e-6, np.mean(lens)))
            if len(runs) == n and cv < 0.2:
                return cand
            if best is None or cv < best[0]:
                best = (cv, cand)
        return best[1] if best else None

    cs = find(colp, cols, W)
    if cs is None:
        return None
    sub = b[:, cs[0][0]:cs[-1][1]]
    if sub.shape[1] == 0:
        return None
    rs = find(sub.sum(axis=1) / sub.shape[1], rows, H)
    if rs is None:
        return None
    return [(a + ox, b_ + ox) for a, b_ in cs], [(a + oy, b_ + oy) for a, b_ in rs]


def transform_coord_mm(xmm, ymm, coord_cfg):
    x, y = float(xmm), float(ymm)
    if coord_cfg.get("rot90"):
        x, y = -y, x
    if coord_cfg.get("flip_x"):
        x = -x
    if coord_cfg.get("flip_y"):
        y = -y
    return x + float(coord_cfg.get("off_x", 0.0)), y + float(coord_cfg.get("off_y", 0.0))


def comp_center_px(urect, xmm, ymm, ppm_x, ppm_y, coord_cfg):
    ox, oy, w, h = urect
    x, y = transform_coord_mm(xmm, ymm, coord_cfg)
    origin = coord_cfg.get("origin", "center")
    if origin == "center":
        return ox + w / 2.0 + x * ppm_x, oy + h / 2.0 - y * ppm_y
    if origin == "lb":
        return ox + x * ppm_x, oy + h - y * ppm_y
    return ox + x * ppm_x, oy + y * ppm_y


def px_to_local_mm(urect, px, py, ppm_x, ppm_y, origin="center"):
    ox, oy, w, h = urect
    if origin == "center":
        return (px - (ox + w / 2.0)) / ppm_x, ((oy + h / 2.0) - py) / ppm_y
    if origin == "lb":
        return (px - ox) / ppm_x, ((oy + h) - py) / ppm_y
    return (px - ox) / ppm_x, (py - oy) / ppm_y


def solve_teach_in(
    anchors, urect, ppm_x, ppm_y, coord_rows, unit_key,
    origin="center", cur_cfg=None, auto_orient=True, refine_scale=True,
    scale_unconstrained=False, has_unit_rect=True, img_shape=None,
):
    if not coord_rows or ppm_x <= 0 or ppm_y <= 0:
        return None
    k = UNIT_TO_MM.get(unit_key, 0.001)
    row_map = {r["ref"]: (r["x"] * k, r["y"] * k) for r in coord_rows}
    valid_anchors = [a for a in (anchors or []) if a.get("ref") in row_map]
    if not valid_anchors:
        return None
    ox, oy, w, h = urect
    cur_tuple = (
        bool((cur_cfg or {}).get("rot90", False)),
        bool((cur_cfg or {}).get("flip_x", False)),
        bool((cur_cfg or {}).get("flip_y", False)),
    )
    # 尚未框選首顆外框且僅有 1 顆錨點時，只做純平移不任意翻轉，待拉完第 2 顆再自動判定方向與比例尺
    if (not auto_orient) or (len(valid_anchors) == 1 and not has_unit_rect):
        candidates = [cur_tuple]
    else:
        candidates = [(r90, fx, fy) for r90 in (False, True) for fx in (False, True) for fy in (False, True)]

    best = None
    for r90, fx, fy in candidates:
        base_cfg = {"rot90": r90, "flip_x": fx, "flip_y": fy, "off_x": 0.0, "off_y": 0.0, "origin": origin}
        t_pts = [transform_coord_mm(*row_map[a["ref"]], base_cfg) for a in valid_anchors]
        f_pts = [(float(a["fx"]), float(a["fy"])) for a in valid_anchors]

        cand_px, cand_py = float(ppm_x), float(ppm_y)
        refined_x = refined_y = False
        if refine_scale and len(valid_anchors) >= 2:
            y_sign = 1.0 if origin == "lt" else -1.0
            num_x = den_x = num_y = den_y = 0.0
            num_iso = den_iso = 0.0
            min_span = 0.2 if scale_unconstrained else 0.5
            for i in range(len(valid_anchors)):
                for j in range(i + 1, len(valid_anchors)):
                    dtx, dty = t_pts[j][0] - t_pts[i][0], t_pts[j][1] - t_pts[i][1]
                    dfx, dfy = f_pts[j][0] - f_pts[i][0], (f_pts[j][1] - f_pts[i][1]) * y_sign
                    num_iso += dtx * dfx + dty * dfy
                    den_iso += dtx * dtx + dty * dty
                    if abs(dtx) >= min_span:
                        num_x += dtx * dfx
                        den_x += dtx * dtx
                    if abs(dty) >= min_span:
                        num_y += dty * dfy
                        den_y += dty * dty

            if scale_unconstrained:
                if den_iso <= 1e-6 or num_iso <= 0:
                    continue
                ppm_iso = float(num_iso / den_iso)
                if not (0.5 <= ppm_iso <= 5000.0):
                    continue
                if den_x > 0 and den_y > 0:
                    if num_x <= 0 or num_y <= 0:
                        continue
                    cpx, cpy = float(num_x / den_x), float(num_y / den_y)
                    if not (0.5 <= cpx <= 5000.0 and 0.5 <= cpy <= 5000.0):
                        continue
                    aspect = cpx / max(cpy, 1e-6)
                    if aspect < 0.4 or aspect > 2.5:
                        continue
                    cand_px, cand_py = cpx, cpy
                    refined_x = refined_y = True
                elif den_x > 0:
                    if num_x <= 0:
                        continue
                    cpx = float(num_x / den_x)
                    if not (0.5 <= cpx <= 5000.0):
                        continue
                    cand_px = cand_py = cpx
                    refined_x = refined_y = True
                elif den_y > 0:
                    if num_y <= 0:
                        continue
                    cpy = float(num_y / den_y)
                    if not (0.5 <= cpy <= 5000.0):
                        continue
                    cand_px = cand_py = cpy
                    refined_x = refined_y = True
                else:
                    cand_px = cand_py = ppm_iso
                    refined_x = refined_y = True
            else:
                if den_x > 0 and num_x > 0 and 0.3 * ppm_x <= (num_x / den_x) <= 3.0 * ppm_x:
                    cand_px, refined_x = float(num_x / den_x), True
                if den_y > 0 and num_y > 0 and 0.3 * ppm_y <= (num_y / den_y) <= 3.0 * ppm_y:
                    cand_py, refined_y = float(num_y / den_y), True

        dxs, dys = [], []
        for (tx, ty), (afx, afy) in zip(t_pts, f_pts):
            target_x, target_y = px_to_local_mm(urect, afx, afy, cand_px, cand_py, origin)
            dxs.append(target_x - tx)
            dys.append(target_y - ty)
        off_x, off_y = float(np.mean(dxs)), float(np.mean(dys))
        cand_cfg = {"rot90": r90, "flip_x": fx, "flip_y": fy, "off_x": off_x, "off_y": off_y, "origin": origin}

        err_map = {}
        for a in valid_anchors:
            px, py = comp_center_px(urect, *row_map[a["ref"]], cand_px, cand_py, cand_cfg)
            err_map[a["ref"]] = float(math.hypot(px - a["fx"], py - a["fy"]))
        mean_err = float(np.mean(list(err_map.values())))

        if has_unit_rect:
            bx0, by0, bx1, by1 = ox, oy, ox + w, oy + h
        elif img_shape is not None:
            bx0, by0, bx1, by1 = 0.0, 0.0, float(img_shape[1]), float(img_shape[0])
        else:
            bx0 = by0 = bx1 = by1 = None

        inside, out_dist = 0, 0.0
        min_px = min_py = float("inf")
        max_px = max_py = float("-inf")
        for r in coord_rows:
            px, py = comp_center_px(urect, r["x"] * k, r["y"] * k, cand_px, cand_py, cand_cfg)
            if px < min_px:
                min_px = px
            if px > max_px:
                max_px = px
            if py < min_py:
                min_py = py
            if py > max_py:
                max_py = py
            if bx0 is None or (bx0 <= px <= bx1 and by0 <= py <= by1):
                inside += 1
            else:
                out_dist += math.hypot(max(bx0 - px, 0.0, px - bx1), max(by0 - py, 0.0, py - by1))
        inside_ratio = inside / max(1, len(coord_rows))
        comp_bbox = (
            (min_px, min_py, max(max_px - min_px, 1.0), max(max_py - min_py, 1.0))
            if math.isfinite(min_px) else None
        )
        same_bonus = 0.0 if (r90, fx, fy) == cur_tuple else 0.05
        is_mirror = (bool(fx) != bool(fy))
        mirror_pen = (120.0 if len(valid_anchors) <= 2 else 15.0) if is_mirror else 0.0
        if scale_unconstrained:
            scale_pen = abs(math.log(max(cand_px, 1e-6) / max(cand_py, 1e-6))) * 150.0
        else:
            scale_pen = (abs(cand_px / ppm_x - 1.0) + abs(cand_py / ppm_y - 1.0)) * 20.0
        loss = (
            mean_err + (1.0 - inside_ratio) * 200.0 + (out_dist / max(1, len(coord_rows))) * 0.2 + scale_pen + mirror_pen + same_bonus
            if len(valid_anchors) >= 2
            else (1.0 - inside_ratio) * 500.0 + (out_dist / max(1, len(coord_rows))) * 0.5 + mirror_pen + same_bonus
        )
        if has_unit_rect:
            fit_score = round((inside_ratio * 0.65 + max(0.0, 1.0 - mean_err / 25.0) * 0.35) * 100.0, 1)
        else:
            fit_score = round((inside_ratio * 0.40 + max(0.0, 1.0 - mean_err / 25.0) * 0.60) * 100.0, 1)
        if best is None or loss < best[0]:
            best = (loss, {
                "rot90": r90, "flip_x": fx, "flip_y": fy, "off_x": off_x, "off_y": off_y,
                "ppm_x": cand_px, "ppm_y": cand_py, "scale_refined": bool(refined_x or refined_y),
                "anchor_errors_px": err_map, "mean_err_px": mean_err,
                "inside_count": inside, "total_count": len(coord_rows),
                "inside_ratio": inside_ratio, "fit_score": fit_score,
                "comp_bbox": comp_bbox,
            })
    return best[1] if best else None


class Geometry:
    def __init__(self, recipe, ppm_x, ppm_y, box=None, grid=None, unit_anchor=None):
        p = recipe["panel"]
        self.rows = int(p["rows"])
        self.blocks = max(1, int(p["blocks"]))
        self.block_cols = normalize_block_cols(int(p["cols"]), self.blocks, p.get("block_cols"))
        self.blocks = len(self.block_cols)
        self.cols = sum(self.block_cols)
        self.col_to_block = [b for b, cnt in enumerate(self.block_cols) for _ in range(cnt)]
        self.cpb = self.block_cols[0]
        self.unit_w = float(p["unit_w"])
        self.unit_h = float(p["unit_h"])
        self.block_anchors = list(p.get("block_anchors", []))
        self.ppm_x = float(ppm_x)
        self.ppm_y = float(ppm_y)
        if self.ppm_x <= 0 or self.ppm_y <= 0:
            raise ValueError("比例尺 ppm_x / ppm_y 必須大於 0")
        self.ppm = (self.ppm_x + self.ppm_y) / 2.0
        self.grid = grid
        self.box_in = box
        self.unit_anchor = unit_anchor
        wpx, hpx = self.unit_w * self.ppm_x, self.unit_h * self.ppm_y

        if grid is not None:
            cs, rs = grid
            if len(cs) != self.cols or len(rs) != self.rows:
                raise ValueError("自動偵測陣列尺寸與目前設定不一致，請重新偵測")
            self.ccent = [(c[0] + c[1]) / 2.0 for c in cs]
            self.rcent = [(r[0] + r[1]) / 2.0 for r in rs]
        elif unit_anchor is not None:
            # 由單顆基準框 + 單顆 Pitch X / Y 直接展開整個陣列（含多 Block 不等排數與 Block 錨點）
            ux0, uy0, uw_px, uh_px = unit_anchor["rect"]
            ucx = float(ux0) + float(uw_px) / 2.0
            ucy = float(uy0) + float(uh_px) / 2.0
            ref_r, ref_c = unit_anchor.get("ref_rc", (0, 0))
            ref_r = max(0, min(self.rows - 1, int(ref_r)))
            ref_c = max(0, min(self.cols - 1, int(ref_c)))
            px_mm = float(unit_anchor.get("pitch_x_mm") or 0.0)
            py_mm = float(unit_anchor.get("pitch_y_mm") or 0.0)
            ppx = (px_mm if px_mm > 1e-6 else self.unit_w) * self.ppm_x
            ppy = (py_mm if py_mm > 1e-6 else self.unit_h) * self.ppm_y
            bg_px = max(0.0, float(unit_anchor.get("block_gap_mm") or 0.0)) * self.ppm_x

            self.rcent = [ucy + (r - ref_r) * ppy for r in range(self.rows)]

            ref_b = self.col_to_block[ref_c]
            b_start_col = [sum(self.block_cols[:b]) for b in range(self.blocks)]
            ref_in_b = ref_c - b_start_col[ref_b]

            if self.blocks > 1 and len(self.block_anchors) >= 2:
                sorted_ba = sorted(self.block_anchors, key=lambda pt: pt[0])
                K = min(len(sorted_ba), self.blocks)
                ba_xs = [float(pt[0]) for pt in sorted_ba[:K]]
                S_k = sum(self.block_cols[1:K])
                G_k = max(1, K - 1)
                mean_rib_gap = max(0.0, ((ba_xs[K - 1] - ba_xs[0]) - S_k * ppx) / float(G_k))
                last_cx_ref = ucx + (self.block_cols[ref_b] - 1 - ref_in_b) * ppx
                last_cx = [None] * self.blocks
                if ref_b < K:
                    for b in range(K):
                        last_cx[b] = last_cx_ref + (ba_xs[b] - ba_xs[ref_b])
                    for b in range(K, self.blocks):
                        last_cx[b] = last_cx[b - 1] + self.block_cols[b] * ppx + mean_rib_gap
                else:
                    last_cx[ref_b] = last_cx_ref
                    for b in range(ref_b - 1, -1, -1):
                        last_cx[b] = last_cx[b + 1] - self.block_cols[b + 1] * ppx - mean_rib_gap
                    for b in range(ref_b + 1, self.blocks):
                        last_cx[b] = last_cx[b - 1] + self.block_cols[b] * ppx + mean_rib_gap
                self.ccent = []
                for b, n_b in enumerate(self.block_cols):
                    cx_last = last_cx[b]
                    for in_b in range(n_b):
                        self.ccent.append(cx_last - (n_b - 1 - in_b) * ppx)
            else:
                self.ccent = [
                    ucx + (c - ref_c) * ppx + (self.col_to_block[c] - ref_b) * bg_px
                    for c in range(self.cols)
                ]
        elif box is not None:
            x0, y0, x1, y1 = box
            x0, x1 = sorted((float(x0), float(x1)))
            y0, y1 = sorted((float(y0), float(y1)))
            if self.blocks > 1 and len(self.block_anchors) >= 2:
                sorted_ba = sorted(self.block_anchors, key=lambda pt: pt[0])
                K = min(len(sorted_ba), self.blocks)
                ba_xs = [float(pt[0]) for pt in sorted_ba[:K]]
                W_all = (x1 - x0) - wpx
                S_all = self.cols - 1
                G_all = self.blocks - 1
                S_k = sum(self.block_cols[1:K])
                G_k = K - 1
                W_k = ba_xs[K - 1] - ba_xs[0]

                ppx = None
                denom = G_k * S_all - G_all * S_k
                numer = G_k * W_all - G_all * W_k
                if denom > 0 and numer > 1e-3:
                    ppx = numer / float(denom)
                elif K >= 3 and len(set(self.block_cols[1:K])) >= 2:
                    ns = np.array(self.block_cols[1:K], dtype=float)
                    ds = np.diff(ba_xs)
                    var_n = float(np.var(ns))
                    if var_n > 1e-9:
                        cand = float(np.cov(ns, ds, bias=True)[0, 1] / var_n)
                        if cand > 1e-3:
                            ppx = cand

                if ppx is None or ppx <= 1e-3:
                    upper_bounds = [
                        (ba_xs[b] - ba_xs[b - 1]) / float(self.block_cols[b])
                        for b in range(1, K)
                        if (ba_xs[b] - ba_xs[b - 1]) > 1e-3
                    ]
                    ub = min(upper_bounds) if upper_bounds else 0.0
                    if ub > 1e-3:
                        ppx = min(wpx, ub) if wpx <= ub else ub
                    else:
                        ppx = W_all / max(1, S_all) if S_all > 0 else 0.0

                mean_rib_gap = max(0.0, (W_k - S_k * ppx) / max(1, G_k))
                last_cx = []
                last_cx_0 = x0 + wpx / 2.0 + (self.block_cols[0] - 1) * ppx
                for b in range(self.blocks):
                    if b < K:
                        last_cx.append(last_cx_0 + (ba_xs[b] - ba_xs[0]))
                    else:
                        last_cx.append(last_cx[b - 1] + self.block_cols[b] * ppx + mean_rib_gap)

                self.ccent = []
                for b, n_b in enumerate(self.block_cols):
                    cx_last = last_cx[b]
                    for in_b in range(n_b):
                        self.ccent.append(cx_last - (n_b - 1 - in_b) * ppx)
            else:
                ppx = ((x1 - x0) - wpx) / (self.cols - 1) if self.cols > 1 else 0.0
                self.ccent = [x0 + wpx / 2.0 + c * ppx for c in range(self.cols)]
            ppy = ((y1 - y0) - hpx) / (self.rows - 1) if self.rows > 1 else 0.0
            self.rcent = [y0 + hpx / 2.0 + r * ppy for r in range(self.rows)]
        else:
            raise ValueError("必須提供 grid、unit_anchor 或 box")

        if self.cols > 1:
            intra_diffs = [
                self.ccent[c + 1] - self.ccent[c]
                for c in range(self.cols - 1)
                if self.col_to_block[c] == self.col_to_block[c + 1]
            ]
            self.pitch_x = float(np.median(intra_diffs if intra_diffs else list(np.diff(self.ccent)))) / self.ppm_x
        else:
            self.pitch_x = self.unit_w
        self.pitch_y = float(np.median(np.diff(self.rcent))) / self.ppm_y if self.rows > 1 else self.unit_h
        self.x0 = self.ccent[0] - wpx / 2.0
        self.y0 = self.rcent[0] - hpx / 2.0
        self.total_w_mm = (self.ccent[-1] + wpx / 2.0 - self.x0) / self.ppm_x
        self.total_h_mm = (self.rcent[-1] + hpx / 2.0 - self.y0) / self.ppm_y

    def box(self):
        return [self.x0, self.y0, self.x0 + self.total_w_mm * self.ppm_x, self.y0 + self.total_h_mm * self.ppm_y]

    def unit_rect(self, r, c):
        w, h = self.unit_w * self.ppm_x, self.unit_h * self.ppm_y
        return (self.ccent[c] - w / 2.0, self.rcent[r] - h / 2.0, w, h)

    def comp_center(self, urect, xmm, ymm, coord_cfg):
        return comp_center_px(urect, xmm, ymm, self.ppm_x, self.ppm_y, coord_cfg)


def classify_measure(dx, dy):
    adx, ady = abs(float(dx)), abs(float(dy))
    if adx >= 8.0 * ady:
        return "X"
    if ady >= 8.0 * adx:
        return "Y"
    return "D"


def solve_scale(measures):
    xs, ys, diag = [], [], []
    tilt_warn = 0
    for m in measures:
        mm_val = m.get("mm")
        if mm_val is None or str(mm_val).strip() == "":
            continue
        try:
            mm = float(mm_val)
        except Exception:
            continue
        dx, dy = abs(float(m.get("dx", 0.0))), abs(float(m.get("dy", 0.0)))
        dist = math.hypot(dx, dy)
        if mm <= 0 or dist < 1e-6:
            continue
        axis = str(m.get("axis", "")).upper().strip()
        if axis == "X":
            xs.append(dist / mm)
            if dy > dx * 0.27:
                tilt_warn += 1
        elif axis == "Y":
            ys.append(dist / mm)
            if dx > dy * 0.27:
                tilt_warn += 1
        else:
            kind = classify_measure(dx, dy)
            if kind == "X":
                xs.append(dist / mm)
            elif kind == "Y":
                ys.append(dist / mm)
            else:
                diag.append((dx, dy, mm))

    px = float(np.mean(xs)) if xs else None
    py = float(np.mean(ys)) if ys else None
    notes = []
    if diag and (px is None or py is None):
        if px is not None and py is None:
            s = [dy / math.sqrt(mm ** 2 - (dx / px) ** 2) for dx, dy, mm in diag if mm ** 2 - (dx / px) ** 2 > 1e-9]
            if s:
                py = float(np.mean(s))
        elif py is not None and px is None:
            s = [dx / math.sqrt(mm ** 2 - (dy / py) ** 2) for dx, dy, mm in diag if mm ** 2 - (dy / py) ** 2 > 1e-9]
            if s:
                px = float(np.mean(s))
        else:
            px = py = float(np.mean([math.hypot(dx, dy) / mm for dx, dy, mm in diag]))
    if px is None and py is None:
        return None
    if px is None:
        px = py
        notes.append("尚未定義 X 軸，暫以 Y 軸同值估算")
    elif py is None:
        py = px
        notes.append("尚未定義 Y 軸，暫以 X 軸同值估算")
    if tilt_warn:
        notes.append(f"有 {tilt_warn} 筆標註線明顯傾斜（>15°）")
    return float(px), float(py), "；".join(notes)


# ---------------- 多點大板／小板對位 ----------------
def extract_channel_image(img, channel="gray"):
    if img is None or img.size == 0:
        return None
    ch = str(channel or "gray")
    ch_u = ch.upper()
    if img.ndim == 2:
        g_u8 = img.astype(np.uint8)
        if ch_u == "DARK_GAMMA":
            lut = np.clip(((np.arange(256, dtype=np.float32) / 255.0) ** 0.38) * 255.0, 0, 255).astype(np.uint8)
            return cv2.LUT(g_u8, lut)
        if ch_u == "DARKFIELD":
            gf = g_u8.astype(np.float32)
            dog = np.abs(cv2.GaussianBlur(gf, (0, 0), 0.9) - cv2.GaussianBlur(gf, (0, 0), 2.8))
            hi = max(18.0, float(np.percentile(dog, 98.5)))
            return np.clip((dog / hi) * 255.0, 0, 255).astype(np.uint8)
        return g_u8
    b, g, r = cv2.split(img)
    if ch_u == "R":
        return r
    if ch_u == "G":
        return g
    if ch_u == "B":
        return b
    if ch_u == "R-G":
        return np.clip(r.astype(np.int16) - g.astype(np.int16) + 128, 0, 255).astype(np.uint8)
    if ch_u == "B-R":
        return np.clip(b.astype(np.int16) - r.astype(np.int16) + 128, 0, 255).astype(np.uint8)
    if ch_u == "V":
        return cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[:, :, 2]
    if ch_u == "NO_GREEN":
        # 去綠漆光：壓黑暗綠防焊漆與綠銅線，凸顯銀帽／金點／元件本體
        bf, gf, rf = b.astype(np.float32), g.astype(np.float32), r.astype(np.float32)
        raw = np.maximum(rf, bf) - 0.85 * gf
        return np.clip(raw * 1.8 + 40.0, 0.0, 255.0).astype(np.uint8)
    if ch_u == "CYAN_CAP":
        # 青銀帽光：保留冷白銀帽與青綠特徵，抑制暖橘／銅色焊盤
        bf, gf, rf = b.astype(np.float32), g.astype(np.float32), r.astype(np.float32)
        raw = 0.5 * (gf + bf) - 0.72 * rf
        return np.clip(raw * 2.0 + 48.0, 0.0, 255.0).astype(np.uint8)
    if ch_u == "GOLD_PAD":
        # 黃銅金點光：凸顯金色對位點、橘黃銅焊盤與棕黃電容本體，同時壓暗綠漆底板與白反光
        bf, gf, rf = b.astype(np.float32), g.astype(np.float32), r.astype(np.float32)
        raw = 0.65 * rf + 0.35 * gf - 0.90 * bf
        return np.clip(raw * 1.45 + 8.0, 0.0, 255.0).astype(np.uint8)
    if ch_u == "SPEC_FREE":
        # 偏光去眩光：雙色反射模型壓縮爆白鏡面眩光，融合眩光不變量 chroma=(max-min)
        bf, gf, rf = b.astype(np.float32), g.astype(np.float32), r.astype(np.float32)
        mx = np.maximum(np.maximum(rf, gf), bf)
        mn = np.minimum(np.minimum(rf, gf), bf)
        chroma = mx - mn
        L_f = cv2.cvtColor(img, cv2.COLOR_BGR2Lab)[:, :, 0].astype(np.float32)
        L_comp = np.where(L_f > 165.0, 165.0 + (L_f - 165.0) * 0.25, L_f)
        out = 0.62 * L_comp + 0.78 * chroma
        return np.clip(out, 0.0, 255.0).astype(np.uint8)
    if ch_u == "DARK_GAMMA":
        # 暗場極致提亮：強力拉抬暗部 Gamma(0.38) 揭示黑體 IC、暗電感邊界與淡雷雕
        g_u8 = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        lut = np.clip(((np.arange(256, dtype=np.float32) / 255.0) ** 0.38) * 255.0, 0, 255).astype(np.uint8)
        boosted = cv2.LUT(g_u8, lut)
        clahe = cv2.createCLAHE(clipLimit=2.4, tileGridSize=(4, 4))
        return clahe.apply(boosted)
    if ch_u == "DARKFIELD":
        # 同軸暗場浮雕邊緣(DoG)：模擬低角暗場環光，壓黑平坦底板並點亮邊框、雷雕字與凹點 PIN1
        g_u8 = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        lut = np.clip(((np.arange(256, dtype=np.float32) / 255.0) ** 0.55) * 255.0, 0, 255).astype(np.uint8)
        gf = cv2.LUT(g_u8, lut).astype(np.float32)
        dog = np.abs(cv2.GaussianBlur(gf, (0, 0), 0.9) - cv2.GaussianBlur(gf, (0, 0), 2.8))
        hi = max(18.0, float(np.percentile(dog, 98.5)))
        return np.clip((dog / hi) * 255.0, 0.0, 255.0).astype(np.uint8)
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def preprocess_align_image(img, channel="gray", binarize=False, bin_mode="manual", bin_thr=128):
    gray = extract_channel_image(img, channel)
    if gray is None or not binarize:
        return gray
    thr = max(0, min(255, int(bin_thr)))
    if bin_mode == "otsu":
        return cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
    if bin_mode == "otsu_inv":
        return cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
    if bin_mode == "manual_inv":
        return cv2.threshold(gray, thr, 255, cv2.THRESH_BINARY_INV)[1]
    return cv2.threshold(gray, thr, 255, cv2.THRESH_BINARY)[1]


def analyze_rgb_lighting(patch):
    if patch is None or patch.size == 0:
        return {"mean_rgb": (0.0, 0.0, 0.0), "best_channel": "gray", "contrasts": {}}
    if patch.ndim == 2:
        m = float(np.mean(patch))
        return {"mean_rgb": (m, m, m), "best_channel": "gray", "contrasts": {"gray": float(np.std(patch))}}
    mean_b, mean_g, mean_r = [float(np.mean(patch[:, :, i])) for i in range(3)]
    contrasts = {}
    for key, _ in RGB_CHANNELS:
        ch_img = extract_channel_image(patch, key)
        p5, p95 = np.percentile(ch_img, [5, 95])
        contrasts[key] = round(float(np.std(ch_img)) * 0.6 + float(p95 - p5) * 0.4, 2)
    return {
        "mean_rgb": (round(mean_r, 1), round(mean_g, 1), round(mean_b, 1)),
        "best_channel": max(contrasts.items(), key=lambda kv: kv[1])[0],
        "contrasts": contrasts,
    }


def locate_align_mark(img, template, search_roi, cfg):
    if img is None or template is None or template.size == 0:
        return {"ok": False, "score": -1.0, "cx": 0.0, "cy": 0.0, "rect": (0, 0, 0, 0), "msg": "缺少影像或樣板"}
    H, W = img.shape[:2]
    x0, y0, x1, y1 = [int(round(v)) for v in search_roi]
    if x0 > x1:
        x0, x1 = x1, x0
    if y0 > y1:
        y0, y1 = y1, y0
    x0, x1 = max(0, min(W, x0)), max(0, min(W, x1))
    y0, y1 = max(0, min(H, y0)), max(0, min(H, y1))
    th, tw = template.shape[:2]
    if x1 - x0 < tw or y1 - y0 < th:
        return {"ok": False, "score": -1.0, "cx": 0.0, "cy": 0.0, "rect": (x0, y0, tw, th), "msg": "搜尋框超出影像或小於樣板"}
    proc_tpl = preprocess_align_image(template, cfg.get("rgb_channel", "gray"), bool(cfg.get("binarize", False)), cfg.get("bin_mode", "manual"), int(cfg.get("bin_thr", 128)))
    proc_roi = preprocess_align_image(img[y0:y1, x0:x1], cfg.get("rgb_channel", "gray"), bool(cfg.get("binarize", False)), cfg.get("bin_mode", "manual"), int(cfg.get("bin_thr", 128)))
    if proc_roi.shape[0] < proc_tpl.shape[0] or proc_roi.shape[1] < proc_tpl.shape[1]:
        return {"ok": False, "score": -1.0, "cx": 0.0, "cy": 0.0, "rect": (x0, y0, tw, th), "msg": "搜尋框小於樣板"}
    if float(np.std(proc_tpl)) < 1e-3:
        return {"ok": False, "score": 0.0, "cx": x0 + (x1 - x0) / 2.0, "cy": y0 + (y1 - y0) / 2.0, "rect": (x0, y0, tw, th), "proc_tpl": proc_tpl, "msg": "樣板二極化無對比"}
    res = cv2.matchTemplate(proc_roi, proc_tpl, cv2.TM_CCOEFF_NORMED)
    _, mx, _, loc = cv2.minMaxLoc(res)
    rx, ry = x0 + loc[0], y0 + loc[1]
    score = float(mx) if np.isfinite(mx) else 0.0
    min_sc = float(cfg.get("min_score", 0.70))
    return {"ok": score >= min_sc, "score": score, "cx": float(rx + tw / 2.0), "cy": float(ry + th / 2.0),
            "rect": (float(rx), float(ry), float(tw), float(th)), "proc_tpl": proc_tpl, "msg": "PASS" if score >= min_sc else "低於門檻"}


def combine_multi_mark_results(results):
    passed = [r for r in (results or []) if r and r.get("ok")]
    if not passed:
        return {"ok": False, "dx": 0.0, "dy": 0.0, "angle_deg": 0.0, "passed": 0, "total": len(results or []),
                "score": max((r.get("score", -1.0) for r in (results or []) if r), default=-1.0)}
    dx = float(np.mean([r["dx"] for r in passed]))
    dy = float(np.mean([r["dy"] for r in passed]))
    angle_deg = 0.0
    if len(passed) >= 2 and all(r.get("ref_xy") is not None for r in passed[:2]):
        r0, r1 = passed[0], passed[1]
        vx0, vy0 = r1["ref_xy"][0] - r0["ref_xy"][0], r1["ref_xy"][1] - r0["ref_xy"][1]
        vx1, vy1 = r1["cx"] - r0["cx"], r1["cy"] - r0["cy"]
        if math.hypot(vx0, vy0) > 5 and math.hypot(vx1, vy1) > 5:
            angle_deg = float(math.degrees(math.atan2(vy1, vx1) - math.atan2(vy0, vx0)))
    return {"ok": True, "dx": dx, "dy": dy, "angle_deg": angle_deg, "passed": len(passed), "total": len(results or []),
            "score": float(np.mean([r["score"] for r in passed]))}


def _parse_crop_val(val):
    if isinstance(val, (list, tuple)) and len(val) >= 2:
        return max(0.1, float(val[0])), max(0.1, float(val[1]))
    s = str(val).strip().lower()
    if "x" in s:
        p = s.split("x", 1)
        return max(0.1, float(p[0])), max(0.1, float(p[1]))
    v = max(0.1, float(s))
    return v, v


def adapt_box_size_for_rotation(w_mm, h_mm, src_rot_deg, tgt_rot_deg):
    """依來源位號與目標位號的 CAD 旋轉角差 Δθ 自適應換算 FOV 橘框寬高 (mm)。
    - Δθ = 0° / 180° → 維持 (w, h)
    - Δθ = 90° / 270° → 長寬自動互換 (h, w)
    - 其他任意角度（如 45°）→ 計算旋轉後外接矩形 (w|cosΔθ|+h|sinΔθ|, w|sinΔθ|+h|cosΔθ|)
    """
    w = max(0.05, float(w_mm))
    h = max(0.05, float(h_mm))
    if abs(w - h) < 1e-4:
        return round(w, 3), round(h, 3)
    ddeg = (float(tgt_rot_deg or 0.0) - float(src_rot_deg or 0.0)) % 360.0
    q = round(ddeg / 90.0) * 90.0
    if abs(ddeg - q) <= 1.0:
        if int(round(q / 90.0)) % 2 == 1:
            return round(h, 3), round(w, 3)
        return round(w, 3), round(h, 3)
    rad = math.radians(ddeg)
    c, s = abs(math.cos(rad)), abs(math.sin(rad))
    return round(w * c + h * s, 3), round(w * s + h * c, 3)


def coord_visual_rot_sign(coord_cfg):
    """回傳 CAD 正旋轉角（逆時針）映射到影像螢幕座標（+X右、+Y下）的視覺逆時針符號（+1 或 -1）。"""
    cfg = coord_cfg or {}
    parity = (1 if cfg.get("flip_x") else 0) + (1 if cfg.get("flip_y") else 0) + (1 if cfg.get("origin") == "lt" else 0)
    return -1.0 if (parity % 2 == 1) else 1.0


def coord_board_visual_rot_deg(coord_cfg):
    """回傳板面 CAD +X 軸在影像螢幕上對應的視覺逆時針角度（0 / 90 / 180 / 270 度，+X右為0°、+Y上為90°）。"""
    cfg = dict(coord_cfg or {})
    cfg["off_x"] = 0.0
    cfg["off_y"] = 0.0
    x0, y0 = comp_center_px((0.0, 0.0, 0.0, 0.0), 0.0, 0.0, 1.0, 1.0, cfg)
    x1, y1 = comp_center_px((0.0, 0.0, 0.0, 0.0), 1.0, 0.0, 1.0, 1.0, cfg)
    vx, vy = float(x1 - x0), float(y1 - y0)
    ang = math.degrees(math.atan2(-vy, vx)) % 360.0
    q = round(ang / 90.0) * 90.0
    return (q % 360.0) if abs(ang - q) <= 1.0 else ang


def rotate_offset_mm(dx_mm, dy_mm, src_rot_deg, tgt_rot_deg, coord_cfg=None, explicit_phi_deg=None):
    """將螢幕座標系中的中心偏移 (dx_mm, dy_mm)（+X右、+Y下）依來源／目標旋轉角差 Δθ 旋轉換算。"""
    dx, dy = float(dx_mm), float(dy_mm)
    if abs(dx) <= 1e-9 and abs(dy) <= 1e-9:
        return 0.0, 0.0
    if explicit_phi_deg is not None:
        phi_deg = float(explicit_phi_deg)
    else:
        ddeg = (float(tgt_rot_deg or 0.0) - float(src_rot_deg or 0.0)) % 360.0
        phi_deg = coord_visual_rot_sign(coord_cfg) * ddeg
    q = round(phi_deg / 90.0) * 90.0
    if abs(phi_deg - q) <= 1.0:
        phi_deg = q
    rad = math.radians(phi_deg)
    c, s = math.cos(rad), math.sin(rad)
    return dx * c + dy * s, -dx * s + dy * c


def rotate_patch_for_angle(patch_bgr, ccw_deg):
    """將影像小圖依視覺逆時針角度 ccw_deg 旋轉（0/90/180/270 使用無損精準旋轉，其餘使用仿射旋轉）。"""
    if patch_bgr is None or patch_bgr.size == 0:
        return patch_bgr
    ang = float(ccw_deg) % 360.0
    q = round(ang / 90.0) * 90.0
    if abs(ang - q) <= 1.0:
        k = int(round(q / 90.0)) % 4
        if k == 0:
            return patch_bgr.copy()
        if k == 1:
            return cv2.rotate(patch_bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)
        if k == 2:
            return cv2.rotate(patch_bgr, cv2.ROTATE_180)
        return cv2.rotate(patch_bgr, cv2.ROTATE_90_CLOCKWISE)
    h, w = patch_bgr.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), ang, 1.0)
    cos_a, sin_a = abs(M[0, 0]), abs(M[0, 1])
    nw = max(1, int(round(w * cos_a + h * sin_a)))
    nh = max(1, int(round(w * sin_a + h * cos_a)))
    M[0, 2] += nw / 2.0 - w / 2.0
    M[1, 2] += nh / 2.0 - h / 2.0
    return cv2.warpAffine(patch_bgr, M, (nw, nh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def transform_rect_for_rotation(
    rect, src_shape, tgt_shape, src_rot_deg, tgt_rot_deg,
    ppm_x=1.0, ppm_y=1.0, coord_cfg=None, explicit_phi_deg=None,
    src_ppm_x=None, src_ppm_y=None,
):
    """將來源主料小圖內的矩形 (x0,y0,x1,y1) 依來源／目標旋轉角差 Δθ 精準映射至目標主料小圖座標。
    同時考量非等向像素比 (ppm_x != ppm_y)、跨程式不同解析度 (src_ppm_x/src_ppm_y) 與板圖方向設定。
    回傳 ((rx0, ry0, rx1, ry1), phi_ccw_deg)
    """
    sh, sw = int(src_shape[0]), int(src_shape[1])
    th, tw = int(tgt_shape[0]), int(tgt_shape[1])
    x0, y0, x1, y1 = [float(v) for v in rect]
    px = max(float(ppm_x or 1.0), 1e-6)
    py = max(float(ppm_y or 1.0), 1e-6)
    spx = max(float(src_ppm_x or px), 1e-6)
    spy = max(float(src_ppm_y or py), 1e-6)
    if explicit_phi_deg is not None:
        phi_deg = float(explicit_phi_deg)
    else:
        ddeg = (float(tgt_rot_deg or 0.0) - float(src_rot_deg or 0.0)) % 360.0
        phi_deg = coord_visual_rot_sign(coord_cfg) * ddeg
    q = round(phi_deg / 90.0) * 90.0
    if abs(phi_deg - q) <= 1.0:
        phi_deg = q
    rad = math.radians(phi_deg)
    c, s = math.cos(rad), math.sin(rad)
    corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    xs, ys = [], []
    for cx, cy in corners:
        dx_mm = (cx - sw / 2.0) / spx
        dy_mm = (cy - sh / 2.0) / spy
        nx_mm = dx_mm * c + dy_mm * s
        ny_mm = -dx_mm * s + dy_mm * c
        xs.append(tw / 2.0 + nx_mm * px)
        ys.append(th / 2.0 + ny_mm * py)
    rx0 = max(0, min(tw - 1, int(round(min(xs)))))
    ry0 = max(0, min(th - 1, int(round(min(ys)))))
    rx1 = max(rx0 + 1, min(tw, int(round(max(xs)))))
    ry1 = max(ry0 + 1, min(th, int(round(max(ys)))))
    return (rx0, ry0, rx1, ry1), phi_deg


def crop_size_xy_mm(ref, table, rot_deg=None, board_rot90=False):
    """回傳元件橘框 (寬_mm, 高_mm)：優先比對完整位號（已含該位號旋轉方向），其次比對前綴群組並自動依旋轉角換算。"""
    ref_u = str(ref or "").strip().upper()
    if ref_u:
        for k, v in table.items():
            if str(k).strip().upper() == ref_u:
                return _parse_crop_val(v)
    m = re.match(r"([A-Za-z]+)", ref_u)
    pre = m.group(1).upper() if m else ""
    w, h = None, None
    for k in sorted(table.keys(), key=len, reverse=True):
        ku = str(k).strip().upper()
        if ku != "*" and ku.isalpha() and pre.startswith(ku):
            w, h = _parse_crop_val(table[k])
            break
    if w is None:
        w, h = _parse_crop_val(table.get("*", 1.5))
    if rot_deg is not None and abs(w - h) > 1e-4:
        eff_rot = float(rot_deg or 0.0) + (90.0 if board_rot90 else 0.0)
        return adapt_box_size_for_rotation(w, h, 0.0, eff_rot)
    return w, h


def crop_size_mm(ref, table):
    w, h = crop_size_xy_mm(ref, table)
    return (w + h) / 2.0


def extract_smd_package_key(spec):
    """由 SMD Component Spec 提取封裝群組（例：CAP_01005_2P_6.3V_220nF → CAP_01005），
    避免不同封裝尺寸（如 01005 與 0201／0402）被誤歸為同一群組而互相覆蓋橘框。"""
    s = str(spec or "").strip().upper()
    if not s:
        return ""
    parts = [p for p in re.split(r"[_\s]+", s) if p]
    if len(parts) >= 2 and re.match(r"^(?:01005|0201|0402|0603|0805|1206|1210|2010|2512|0204|0306|ST\d{4})$", parts[1]):
        return f"{parts[0]}_{parts[1]}"
    return s


def scan_component_library_index(root_dir, exclude_program="", target_spec=""):
    """跨程式快速掃描公用槽內其他程式的元件品名（SMD Component Spec）索引。
    僅平行讀取各程式的 recipe.json 與 golden/golden.json，耗時極短，回傳 list[dict]。
    """
    if not root_dir or not os.path.isdir(root_dir):
        return []
    excl = str(exclude_program or "").strip()
    t_spec = str(target_spec or "").strip()
    try:
        prog_dirs = [
            (e.name, e.path) for e in os.scandir(root_dir)
            if e.is_dir() and e.name not in RESERVED_DIRS and e.name != excl
        ]
    except Exception:
        return []

    def _scan_one(item):
        prog_name, pdir = item
        rpath = os.path.join(pdir, "recipe.json")
        gdir = os.path.join(pdir, "golden")
        gjson = os.path.join(gdir, "golden.json")
        gpack = os.path.join(gdir, "golden_pack.zip")
        try:
            with open(rpath, "r", encoding="utf-8") as f:
                rec = json.load(f)
        except Exception:
            return []
        gmeta = {}
        try:
            with open(gjson, "r", encoding="utf-8") as f:
                gmeta = json.load(f)
        except Exception:
            if not os.path.isfile(gpack):
                return []

        # 建立 ref -> spec 對應（優先 coords.rows，補齊 smd_bom.rows）
        bom_spec_map = {}
        for br in ((rec.get("smd_bom") or {}).get("rows") or []):
            sp_b = str(br.get("spec") or "").strip()
            if not sp_b:
                continue
            for rf_b in (br.get("refs") or []):
                if rf_b and rf_b not in bom_spec_map:
                    bom_spec_map[rf_b] = sp_b

        coords = rec.get("coords") or {}
        crop_tbl = rec.get("crop_mm") or {}
        b_rot90 = bool(coords.get("rot90", False))
        processed_set = set(gmeta.get("processed_refs") or [])
        ppm_x = float(gmeta.get("ppm_x", gmeta.get("ppm", 10.0)) or 10.0)
        ppm_y = float(gmeta.get("ppm_y", gmeta.get("ppm", 10.0)) or 10.0)

        by_spec = {}
        for row in (coords.get("rows") or []):
            rf = str(row.get("ref") or "").strip()
            if not rf:
                continue
            sp = str(row.get("spec") or row.get("smd_spec") or bom_spec_map.get(rf, "") or "").strip()
            if not sp:
                continue
            if t_spec and sp != t_spec:
                continue
            rot = float(row.get("rot", 0.0) or 0.0)
            cw_mm, ch_mm = crop_size_xy_mm(rf, crop_tbl, rot_deg=rot, board_rot90=b_rot90)
            cand = {
                "program": prog_name,
                "gdir": gdir,
                "ref": rf,
                "spec": sp,
                "pkg": extract_smd_package_key(sp),
                "rot": rot,
                "crop_w_mm": round(cw_mm, 3),
                "crop_h_mm": round(ch_mm, 3),
                "ppm_x": ppm_x,
                "ppm_y": ppm_y,
                "coord_cfg": {
                    "flip_x": bool(coords.get("flip_x", False)),
                    "flip_y": bool(coords.get("flip_y", False)),
                    "rot90": b_rot90,
                    "origin": coords.get("origin", "center"),
                },
                "processed": rf in processed_set,
                "updated_t": str(gmeta.get("t") or ""),
            }
            cur = by_spec.get(sp)
            if cur is None:
                cand["same_spec_count"] = 1
                by_spec[sp] = cand
            else:
                cur["same_spec_count"] += 1
                # 優先挑選「已處理」的代表位號
                if cand["processed"] and not cur["processed"]:
                    cand["same_spec_count"] = cur["same_spec_count"]
                    by_spec[sp] = cand
        return list(by_spec.values())

    out = []
    if len(prog_dirs) > 4:
        with ThreadPoolExecutor(max_workers=min(16, len(prog_dirs))) as ex:
            for chunk in ex.map(_scan_one, prog_dirs):
                out.extend(chunk)
    else:
        for item in prog_dirs:
            out.extend(_scan_one(item))
    out.sort(key=lambda d: (0 if d["processed"] else 1, d["spec"], d["program"], d["ref"]))
    return out


def load_component_library_ref_assets(gdir, ref):
    """從別隻程式的 golden_pack.zip 或 golden/refs/<ref>/ 載入該位號的主料／代料影像與特徵點（PIN1）。
    回傳 dict: {'imgs': [ndarray], 'labels': [str], 'ref_feats': [list], 'features': [dict], 'ppm_x': float, 'ppm_y': float}
    """
    res = {"imgs": [], "labels": [], "ref_feats": [], "features": [], "ppm_x": 10.0, "ppm_y": 10.0}
    if not gdir or not ref:
        return res
    pack_path = os.path.join(gdir, "golden_pack.zip")
    raw = read_bytes_cached(pack_path, min_cache_bytes=65536)
    if raw:
        try:
            with zipfile.ZipFile(io.BytesIO(raw), "r") as zf:
                manifest = json.loads(zf.read("_manifest.json").decode("utf-8"))
                meta = manifest.get("meta") or {}
                res["ppm_x"] = float(meta.get("ppm_x", meta.get("ppm", 10.0)) or 10.0)
                res["ppm_y"] = float(meta.get("ppm_y", meta.get("ppm", 10.0)) or 10.0)
                entries = (manifest.get("refs") or {}).get(ref) or []
                for idx_e, ent in enumerate(entries):
                    b_im = zf.read(ent.get("file", ""))
                    im = cv2.imdecode(np.frombuffer(b_im, dtype=np.uint8), cv2.IMREAD_COLOR) if b_im else None
                    if im is None:
                        continue
                    res["imgs"].append(im)
                    res["labels"].append("主料" if idx_e == 0 else f"代料#{idx_e}")
                    t_feats = []
                    for af in (ent.get("feats") or []):
                        b_f = zf.read(af.get("_zfile", ""))
                        fim = cv2.imdecode(np.frombuffer(b_f, dtype=np.uint8), cv2.IMREAD_COLOR) if b_f else None
                        if fim is not None:
                            fo = {k: v for k, v in af.items() if k != "_zfile"}
                            fo["tpl"] = fim
                            t_feats.append(fo)
                    res["ref_feats"].append(t_feats)
                for fi in ((manifest.get("features") or {}).get(ref) or []):
                    b_f = zf.read(fi.get("_zfile", ""))
                    fim = cv2.imdecode(np.frombuffer(b_f, dtype=np.uint8), cv2.IMREAD_COLOR) if b_f else None
                    if fim is not None:
                        fo = {k: v for k, v in fi.items() if k != "_zfile"}
                        fo["tpl"] = fim
                        res["features"].append(fo)
                if res["imgs"]:
                    return res
        except Exception:
            pass

    # 降級直接讀取資料夾
    try:
        with open(os.path.join(gdir, "golden.json"), "r", encoding="utf-8") as f:
            gm = json.load(f)
        res["ppm_x"] = float(gm.get("ppm_x", gm.get("ppm", 10.0)) or 10.0)
        res["ppm_y"] = float(gm.get("ppm_y", gm.get("ppm", 10.0)) or 10.0)
    except Exception:
        pass
    rpath = os.path.join(gdir, "refs", ref)
    if not os.path.isdir(rpath):
        return res
    meta_r = {}
    mp_r = os.path.join(rpath, "meta.json")
    if os.path.isfile(mp_r):
        try:
            with open(mp_r, "r", encoding="utf-8") as f:
                meta_r = json.load(f)
        except Exception:
            meta_r = {}
    _, imgs, fl_list, flist = Main._load_ref_dir_fast(ref, rpath)
    res["imgs"] = imgs
    res["ref_feats"] = fl_list
    res["features"] = flist
    pngs = sorted(
        (fn for fn in os.listdir(rpath) if fn.lower().endswith(".png") and not fn.startswith("feat_") and not fn.startswith("alt_feat_")),
        key=lambda fn: (0 if fn == "main.png" else 1, fn),
    )
    for idx_p, fn in enumerate(pngs[:len(imgs)]):
        if fn == "main.png":
            res["labels"].append("主料")
        else:
            pn = (meta_r.get(fn) or {}).get("part_no") or f"#{idx_p}"
            res["labels"].append(f"代料 {pn}")
    return res


def format_crop_mm_table(table):
    parts = []
    for k, v in (table or {}).items():
        if isinstance(v, (list, tuple)) and len(v) >= 2:
            w, h = float(v[0]), float(v[1])
            parts.append(f"{k}={w:g}" if abs(w - h) < 1e-3 else f"{k}={w:g}x{h:g}")
        else:
            parts.append(f"{k}={float(v):g}")
    return ", ".join(parts)


def parse_crop_mm_text(text):
    tbl = {}
    for part in str(text or "").split(","):
        if "=" not in part:
            continue
        k, v = part.split("=", 1)
        k = k.strip()
        if not k:
            continue
        try:
            w, h = _parse_crop_val(v)
            tbl[k] = round(w, 3) if abs(w - h) < 1e-3 else [round(w, 3), round(h, 3)]
        except Exception:
            pass
    return tbl


def safe_crop(img, cx, cy, w, h):
    H, W = img.shape[:2]
    iw, ih = max(1, int(round(w))), max(1, int(round(h)))
    x0, y0 = int(round(cx - iw / 2.0)), int(round(cy - ih / 2.0))
    x1, y1 = x0 + iw, y0 + ih
    pad = [max(0, -x0), max(0, -y0), max(0, x1 - W), max(0, y1 - H)]
    sub = img[max(0, y0):min(H, y1), max(0, x0):min(W, x1)]
    if sub.size == 0:
        return np.zeros((ih, iw), dtype=img.dtype) if img.ndim == 2 else np.zeros((ih, iw, img.shape[2]), dtype=img.dtype)
    if any(pad):
        sub = cv2.copyMakeBorder(sub, pad[1], pad[3], pad[0], pad[2], cv2.BORDER_CONSTANT, value=0)
    return sub


def to_gray(img):
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def align_shift(golden_unit, target_unit):
    g, t = to_gray(golden_unit).astype(np.float32), to_gray(target_unit).astype(np.float32)
    h, w = min(g.shape[0], t.shape[0]), min(g.shape[1], t.shape[1])
    if h < 8 or w < 8:
        return 0.0, 0.0, 0.0
    (dx, dy), resp = cv2.phaseCorrelate(g[:h, :w], t[:h, :w], cv2.createHanningWindow((w, h), cv2.CV_32F))
    if not np.isfinite(dx) or not np.isfinite(dy) or abs(dx) > w * 0.2 or abs(dy) > h * 0.2:
        return 0.0, 0.0, 0.0
    return float(dx), float(dy), float(resp)


# ======================================================================
#  離線 AOI 混合多模態影像辨識引擎 v6.0 ＆ 多光源二次檢核心（100% Offline）
# ======================================================================

class OfflineONNXEmbedder:
    """100% 離線本機 ONNX 深度特徵嵌入器（基於 cv2.dnn，本機電腦記憶體推論，無須網路或 PyTorch）。
    優先讀取 PyInstaller 單一 .exe 內嵌資源 (sys._MEIPASS/models/*.onnx)，複製 .exe 即自動跟著走；
    若 .exe 同層另有 models/*.onnx 亦可自動讀取。
    """
    def __init__(self):
        self.net = None
        self.model_path = ""
        self.input_size = (128, 128)
        self.last_error = ""

    def discover_default_onnx(self):
        search_dirs = [os.path.join(get_bundled_dir(), "models"), LOCAL_MODELS_DIR]
        seen = set()
        for d in search_dirs:
            ad = os.path.abspath(d)
            if ad in seen or not os.path.isdir(ad):
                continue
            seen.add(ad)
            for fn in sorted(os.listdir(ad)):
                if fn.lower().endswith(".onnx"):
                    return os.path.join(ad, fn)
        return ""

    def load_model(self, onnx_path=""):
        p = normalize_file_path(onnx_path) if onnx_path else self.discover_default_onnx()
        if not p or not os.path.isfile(p):
            self.net = None
            self.model_path = ""
            return False
        if self.net is not None and self.model_path == p:
            return True
        try:
            net = cv2.dnn.readNetFromONNX(p)
            net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
            net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
            self.net = net
            self.model_path = p
            self.last_error = ""
            return True
        except Exception as e:
            self.net = None
            self.model_path = ""
            self.last_error = str(e)
            return False

    def embed(self, patch):
        if self.net is None or patch is None or patch.size == 0:
            return None
        bgr = cv2.cvtColor(patch, cv2.COLOR_GRAY2BGR) if patch.ndim == 2 else patch
        for sz in (self.input_size, (224, 224), (64, 64)):
            try:
                blob = cv2.dnn.blobFromImage(
                    bgr, scalefactor=1.0 / 58.395, size=sz,
                    mean=(123.675, 116.28, 103.53), swapRB=True, crop=False,
                )
                self.net.setInput(blob)
                feat = self.net.forward().reshape(-1).astype(np.float32)
                norm = float(np.linalg.norm(feat))
                if norm > 1e-8 and np.all(np.isfinite(feat)):
                    self.input_size = sz
                    return feat / norm
            except Exception:
                continue
        return None

    def cosine_similarity(self, p1, p2):
        v1, v2 = self.embed(p1), self.embed(p2)
        if v1 is None or v2 is None or v1.shape != v2.shape:
            return None
        return float(np.clip(np.dot(v1, v2), 0.0, 1.0))


OFFLINE_ONNX_ENGINE = OfflineONNXEmbedder()


def _apply_clahe(gray):
    g = to_gray(gray)
    h, w = g.shape[:2]
    if h < 4 or w < 4:
        return g
    tx = max(1, min(4, w // 6))
    ty = max(1, min(4, h // 6))
    return cv2.createCLAHE(clipLimit=2.2, tileGridSize=(tx, ty)).apply(g)


def _grad_mag_u8(gray):
    f = to_gray(gray).astype(np.float32)
    gx = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    mmax = float(np.max(mag))
    if mmax < 1e-5:
        return np.zeros_like(gray, dtype=np.uint8)
    return np.clip(mag * (255.0 / mmax), 0, 255).astype(np.uint8)


def _subpixel_peak(res_map, ix, iy):
    h, w = res_map.shape[:2]
    dx = dy = 0.0
    if 0 < ix < w - 1:
        l, c, r = float(res_map[iy, ix - 1]), float(res_map[iy, ix]), float(res_map[iy, ix + 1])
        denom = 2.0 * (l - 2.0 * c + r)
        if abs(denom) > 1e-7:
            dx = float(np.clip((l - r) / denom, -0.5, 0.5))
    if 0 < iy < h - 1:
        u, c, d = float(res_map[iy - 1, ix]), float(res_map[iy, ix]), float(res_map[iy + 1, ix])
        denom = 2.0 * (u - 2.0 * c + d)
        if abs(denom) > 1e-7:
            dy = float(np.clip((u - d) / denom, -0.5, 0.5))
    return float(ix) + dx, float(iy) + dy


def _compute_zncc(g1, g2):
    a = g1.astype(np.float32)
    b = g2.astype(np.float32)
    sa, sb = float(np.std(a)), float(np.std(b))
    if sa < 1e-4 and sb < 1e-4:
        return 1.0
    if sa < 1e-4 or sb < 1e-4:
        return 0.0
    corr = float(np.mean((a - float(np.mean(a))) * (b - float(np.mean(b)))) / (sa * sb))
    # 對比度守門因子：避免無件空焊盤微弱雜訊偶然產生高相關
    contrast_ratio = (2.0 * sa * sb + 4.0) / (sa * sa + sb * sb + 4.0)
    return float(np.clip(max(0.0, corr) * (0.35 + 0.65 * contrast_ratio), 0.0, 1.0))


def _compute_grad_cosine(g1, g2):
    f1, f2 = g1.astype(np.float32), g2.astype(np.float32)
    gx1, gy1 = cv2.Sobel(f1, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(f1, cv2.CV_32F, 0, 1, ksize=3)
    gx2, gy2 = cv2.Sobel(f2, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(f2, cv2.CV_32F, 0, 1, ksize=3)
    n1 = float(math.sqrt(float(np.sum(gx1 * gx1 + gy1 * gy1))))
    n2 = float(math.sqrt(float(np.sum(gx2 * gx2 + gy2 * gy2))))
    if n1 < 1e-4 and n2 < 1e-4:
        return 1.0
    if n1 < 1e-4 or n2 < 1e-4:
        return 0.0
    dot = float(np.sum(gx1 * gx2 + gy1 * gy2)) / (n1 * n2)
    energy_ratio = (2.0 * n1 * n2 + 25.0) / (n1 * n1 + n2 * n2 + 25.0)
    return float(np.clip(max(0.0, dot) * (0.30 + 0.70 * energy_ratio), 0.0, 1.0))


def _compute_ssim(g1, g2):
    x = g1.astype(np.float32)
    y = g2.astype(np.float32)
    C1, C2 = 6.5025, 58.5225
    h, w = x.shape[:2]
    if h >= 7 and w >= 7:
        ux = cv2.GaussianBlur(x, (5, 5), 1.2)
        uy = cv2.GaussianBlur(y, (5, 5), 1.2)
        uxx = cv2.GaussianBlur(x * x, (5, 5), 1.2) - ux * ux
        uyy = cv2.GaussianBlur(y * y, (5, 5), 1.2) - uy * uy
        uxy = cv2.GaussianBlur(x * y, (5, 5), 1.2) - ux * uy
        num = (2.0 * ux * uy + C1) * (2.0 * uxy + C2)
        den = (ux * ux + uy * uy + C1) * (np.maximum(0.0, uxx) + np.maximum(0.0, uyy) + C2)
        val = float(np.mean(num / np.maximum(den, 1e-6)))
    else:
        mx, my = float(np.mean(x)), float(np.mean(y))
        vx, vy = float(np.var(x)), float(np.var(y))
        vxy = float(np.mean((x - mx) * (y - my)))
        val = ((2.0 * mx * my + C1) * (2.0 * vxy + C2)) / max(1e-6, (mx * mx + my * my + C1) * (vx + vy + C2))
    return float(np.clip(val, 0.0, 1.0))


def _compute_lab_chroma_score(p1, p2):
    if p1 is None or p2 is None or p1.ndim != 3 or p2.ndim != 3:
        return None
    lab1 = cv2.cvtColor(p1, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab2 = cv2.cvtColor(p2, cv2.COLOR_BGR2LAB).astype(np.float32)
    da = lab1[:, :, 1] - lab2[:, :, 1]
    db = lab1[:, :, 2] - lab2[:, :, 2]
    mean_dab = float(np.mean(np.hypot(da, db)))
    return float(np.clip(math.exp(-mean_dab / 18.0), 0.0, 1.0))


def extract_optical_light_image(img, light_key="CLAHE"):
    """模擬離線 AOI 多角度環形光源／光譜通道（同軸 CLAHE、R/G/B、B-R/R-G、去綠漆、青銀帽、黃銅光、偏光去眩光、暗場提亮、暗場浮雕 DoG）。"""
    if img is None or img.size == 0:
        return None
    k = str(light_key or "CLAHE").upper()
    if k == "CLAHE":
        return _apply_clahe(img)
    return extract_channel_image(img, light_key)


RAINBOW_SEG_CHANNELS = [
    ("chip_2term", "雙端晶片(去焊腳)", (0, 220, 255)),
    ("chip_2term_pad", "雙端晶片(含焊腳)", (255, 195, 55)),
    ("no_green", "去綠漆光(R+B-2G)", (210, 95, 240)),
    ("silver_cyan", "青銀帽光(G+B-2R)", (245, 205, 65)),
    ("gold_pad", "黃銅焊盤光(R+G-2B)", (45, 190, 250)),
    ("spec_free", "偏光去眩光", (90, 215, 185)),
    ("dark_gamma", "暗場提亮(Gamma)", (165, 225, 90)),
    ("darkfield_dog", "暗場浮雕(DoG)", (255, 145, 110)),
    ("lab_no_pad", "Lab暗體去焊盤", (80, 210, 120)),
    ("lab_dark", "Lab暗體全色差", (235, 165, 50)),
    ("lab_high", "Lab高反差亮件", (60, 195, 250)),
    ("b_minus_r", "抑眩光(B-R)", (245, 130, 65)),
    ("grad_outline", "梯度外輪廓", (215, 110, 235)),
    ("clahe_otsu", "同軸去反光(CLAHE)", (180, 180, 60)),
    ("rgb_g_minus_r", "綠差極性(G-R)", (70, 225, 75)),
    ("lab_a_neg", "Lab偏綠(-a)", (95, 215, 150)),
    ("lab_b_pos", "Lab偏黃橘(+b)", (50, 155, 245)),
    ("hsv_sat", "HSV高飽和度", (145, 85, 245)),
    ("rgb_r", "低角紅光(R)", (65, 80, 240)),
    ("rgb_g", "中角綠光(G)", (75, 200, 95)),
    ("rgb_b", "高角藍光(B)", (235, 125, 65)),
    ("adaptive_local", "局部自適應", (135, 150, 215)),
    ("tophat_bright", "局部亮點增強", (75, 220, 245)),
    ("blackhat_dark", "局部凹點增強", (195, 120, 185)),
]
RAINBOW_CHANNEL_LABELS = {k: lbl for k, lbl, _ in RAINBOW_SEG_CHANNELS}
RAINBOW_CHANNEL_COLORS = {k: col for k, _, col in RAINBOW_SEG_CHANNELS}

# 16 宮格「純光源濾鏡視圖」精選 16 組互補 AOI 虛擬光源（每格皆可直接綁定為品名本體或 PIN1 光源）
PURE_LIGHT_GALLERY_16 = [
    ("no_green", "去綠漆／抑銅線", "壓黑暗綠防焊漆與綠銅線，凸顯本體與焊點"),
    ("silver_cyan", "抓銀帽／去橘盤", "保留冷白銀帽與青綠特徵，抑制暖橘銅焊盤"),
    ("gold_pad", "亮金點／銅焊盤", "凸顯金色對位點、橘黃焊盤與棕黃電容"),
    ("spec_free", "偏光抑爆白反光", "雙色反射模型消除金屬與 MLCC 鏡面眩光"),
    ("dark_gamma", "黑體提亮／暗字", "強力拉升暗部 Gamma，揭示黑 IC 雷雕與暗電感"),
    ("darkfield_dog", "暗場浮雕／雷雕", "模擬低角暗場環光，點亮元件邊框、字體與凹點 PIN1"),
    ("chip_2term", "黑體電阻合體", "橋接對齊雙端白銀帽，完整鎖住 01005/0201 黑體電阻"),
    ("lab_no_pad", "深色電感去焊盤", "單獨分離深色模封電感本體，排除亮橘焊盤"),
    ("clahe_otsu", "同軸均勻補光", "自適應局部同軸光，改善光場明暗不均"),
    ("b_minus_r", "藍紅差抑眩光", "高角藍光減低角紅光，抑制焊錫金屬眩光"),
    ("rgb_g_minus_r", "綠點極性強化", "專抓電感／IC 綠色極性點，過濾橘黃背景"),
    ("rgb_r", "低角紅光焊點", "紅光波段穿透力強，突出焊點與淺色印刷"),
    ("rgb_g", "中角綠光輪廓", "綠光波段噪訊最低，呈現穩定元件外框"),
    ("rgb_b", "高角藍光雷雕", "短波長藍光凸顯表面微結構、雷雕與 PIN1"),
    ("hsv_sat", "高彩標記色料", "單獨抽出高飽和色料與彩色極性條"),
    ("tophat_bright", "微小亮點強化", "局部白帽濾波凸顯細小亮點、焊球與極性點"),
]


def rainbow_channel_label(channel_key):
    return RAINBOW_CHANNEL_LABELS.get(str(channel_key or ""), str(channel_key or ""))


def _find_two_terminal_chip_pairs(im_bgr, level="tight"):
    """偵測「雙端亮金屬焊帽＋中間黑／暗本體」之 SMD 晶片被動元件（如 01005/0201/0402/0603 晶片電阻、黑體二極體／磁珠）。
    解決黑體電阻中間 L≈0~10 與黑色板底同色、導致所有單通道分割只抓到上帽或下帽的物理問題。
    支援 0°(直向)、90°(橫向) 與 45° 斜向擺放，並透過 1-to-1 最佳配對與軸向端帽比例防呆避免並排鄰件誤跨配。
    回傳 (pairs_list, cap_mask_u8)，每筆 pair 含 rect, bridge_rect, hull, cap_rects, score, orient。
    """
    if im_bgr is None or im_bgr.size == 0:
        return [], None
    im = cv2.cvtColor(im_bgr, cv2.COLOR_GRAY2BGR) if im_bgr.ndim == 2 else im_bgr
    H, W = im.shape[:2]
    lab = cv2.cvtColor(im, cv2.COLOR_BGR2Lab).astype(np.float32)
    L = lab[:, :, 0]
    bg_L = float(np.percentile(L, 15))
    hi_L = float(np.percentile(L, 99))
    if hi_L - bg_L < 48.0:
        return [], np.zeros((H, W), dtype=np.uint8)

    if level == "pad":
        thr_L = max(62.0, bg_L + 0.34 * (hi_L - bg_L))
    else:
        thr_L = max(88.0, bg_L + 0.65 * (hi_L - bg_L))

    cap_mask = (L >= thr_L).astype(np.uint8) * 255
    k3 = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    if min(H, W) >= 24:
        cap_mask = cv2.morphologyEx(cap_mask, cv2.MORPH_OPEN, k3, iterations=1)
    cnts, _ = cv2.findContours(cap_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    blobs = []
    for c in cnts:
        area = float(cv2.contourArea(c))
        x, y, bw, bh = cv2.boundingRect(c)
        if area < 10.0 or bw < 3 or bh < 3 or (bw > W * 0.88 and bh > H * 0.88):
            continue
        cm = np.zeros((bh, bw), dtype=np.uint8)
        c_loc = c.copy()
        c_loc[:, 0, 0] -= x
        c_loc[:, 0, 1] -= y
        cv2.drawContours(cm, [c_loc], -1, 255, -1)
        mL = float(np.mean(L[y:y + bh, x:x + bw][cm > 0]))
        blobs.append({
            "x": x, "y": y, "w": bw, "h": bh,
            "cx": x + bw * 0.5, "cy": y + bh * 0.5,
            "area": area, "mean_L": mL, "cnt": c,
        })

    if len(blobs) < 2:
        return [], cap_mask

    raw_pairs = []
    for i in range(len(blobs)):
        for j in range(i + 1, len(blobs)):
            a, b = blobs[i], blobs[j]
            dx = abs(a["cx"] - b["cx"])
            dy = abs(a["cy"] - b["cy"])
            min_cap_L = min(a["mean_L"], b["mean_L"])

            orient = None
            ux0 = uy0 = ux1 = uy1 = 0
            bx0 = by0 = bx1 = by1 = 0
            ar = 1.0
            sim_main = 0.0
            cap_orient_bonus = 0.0
            align_pen = 0.0

            if dy >= dx and dx <= max(4.0, 0.48 * max(a["w"], b["w"])):
                # 直向 0°/180° 雙端晶片（上帽 + 中間黑體 + 下帽）
                top, bot = (a, b) if a["cy"] < b["cy"] else (b, a)
                w_sim = min(top["w"], bot["w"]) / max(float(max(top["w"], bot["w"])), 1.0)
                h_sim = min(top["h"], bot["h"]) / max(float(max(top["h"], bot["h"])), 1.0)
                if w_sim < 0.48 or h_sim < 0.30:
                    continue
                gap = bot["y"] - (top["y"] + top["h"])
                if gap < 1 or gap > max(10.0, 3.4 * max(top["h"], bot["h"])) or gap > 2.8 * max(top["w"], bot["w"]):
                    continue
                ux0, uy0 = min(top["x"], bot["x"]), top["y"]
                ux1, uy1 = max(top["x"] + top["w"], bot["x"] + bot["w"]), bot["y"] + bot["h"]
                uw, uh = ux1 - ux0, uy1 - uy0
                ar = uh / max(float(uw), 1.0)
                if not (1.10 <= ar <= 4.3):
                    continue
                bx0, by0, bx1, by1 = ux0, top["y"] + top["h"], ux1, bot["y"]
                orient = "V"
                sim_main = 0.7 * w_sim + 0.3 * h_sim
                align_pen = dx / max(float(max(top["w"], bot["w"])), 1.0)
                if (top["w"] / max(float(top["h"]), 1.0)) >= 0.78 and (bot["w"] / max(float(bot["h"]), 1.0)) >= 0.78:
                    cap_orient_bonus = 0.22
            elif dx > dy and dy <= max(4.0, 0.48 * max(a["h"], b["h"])):
                # 橫向 90°/270° 雙端晶片（左帽 + 中間黑體 + 右帽）
                lf, rt = (a, b) if a["cx"] < b["cx"] else (b, a)
                h_sim = min(lf["h"], rt["h"]) / max(float(max(lf["h"], rt["h"])), 1.0)
                w_sim = min(lf["w"], rt["w"]) / max(float(max(lf["w"], rt["w"])), 1.0)
                if h_sim < 0.48 or w_sim < 0.30:
                    continue
                gap = rt["x"] - (lf["x"] + lf["w"])
                if gap < 1 or gap > max(10.0, 3.4 * max(lf["w"], rt["w"])) or gap > 2.8 * max(lf["h"], rt["h"]):
                    continue
                ux0, uy0 = lf["x"], min(lf["y"], rt["y"])
                ux1, uy1 = rt["x"] + rt["w"], max(lf["y"] + lf["h"], rt["y"] + rt["h"])
                uw, uh = ux1 - ux0, uy1 - uy0
                ar = uw / max(float(uh), 1.0)
                if not (1.10 <= ar <= 4.3):
                    continue
                bx0, by0, bx1, by1 = lf["x"] + lf["w"], uy0, rt["x"], uy1
                orient = "H"
                sim_main = 0.7 * h_sim + 0.3 * w_sim
                align_pen = dy / max(float(max(lf["h"], rt["h"])), 1.0)
                if (lf["h"] / max(float(lf["w"]), 1.0)) >= 0.78 and (rt["h"] / max(float(rt["w"]), 1.0)) >= 0.78:
                    cap_orient_bonus = 0.22
            else:
                # 斜向（如 45°）雙端晶片備援偵測
                a_sim = min(a["area"], b["area"]) / max(a["area"], b["area"], 1.0)
                if a_sim < 0.45:
                    continue
                d_cap = math.sqrt(0.5 * (a["area"] + b["area"]))
                dist = math.hypot(dx, dy)
                if not (1.15 * d_cap <= dist <= 3.6 * d_cap):
                    continue
                ux0 = min(a["x"], b["x"])
                uy0 = min(a["y"], b["y"])
                ux1 = max(a["x"] + a["w"], b["x"] + b["w"])
                uy1 = max(a["y"] + a["h"], b["y"] + b["h"])
                mx, my = int(round((a["cx"] + b["cx"]) * 0.5)), int(round((a["cy"] + b["cy"]) * 0.5))
                rad = max(2, int(round(d_cap * 0.25)))
                bx0, by0 = max(0, mx - rad), max(0, my - rad)
                bx1, by1 = min(W, mx + rad + 1), min(H, my + rad + 1)
                orient = "D"
                ar = dist / max(d_cap, 1.0)
                sim_main = a_sim
                align_pen = 0.15

            if orient is None or bx1 <= bx0 or by1 <= by0:
                continue
            # 中間不可有第三顆「同級大小」的亮端帽阻擋（防止跨過中間元件硬配兩側鄰件，但放行 0603/0805 電阻黑體上的小白字絲印如 103/0）
            min_cap_area = min(a["area"], b["area"])
            blocked = False
            for k, bk in enumerate(blobs):
                if k == i or k == j:
                    continue
                if bx0 <= bk["cx"] <= bx1 and by0 <= bk["cy"] <= by1 and bk["area"] >= 0.42 * min_cap_area:
                    blocked = True
                    break
            if blocked:
                continue
            bridge_L = L[by0:by1, bx0:bx1]
            if bridge_L.size == 0:
                continue
            med_bL = float(np.median(bridge_L))
            # 中間晶片本體必須明顯暗於兩端亮銀帽（典型黑體電阻 med_bL 僅 0~35，遠低於銀帽 150~245）
            if med_bL >= 0.70 * min_cap_L:
                continue
            dark_contrast = float(np.clip((min_cap_L - med_bL) / max(min_cap_L, 1.0), 0.0, 1.0))
            ar_sc = math.exp(-((ar - 2.0) / 1.35) ** 2)
            # 略微偏好緊湊間距（避免在密集電阻陣列中跳配遠鄰）
            gap_ratio = ((by1 - by0) / max(float(ux1 - ux0), 1.0)) if orient == "V" else ((bx1 - bx0) / max(float(uy1 - uy0), 1.0))
            gap_sc = math.exp(-max(0.0, gap_ratio - 1.15) ** 2 * 0.45)
            q = float(np.clip(
                0.34 * dark_contrast + 0.24 * sim_main + 0.16 * ar_sc + 0.10 * gap_sc + cap_orient_bonus - 0.14 * align_pen,
                0.0, 1.0,
            ))
            hull = cv2.convexHull(np.vstack([a["cnt"], b["cnt"]]))
            raw_pairs.append({
                "q": q, "i": i, "j": j,
                "rect": [int(ux0), int(uy0), int(ux1), int(uy1)],
                "bridge_rect": [int(bx0), int(by0), int(bx1), int(by1)],
                "cap_rects": [
                    [int(a["x"]), int(a["y"]), int(a["x"] + a["w"]), int(a["y"] + a["h"])],
                    [int(b["x"]), int(b["y"]), int(b["x"] + b["w"]), int(b["y"] + b["h"])],
                ],
                "hull": hull,
                "orient": orient,
                "med_bridge_L": round(med_bL, 1),
            })

    # 1-to-1 最佳貪婪配對：每顆亮帽最多只配一個最佳對端，密集並排電阻絕不橫跨誤配
    raw_pairs.sort(key=lambda d: -d["q"])
    used = set()
    matched = []
    for p in raw_pairs:
        if p["i"] in used or p["j"] in used:
            continue
        used.add(p["i"])
        used.add(p["j"])
        matched.append(p)
    return matched, cap_mask


def _extract_rainbow_channel_fg(bgr, channel_key="lab_dark"):
    """依指定彩虹色差／光譜通道回傳 (fg_float01, mask_u8) 供 16 宮格選形、群組色差追中與比對對位共用。"""
    if bgr is None or bgr.size == 0:
        return None, None
    im = cv2.cvtColor(bgr, cv2.COLOR_GRAY2BGR) if bgr.ndim == 2 else bgr
    H, W = im.shape[:2]
    key = str(channel_key or "lab_dark")

    if key in ("chip_2term", "chip_2term_pad"):
        lv = "pad" if key == "chip_2term_pad" else "tight"
        pairs, cap_mask = _find_two_terminal_chip_pairs(im, level=lv)
        fg = np.zeros((H, W), dtype=np.float32)
        mask = np.zeros((H, W), dtype=np.uint8)
        if pairs:
            for pr in pairs:
                ux0, uy0, ux1, uy1 = pr["rect"]
                if pr["orient"] == "D":
                    cv2.drawContours(mask, [pr["hull"]], -1, 255, -1)
                    poly_m = np.zeros((H, W), dtype=np.uint8)
                    cv2.drawContours(poly_m, [pr["hull"]], -1, 255, -1)
                    fg[poly_m > 0] = np.maximum(fg[poly_m > 0], 0.78)
                else:
                    mask[uy0:uy1, ux0:ux1] = 255
                    fg[uy0:uy1, ux0:ux1] = np.maximum(fg[uy0:uy1, ux0:ux1], 0.78)
                # 兩端亮金屬帽維持 1.0，保留「端帽(1.0)－黑體(0.78)－端帽(1.0)」結構供對位與鎖中
                if cap_mask is not None:
                    sub_c = (cap_mask[uy0:uy1, ux0:ux1] > 0)
                    fg[uy0:uy1, ux0:ux1][sub_c] = 1.0
            return fg, mask
        # 若影像中不存在雙端配對（如缺件或單端墓碑），回退為純亮帽遮罩，絕不偽造假晶片本體
        if cap_mask is not None:
            fg = (cap_mask > 0).astype(np.float32) * 0.85
            return fg, cap_mask
        return fg, mask

    lab = cv2.cvtColor(im, cv2.COLOR_BGR2Lab).astype(np.float32)
    L, a_ch, b_ch = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]

    def _bg_lab():
        p15 = float(np.percentile(L, 15))
        if p15 <= 28.0:
            bm = L <= max(p15, 10.0)
            return np.median(lab[bm], axis=0) if np.count_nonzero(bm) >= 10 else np.array([0.0, 128.0, 128.0], dtype=np.float32)
        rm_y, rm_x = max(2, H // 7), max(2, W // 7)
        ring = np.zeros((H, W), dtype=bool)
        ring[:rm_y, :] = True
        ring[-rm_y:, :] = True
        ring[:, :rm_x] = True
        ring[:, -rm_x:] = True
        return np.median(lab[ring], axis=0)

    def _otsu_from_u8(u8_map, floor_thr=20):
        blur = cv2.GaussianBlur(u8_map, (3, 3), 0)
        thr_v, m = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        if thr_v < floor_thr:
            _, m = cv2.threshold(blur, floor_thr, 255, cv2.THRESH_BINARY)
        return m

    if key == "lab_no_pad":
        bg = _bg_lab()
        d_lab = np.sqrt(np.sum((lab - bg) ** 2, axis=2))
        fg = np.clip((d_lab - 6.0) / 14.0, 0.0, 1.0).astype(np.float32)
        # 抑制過亮白色反光與亮橘銅焊盤，單獨鎖住純黑／深色模封元件本體
        pad_mask = (L > 155.0) | ((L > 82.0) & (b_ch > 144.0) & (a_ch > 130.0))
        fg[pad_mask] = 0.0
        mask = (fg >= 0.42).astype(np.uint8) * 255
        return fg, mask

    if key == "lab_high":
        bg = _bg_lab()
        d_lab = np.sqrt(np.sum((lab - bg) ** 2, axis=2))
        fg = np.clip((d_lab - 26.0) / 36.0, 0.0, 1.0).astype(np.float32)
        mask = (fg >= 0.45).astype(np.uint8) * 255
        return fg, mask

    if key == "rgb_g_minus_r":
        bf, gf, rf = im[:, :, 0].astype(np.float32), im[:, :, 1].astype(np.float32), im[:, :, 2].astype(np.float32)
        gex = np.maximum(0.0, gf - np.maximum(rf, bf))
        hi = max(24.0, float(np.percentile(gex, 98)))
        fg = np.clip(gex / hi, 0.0, 1.0).astype(np.float32)
        u8 = (fg * 255.0).astype(np.uint8)
        mask = _otsu_from_u8(u8, floor_thr=65)
        if float(np.max(gex)) < 18.0:
            mask[:] = 0
        return fg, mask

    if key == "lab_a_neg":
        neg_a = np.maximum(0.0, 128.0 - a_ch)
        hi = max(14.0, float(np.percentile(neg_a, 98)))
        fg = np.clip(neg_a / hi, 0.0, 1.0).astype(np.float32)
        u8 = (fg * 255.0).astype(np.uint8)
        mask = _otsu_from_u8(u8, floor_thr=75)
        if float(np.max(neg_a)) < 8.0:
            mask[:] = 0
        return fg, mask

    if key == "lab_b_pos":
        pos_b = np.maximum(0.0, b_ch - 128.0)
        hi = max(16.0, float(np.percentile(pos_b, 98)))
        fg = np.clip(pos_b / hi, 0.0, 1.0).astype(np.float32)
        u8 = (fg * 255.0).astype(np.uint8)
        mask = _otsu_from_u8(u8, floor_thr=70)
        if float(np.max(pos_b)) < 10.0:
            mask[:] = 0
        return fg, mask

    if key == "hsv_sat":
        hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
        sat = hsv[:, :, 1].astype(np.float32)
        val = hsv[:, :, 2].astype(np.float32)
        sat_eff = sat * np.clip((val - 16.0) / 36.0, 0.0, 1.0)
        hi = max(35.0, float(np.percentile(sat_eff, 98)))
        fg = np.clip(sat_eff / hi, 0.0, 1.0).astype(np.float32)
        mask = _otsu_from_u8((fg * 255.0).astype(np.uint8), floor_thr=70)
        return fg, mask

    if key == "b_minus_r":
        bf, rf = im[:, :, 0].astype(np.float32), im[:, :, 2].astype(np.float32)
        bmr = np.clip(bf - 0.65 * rf + 35.0, 0.0, 255.0)
        p15 = float(np.percentile(bmr, 15))
        fg = np.clip((bmr - p15 - 6.0) / max(22.0, float(np.percentile(bmr, 92)) - p15), 0.0, 1.0).astype(np.float32)
        mask = _otsu_from_u8((fg * 255.0).astype(np.uint8), floor_thr=55)
        return fg, mask

    if key == "grad_outline":
        g_c = _apply_clahe(to_gray(im))
        gm = _grad_mag_u8(g_c)
        hi = max(25.0, float(np.percentile(gm, 95)))
        fg_e = np.clip(gm.astype(np.float32) / hi, 0.0, 1.0)
        em = _otsu_from_u8(gm, floor_thr=28)
        k_cl = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        closed = cv2.morphologyEx(em, cv2.MORPH_CLOSE, k_cl, iterations=2)
        # 填補封閉外輪廓成實心塊
        cnts, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        filled = np.zeros_like(closed)
        for c in cnts:
            if cv2.contourArea(c) >= 24.0:
                cv2.drawContours(filled, [c], -1, 255, -1)
        fg = np.maximum(fg_e * 0.4, (filled > 0).astype(np.float32)).astype(np.float32)
        return fg, filled

    if key == "clahe_otsu":
        gc = _apply_clahe(to_gray(im))
        p15 = float(np.percentile(gc, 15))
        fg = np.clip((gc.astype(np.float32) - p15 - 5.0) / max(25.0, float(np.percentile(gc, 95)) - p15), 0.0, 1.0).astype(np.float32)
        mask = _otsu_from_u8(gc, floor_thr=32)
        return fg, mask

    if key in ("rgb_r", "rgb_g", "rgb_b"):
        ci = {"rgb_b": 0, "rgb_g": 1, "rgb_r": 2}[key]
        ch = im[:, :, ci]
        p15 = float(np.percentile(ch, 15))
        fg = np.clip((ch.astype(np.float32) - p15 - 6.0) / max(20.0, float(np.percentile(ch, 94)) - p15), 0.0, 1.0).astype(np.float32)
        mask = _otsu_from_u8(ch, floor_thr=24)
        return fg, mask

    if key == "adaptive_local":
        g = to_gray(im)
        blk = max(11, (min(H, W) // 4) | 1)
        mask = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, blk, -4)
        fg = (mask > 0).astype(np.float32)
        return fg, mask

    if key == "tophat_bright":
        g = to_gray(im)
        ksz = max(9, min(31, (min(H, W) // 3) | 1))
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksz, ksz))
        th = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, ker)
        hi = max(18.0, float(np.percentile(th, 99)))
        fg = np.clip(th.astype(np.float32) / hi, 0.0, 1.0).astype(np.float32)
        mask = _otsu_from_u8(th, floor_thr=22)
        return fg, mask

    if key == "no_green":
        # 去綠漆光(R+B-2G)：壓黑暗綠防焊漆與綠銅線，只留元件本體與焊點
        ch = extract_channel_image(im, "NO_GREEN")
        p15 = float(np.percentile(ch, 15))
        fg = np.clip((ch.astype(np.float32) - p15 - 6.0) / max(22.0, float(np.percentile(ch, 96)) - p15), 0.0, 1.0).astype(np.float32)
        mask = _otsu_from_u8((fg * 255.0).astype(np.uint8), floor_thr=55)
        return fg, mask

    if key == "silver_cyan":
        # 青銀帽光(G+B-2R)：保留冷白銀帽與青綠特徵，抑制暖橘／銅色焊盤
        ch = extract_channel_image(im, "CYAN_CAP")
        p15 = float(np.percentile(ch, 15))
        fg = np.clip((ch.astype(np.float32) - p15 - 6.0) / max(22.0, float(np.percentile(ch, 96)) - p15), 0.0, 1.0).astype(np.float32)
        mask = _otsu_from_u8((fg * 255.0).astype(np.uint8), floor_thr=55)
        return fg, mask

    if key == "gold_pad":
        # 黃銅焊盤光(R+G-2B)：凸顯金色對位點、橘黃焊盤與棕黃電容
        ch = extract_channel_image(im, "GOLD_PAD")
        p15 = float(np.percentile(ch, 15))
        fg = np.clip((ch.astype(np.float32) - p15 - 6.0) / max(22.0, float(np.percentile(ch, 96)) - p15), 0.0, 1.0).astype(np.float32)
        mask = _otsu_from_u8((fg * 255.0).astype(np.uint8), floor_thr=58)
        return fg, mask

    if key == "spec_free":
        # 偏光去眩光：消除爆白鏡面反光並還原本體輪廓
        ch = extract_channel_image(im, "SPEC_FREE")
        p15 = float(np.percentile(ch, 15))
        fg = np.clip((ch.astype(np.float32) - p15 - 5.0) / max(24.0, float(np.percentile(ch, 96)) - p15), 0.0, 1.0).astype(np.float32)
        mask = _otsu_from_u8((fg * 255.0).astype(np.uint8), floor_thr=52)
        return fg, mask

    if key == "dark_gamma":
        # 暗場極致提亮(Gamma)：拉升黑體 IC 與深色電感細節
        ch = extract_channel_image(im, "DARK_GAMMA")
        p15 = float(np.percentile(ch, 15))
        fg = np.clip((ch.astype(np.float32) - p15 - 8.0) / max(28.0, float(np.percentile(ch, 95)) - p15), 0.0, 1.0).astype(np.float32)
        mask = _otsu_from_u8(ch, floor_thr=45)
        return fg, mask

    if key == "darkfield_dog":
        # 暗場浮雕邊緣(DoG)：點亮元件四邊輪廓、雷雕字與凹點 PIN1
        dog = extract_channel_image(im, "DARKFIELD")
        fg_e = dog.astype(np.float32) / 255.0
        em = _otsu_from_u8(dog, floor_thr=42)
        k_cl = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        closed = cv2.morphologyEx(em, cv2.MORPH_CLOSE, k_cl, iterations=2)
        cnts, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        filled = np.zeros_like(closed)
        for c in cnts:
            if cv2.contourArea(c) >= 16.0:
                cv2.drawContours(filled, [c], -1, 255, -1)
        fg = np.maximum(fg_e * 0.55, (filled > 0).astype(np.float32) * 0.90).astype(np.float32)
        return fg, filled

    if key == "blackhat_dark":
        g = to_gray(im)
        ksz = max(9, min(31, (min(H, W) // 3) | 1))
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksz, ksz))
        bh = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, ker)
        hi = max(18.0, float(np.percentile(bh, 99)))
        fg = np.clip(bh.astype(np.float32) / hi, 0.0, 1.0).astype(np.float32)
        mask = _otsu_from_u8(bh, floor_thr=22)
        return fg, mask

    # 預設 lab_dark：低門檻飽和 CIE Lab 前景（深色電感與亮色電容平等）
    bg = _bg_lab()
    d_lab = np.sqrt(np.sum((lab - bg) ** 2, axis=2))
    fg = np.clip((d_lab - 6.0) / 14.0, 0.0, 1.0).astype(np.float32)
    mask = (fg >= 0.45).astype(np.uint8) * 255
    return fg, mask


def render_rainbow_light_preview(im_bgr, channel_key):
    """將元件影像以指定虛擬 AOI 光源濾鏡渲染為高對比純光源預覽圖（BGR uint8）並計算對比度分數 (0~1)。"""
    if im_bgr is None or im_bgr.size == 0:
        return None, 0.0
    im = cv2.cvtColor(im_bgr, cv2.COLOR_GRAY2BGR) if im_bgr.ndim == 2 else im_bgr
    key = str(channel_key or "clahe_otsu")

    if key == "dark_gamma":
        # 保留原始彩度，只對 Lab 亮度做強力暗部提亮 Gamma(0.38) + CLAHE
        lab = cv2.cvtColor(im, cv2.COLOR_BGR2Lab)
        lut = np.clip(((np.arange(256, dtype=np.float32) / 255.0) ** 0.38) * 255.0, 0, 255).astype(np.uint8)
        L_b = cv2.LUT(lab[:, :, 0], lut)
        clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(4, 4))
        lab[:, :, 0] = clahe.apply(L_b)
        vis = cv2.cvtColor(lab, cv2.COLOR_Lab2BGR)
        g_m = lab[:, :, 0]
    elif key == "spec_free":
        # 雙色偏光去眩光彩圖：壓制爆白高光，適度拉升真實色度
        lab = cv2.cvtColor(im, cv2.COLOR_BGR2Lab).astype(np.float32)
        L_f = lab[:, :, 0]
        lab[:, :, 0] = np.where(L_f > 165.0, 165.0 + (L_f - 165.0) * 0.22, L_f)
        lab[:, :, 1] = np.clip(128.0 + (lab[:, :, 1] - 128.0) * 1.28, 0.0, 255.0)
        lab[:, :, 2] = np.clip(128.0 + (lab[:, :, 2] - 128.0) * 1.28, 0.0, 255.0)
        vis = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_Lab2BGR)
        g_m = extract_channel_image(im, "SPEC_FREE")
    elif key in ("chip_2term", "chip_2term_pad"):
        fg, mask = _extract_rainbow_channel_fg(im, key)
        base = cv2.convertScaleAbs(im, alpha=0.55, beta=8)
        vis = base.copy()
        if fg is not None:
            col = RAINBOW_CHANNEL_COLORS.get(key, (0, 220, 255))
            mid_m = (fg >= 0.65) & (fg < 0.95)
            cap_m = (fg >= 0.95)
            vis[mid_m] = (0.45 * vis[mid_m] + 0.55 * np.array(col, dtype=np.float32)).astype(np.uint8)
            vis[cap_m] = np.array([245, 252, 255], dtype=np.uint8)
        g_m = (np.clip(fg, 0.0, 1.0) * 255.0).astype(np.uint8) if fg is not None else to_gray(im)
    elif key == "lab_no_pad":
        fg, _ = _extract_rainbow_channel_fg(im, "lab_no_pad")
        w_m = np.clip(0.22 + 0.78 * (fg if fg is not None else 0.0), 0.22, 1.0)[:, :, None]
        vis = np.clip(im.astype(np.float32) * w_m, 0, 255).astype(np.uint8)
        g_m = (np.clip(fg, 0.0, 1.0) * 255.0).astype(np.uint8) if fg is not None else to_gray(im)
    elif key in ("no_green", "silver_cyan", "gold_pad", "darkfield_dog", "clahe_otsu", "b_minus_r", "rgb_r", "rgb_g", "rgb_b"):
        opt_map = {
            "no_green": "NO_GREEN", "silver_cyan": "CYAN_CAP", "gold_pad": "GOLD_PAD",
            "darkfield_dog": "DARKFIELD", "clahe_otsu": "CLAHE", "b_minus_r": "B-R",
            "rgb_r": "R", "rgb_g": "G", "rgb_b": "B",
        }
        g_m = extract_optical_light_image(im, opt_map[key])
        vis = cv2.cvtColor(g_m, cv2.COLOR_GRAY2BGR)
    else:
        fg, _ = _extract_rainbow_channel_fg(im, key)
        g_m = (np.clip(fg, 0.0, 1.0) * 255.0).astype(np.uint8) if fg is not None else to_gray(im)
        vis = cv2.cvtColor(g_m, cv2.COLOR_GRAY2BGR)

    p5, p95 = np.percentile(g_m, [5, 95])
    contrast_sc = float(np.clip((float(np.std(g_m)) * 0.6 + float(p95 - p5) * 0.4) / 115.0, 0.0, 1.0))
    return vis, round(contrast_sc, 3)


def render_rainbow_light_gallery(patch_bgr, roi_rect=None, orange_rect=None, bound_body="", bound_pin1=""):
    """產出 16 宮格「純光源濾鏡視圖」資料清單：同一元件範圍同步以 16 種 AOI 虛擬光源渲染對照。"""
    if patch_bgr is None or patch_bgr.size == 0:
        return []
    im_full = cv2.cvtColor(patch_bgr, cv2.COLOR_GRAY2BGR) if patch_bgr.ndim == 2 else patch_bgr
    H_f, W_f = im_full.shape[:2]
    base_roi = roi_rect if (roi_rect and len(roi_rect) == 4) else (orange_rect if (orange_rect and len(orange_rect) == 4) else (0, 0, W_f, H_f))
    rx0 = max(0, min(W_f - 4, int(round(base_roi[0]))))
    ry0 = max(0, min(H_f - 4, int(round(base_roi[1]))))
    rx1 = max(rx0 + 4, min(W_f, int(round(base_roi[2]))))
    ry1 = max(ry0 + 4, min(H_f, int(round(base_roi[3]))))
    roi = im_full[ry0:ry1, rx0:rx1]

    items = []
    for ch_key, short_tag, desc in PURE_LIGHT_GALLERY_16:
        vis, c_sc = render_rainbow_light_preview(roi, ch_key)
        tags = []
        if ch_key == bound_body:
            tags.append("★本體")
        if ch_key == bound_pin1:
            tags.append("★PIN1")
        items.append({
            "is_light_view": True,
            "channel": ch_key,
            "channel_label": rainbow_channel_label(ch_key),
            "shape_tag": short_tag,
            "desc": desc,
            "bound_badge": " ".join(tags),
            "score": c_sc,
            "preview_bgr": vis,
            "rect": [int(rx0), int(ry0), int(rx1), int(ry1)],
            "w_mm": 0.0, "h_mm": 0.0, "dx_px": 0.0, "dy_px": 0.0, "extent": 1.0,
        })
    return items


def _rect_iou(r1, r2):
    ix0, iy0 = max(r1[0], r2[0]), max(r1[1], r2[1])
    ix1, iy1 = min(r1[2], r2[2]), min(r1[3], r2[3])
    iw, ih = max(0, ix1 - ix0), max(0, iy1 - iy0)
    inter = float(iw * ih)
    if inter <= 0.0:
        return 0.0
    a1 = float(max(1, r1[2] - r1[0]) * max(1, r1[3] - r1[1]))
    a2 = float(max(1, r2[2] - r2[0]) * max(1, r2[3] - r2[1]))
    return inter / max(a1 + a2 - inter, 1.0)


def _extract_bound_light_masks(bound_vis, target_mode="body"):
    """直接在已綁定虛擬 AOI 光源渲染圖（如暗場提亮 Gamma、去綠漆、青銀帽、暗場浮雕等）上執行
    暗體／亮體／低彩暗IC本體／邊緣閉合等多極性分割，確保深色 BGA/QFN/電感與亮色元件都能準確重算出橘框或 PIN1 紅框。
    回傳 list of (shape_tag, fg_float32, mask_uint8)。
    """
    if bound_vis is None or bound_vis.size == 0:
        return []
    im = cv2.cvtColor(bound_vis, cv2.COLOR_GRAY2BGR) if bound_vis.ndim == 2 else bound_vis
    H, W = im.shape[:2]
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(g, (3, 3), 0)
    k3 = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    k5 = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    lab = cv2.cvtColor(im, cv2.COLOR_BGR2Lab).astype(np.float32)
    is_colored = float(np.std(lab[:, :, 1]) + np.std(lab[:, :, 2])) > 5.0
    p10, p16, p45, p50, p68, p88, p92 = [float(v) for v in np.percentile(blur, [10, 16, 45, 50, 68, 88, 92])]
    span = max(24.0, p92 - p10)
    fg_dark = np.clip((p88 - blur.astype(np.float32)) / span, 0.0, 1.0).astype(np.float32)
    fg_bright = np.clip((blur.astype(np.float32) - p10) / span, 0.0, 1.0).astype(np.float32)

    out = []
    if target_mode == "pin1":
        ksz = max(9, min(31, (min(H, W) // 3) | 1))
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksz, ksz))
        th = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, ker)
        bh = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, ker)
        if float(np.max(th)) >= 14.0:
            hi_t = max(16.0, float(np.percentile(th, 99)))
            _, mt = cv2.threshold(th, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            out.append(("光源亮點特徵", np.clip(th.astype(np.float32) / hi_t, 0.0, 1.0), mt))
        m_b88 = (blur >= max(p88, p50 + 14.0)).astype(np.uint8) * 255
        out.append(("光源高對比亮點", fg_bright, m_b88))
        if float(np.max(bh)) >= 14.0:
            hi_b = max(16.0, float(np.percentile(bh, 99)))
            _, mb = cv2.threshold(bh, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            out.append(("光源凹點暗標", np.clip(bh.astype(np.float32) / hi_b, 0.0, 1.0), mb))
        m_d16 = (blur <= min(p16, p50 - 12.0)).astype(np.uint8) * 255
        out.append(("光源暗標記", fg_dark, m_d16))
        gm = _grad_mag_u8(blur)
        gm_hi = max(24.0, float(np.percentile(gm, 95)))
        m_ge = (gm >= max(24.0, float(np.percentile(gm, 88)))).astype(np.uint8) * 255
        out.append(("光源浮雕邊緣點", np.clip(gm.astype(np.float32) / gm_hi, 0.0, 1.0), m_ge))
        if is_colored:
            hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
            sat = hsv[:, :, 1].astype(np.float32)
            val = hsv[:, :, 2].astype(np.float32)
            s_eff = sat * np.clip((val - 20.0) / 35.0, 0.0, 1.0)
            s_hi = max(30.0, float(np.percentile(s_eff, 98)))
            m_sat = (s_eff >= max(28.0, float(np.percentile(s_eff, 86)))).astype(np.uint8) * 255
            out.append(("光源彩度極性點", np.clip(s_eff / s_hi, 0.0, 1.0), m_sat))
        return out

    # body 模式：同時覆蓋「低彩暗 IC 本體」「暗體分離」「亮體 Otsu」「梯度閉合外框」與「光源色差本體」
    if is_colored:
        hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
        sat_ok = (hsv[:, :, 1] < 88)
        m_dc = ((blur <= p50) & sat_ok).astype(np.uint8) * 255
        m_dc_clean = cv2.morphologyEx(cv2.morphologyEx(m_dc, cv2.MORPH_OPEN, k3), cv2.MORPH_CLOSE, k3)
        fg_dc = fg_dark * sat_ok.astype(np.float32)
        out.append(("光源低彩暗本體", fg_dc, m_dc_clean))
        m_dc_er = cv2.morphologyEx(cv2.erode(m_dc, k3, iterations=1), cv2.MORPH_CLOSE, k5)
        out.append(("光源緊密暗本體", fg_dc, m_dc_er))

        # 外框對照 Lab 色差（直接在光源圖上分離中央本體與背景）
        bw = max(2, min(5, min(H, W) // 10))
        border_px = np.concatenate([
            lab[:bw, :, :].reshape(-1, 3), lab[-bw:, :, :].reshape(-1, 3),
            lab[:, :bw, :].reshape(-1, 3), lab[:, -bw:, :].reshape(-1, 3),
        ], axis=0)
        bg_l = np.median(border_px, axis=0)
        d_l = np.sqrt(np.sum((lab - bg_l) ** 2, axis=2))
        fg_l = np.clip((d_l - 8.0) / max(18.0, float(np.percentile(d_l, 92)) - 8.0), 0.0, 1.0).astype(np.float32)
        m_l = cv2.morphologyEx(cv2.morphologyEx((fg_l >= 0.45).astype(np.uint8) * 255, cv2.MORPH_OPEN, k3), cv2.MORPH_CLOSE, k3)
        out.append(("光源色差本體", fg_l, m_l))

    # 暗體多尺度分割（不限彩圖，灰階虛擬光源同樣適用）
    m_d45 = cv2.morphologyEx((blur <= p45).astype(np.uint8) * 255, cv2.MORPH_OPEN, k5)
    out.append(("光源核心暗體", fg_dark, m_d45))

    _, m_di = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    m_di_c = cv2.morphologyEx(cv2.morphologyEx(m_di, cv2.MORPH_OPEN, k3), cv2.MORPH_CLOSE, k3)
    out.append(("光源暗體外框", fg_dark, m_di_c))
    m_di_er = cv2.morphologyEx(cv2.erode(m_di, k5, iterations=1), cv2.MORPH_CLOSE, k3)
    out.append(("光源暗體分離", fg_dark, m_di_er))

    # 亮體多尺度分割（適用亮色電容、銀帽、去綠漆／青銀帽／黃銅焊盤／暗場浮雕）
    _, m_bo = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m_bo_c = cv2.morphologyEx(cv2.morphologyEx(m_bo, cv2.MORPH_OPEN, k3), cv2.MORPH_CLOSE, k3)
    out.append(("光源亮體外框", fg_bright, m_bo_c))
    m_bo_er = cv2.morphologyEx(cv2.erode(m_bo, k3, iterations=1), cv2.MORPH_OPEN, k3)
    out.append(("光源緊密亮體", fg_bright, m_bo_er))
    m_b68 = cv2.morphologyEx((blur >= p68).astype(np.uint8) * 255, cv2.MORPH_OPEN, k3)
    out.append(("光源高對比亮體", fg_bright, m_b68))

    # 梯度閉合外框
    gm = _grad_mag_u8(blur)
    gm_hi = max(24.0, float(np.percentile(gm, 95)))
    _, em = cv2.threshold(gm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    closed = cv2.morphologyEx(em, cv2.MORPH_CLOSE, k5, iterations=2)
    cnts_e, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(closed)
    for c in cnts_e:
        if cv2.contourArea(c) >= 24.0:
            cv2.drawContours(filled, [c], -1, 255, -1)
    fg_e = np.maximum(np.clip(gm.astype(np.float32) / gm_hi, 0.0, 1.0) * 0.4, (filled > 0).astype(np.float32) * 0.92).astype(np.float32)
    out.append(("光源邊緣閉合框", fg_e, filled))
    return out


def extract_rainbow_shape_candidates(
    patch_bgr, roi_rect=None, orange_rect=None, ppm_x=10.0, ppm_y=10.0,
    target_mode="body", max_items=16, prefer_channel="", use_bound_light_view=True,
):
    """對指定區域（藍搜尋框或橘框）執行多組彩虹光譜／虛擬光源形狀分割並 NMS 去重，
    回傳最多 16 個真正不同的候選形狀清單，供 4×4 十六宮格浮動選形視窗即時挑選與綁定色差規則。
    若傳入 prefer_channel（已綁定或試算之虛擬光源）且 use_bound_light_view=True，
    會直接以該虛擬光源渲染圖重算所有多極性形狀，並以該光源畫面作為 16 宮格預覽底圖。
    """
    if patch_bgr is None or patch_bgr.size == 0:
        return []
    im_full = cv2.cvtColor(patch_bgr, cv2.COLOR_GRAY2BGR) if patch_bgr.ndim == 2 else patch_bgr
    H_f, W_f = im_full.shape[:2]
    px_mm = max(float(ppm_x or 10.0), 1e-3)
    py_mm = max(float(ppm_y or 10.0), 1e-3)

    if target_mode == "pin1":
        base_roi = orange_rect if (orange_rect and len(orange_rect) == 4) else (0, 0, W_f, H_f)
    else:
        base_roi = roi_rect if (roi_rect and len(roi_rect) == 4) else (0, 0, W_f, H_f)

    rx0 = max(0, min(W_f - 4, int(round(base_roi[0]))))
    ry0 = max(0, min(H_f - 4, int(round(base_roi[1]))))
    rx1 = max(rx0 + 4, min(W_f, int(round(base_roi[2]))))
    ry1 = max(ry0 + 4, min(H_f, int(round(base_roi[3]))))
    roi = im_full[ry0:ry1, rx0:rx1]
    rh, rw = roi.shape[:2]
    roi_area = float(max(1, rw * rh))

    if orange_rect and len(orange_rect) == 4:
        exp_cx = (orange_rect[0] + orange_rect[2]) * 0.5
        exp_cy = (orange_rect[1] + orange_rect[3]) * 0.5
        exp_w = max(8.0, float(orange_rect[2] - orange_rect[0]))
        exp_h = max(8.0, float(orange_rect[3] - orange_rect[1]))
    else:
        exp_cx, exp_cy = (rx0 + rx1) * 0.5, (ry0 + ry1) * 0.5
        exp_w, exp_h = rw * 0.55, rh * 0.55

    if target_mode == "pin1":
        ch_plan = [
            ("rgb_g_minus_r", "綠點極性", False),
            ("lab_a_neg", "偏綠特徵", False),
            ("darkfield_dog", "暗場浮雕點", False),
            ("dark_gamma", "暗場提亮點", False),
            ("spec_free", "去眩光特徵", False),
            ("gold_pad", "金黃標記", False),
            ("silver_cyan", "青銀特徵", False),
            ("no_green", "去綠漆特徵", False),
            ("hsv_sat", "高飽和標記", False),
            ("tophat_bright", "亮點特徵", False),
            ("blackhat_dark", "凹點特徵", False),
            ("lab_b_pos", "黃橘標記", False),
            ("lab_high", "高反差點", False),
            ("clahe_otsu", "同軸去反光", False),
            ("grad_outline", "邊緣標記", False),
            ("rgb_g", "綠通道點", False),
            ("rgb_r", "紅通道點", False),
            ("rgb_b", "藍通道點", False),
        ]
    else:
        ch_plan = [
            ("lab_no_pad", "純本體", False),
            ("lab_no_pad", "緊密本體", True),
            ("no_green", "去綠漆本體", False),
            ("spec_free", "去眩光本體", False),
            ("dark_gamma", "暗場提亮體", False),
            ("darkfield_dog", "暗場浮雕框", False),
            ("silver_cyan", "青銀帽輪廓", False),
            ("gold_pad", "黃銅焊盤框", False),
            ("lab_dark", "完整本體", False),
            ("lab_dark", "細縫分離本體", True),
            ("lab_high", "高反差亮件", False),
            ("b_minus_r", "抑眩光本體", False),
            ("grad_outline", "梯度外輪廓", False),
            ("clahe_otsu", "同軸外框", False),
            ("lab_a_neg", "偏綠本體", False),
            ("lab_b_pos", "偏橘黃本體", False),
            ("hsv_sat", "高飽和元件", False),
            ("rgb_g", "綠通道外框", False),
            ("rgb_b", "藍通道外框", False),
            ("rgb_r", "紅通道外框", False),
            ("adaptive_local", "局部自適應", False),
            ("rgb_g_minus_r", "綠差輪廓", False),
        ]

    lab_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2Lab).astype(np.float32)
    raw_cands = []
    k3 = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    k5 = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    min_body_area = max(32.0, min(roi_area * 0.005, exp_w * exp_h * 0.14))
    pref_ch = str(prefer_channel or "").strip()
    bound_vis = None
    if pref_ch:
        bound_vis, _ = render_rainbow_light_preview(roi, pref_ch)

    def _collect_contours_from_mask(fg_map, mask_u8, ch_key_c, shape_tag_c, tight_split_c=False,
                                    from_bound=False, ref_lab=None):
        if fg_map is None or mask_u8 is None or int(np.count_nonzero(mask_u8)) < 12:
            return
        m_work = mask_u8.copy()
        if not from_bound:
            if target_mode == "body":
                if tight_split_c:
                    m_work = cv2.erode(m_work, k3, iterations=1)
                    m_work = cv2.morphologyEx(m_work, cv2.MORPH_OPEN, k3, iterations=1)
                else:
                    m_work = cv2.morphologyEx(m_work, cv2.MORPH_OPEN, k3, iterations=1)
                    m_work = cv2.morphologyEx(m_work, cv2.MORPH_CLOSE, k3, iterations=1)
            else:
                m_work = cv2.morphologyEx(m_work, cv2.MORPH_OPEN, k3, iterations=1)

        lab_ref = ref_lab if ref_lab is not None else lab_roi
        cnts, _ = cv2.findContours(m_work, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in cnts:
            area = float(cv2.contourArea(cnt))
            x, y, w, h = cv2.boundingRect(cnt)
            if target_mode == "pin1":
                if w < 4 or h < 4 or area < max(12.0, roi_area * 0.004) or area > roi_area * 0.34:
                    continue
                if w > rw * 0.82 and h > rh * 0.82:
                    continue
                pad_f = max(2, min(5, int(round(min(w, h) * 0.16))))
                bx0 = max(rx0, rx0 + x - pad_f)
                by0 = max(ry0, ry0 + y - pad_f)
                bx1 = min(rx1, rx0 + x + w + pad_f)
                by1 = min(ry1, ry0 + y + h + pad_f)
                extent = area / max(float(w * h), 1.0)
                in_fg = float(np.mean(fg_map[y:y + h, x:x + w]))
                ox0, oy0, ox1, oy1 = max(0, x - 4), max(0, y - 4), min(rw, x + w + 4), min(rh, y + h + 4)
                out_lab = lab_ref[oy0:oy1, ox0:ox1]
                in_lab = lab_ref[y:y + h, x:x + w]
                cdist = float(np.linalg.norm(np.mean(in_lab.reshape(-1, 3), axis=0) - np.median(out_lab.reshape(-1, 3), axis=0)))
                contrast_sc = min(1.0, cdist / 45.0)
                compact = min(w, h) / max(float(max(w, h)), 1.0)
                dc = math.hypot(((bx0 + bx1) * 0.5 - exp_cx) / max(exp_w * 0.5, 1.0), ((by0 + by1) * 0.5 - exp_cy) / max(exp_h * 0.5, 1.0))
                polar_bonus = 0.12 if 0.25 <= dc <= 0.95 else 0.0
                score = float(np.clip(0.42 * contrast_sc + 0.28 * in_fg + 0.18 * extent + 0.12 * compact + polar_bonus, 0.0, 1.0))
            else:
                if w < 6 or h < 6 or area < min_body_area or area > roi_area * 0.92:
                    continue
                if tight_split_c:
                    x = max(0, x - 1)
                    y = max(0, y - 1)
                    w = min(rw - x, w + 2)
                    h = min(rh - y, h + 2)
                bx0, by0, bx1, by1 = rx0 + x, ry0 + y, rx0 + x + w, ry0 + y + h
                extent = area / max(float(w * h), 1.0)
                if extent < (0.40 if from_bound else 0.35):
                    continue
                in_fg = float(np.mean(fg_map[y:y + h, x:x + w]))
                sh_m = max(2, min(4, int(round(min(w, h) * 0.06))))
                ox0, oy0, ox1, oy1 = max(0, x - sh_m), max(0, y - sh_m), min(rw, x + w + sh_m), min(rh, y + h + sh_m)
                tot_s = float(np.sum(fg_map[oy0:oy1, ox0:ox1]))
                in_s = float(np.sum(fg_map[y:y + h, x:x + w]))
                out_cnt = max(1, (ox1 - ox0) * (oy1 - oy0) - w * h)
                out_fg = (tot_s - in_s) / float(out_cnt)
                blob_q = float(np.clip(in_fg - 0.75 * out_fg, 0.0, 1.0))
                cx_c, cy_c = (bx0 + bx1) * 0.5, (by0 + by1) * 0.5
                dist_norm = math.hypot((cx_c - exp_cx) / max(rw * 0.5, 1.0), (cy_c - exp_cy) / max(rh * 0.5, 1.0))
                center_sc = math.exp(-dist_norm * dist_norm * 1.6)
                sz_ratio = min(w / exp_w, exp_w / max(w, 1)) * min(h / exp_h, exp_h / max(h, 1))
                sz_sc = float(np.clip(sz_ratio ** 0.55, 0.15, 1.0))
                rect_bonus = 0.06 if (from_bound and extent >= 0.65) else 0.0
                pref_bonus = 0.06 if ch_key_c in ("lab_no_pad", "lab_dark", "grad_outline") else 0.0
                score = float(np.clip(0.34 * blob_q + 0.26 * center_sc + 0.20 * extent + 0.20 * sz_sc + rect_bonus + pref_bonus, 0.0, 1.0))

            cnt_shifted = cnt.copy()
            cnt_shifted[:, 0, 0] += rx0
            cnt_shifted[:, 0, 1] += ry0
            raw_cands.append({
                "rect": [int(bx0), int(by0), int(bx1), int(by1)],
                "w_mm": round((bx1 - bx0) / px_mm, 2),
                "h_mm": round((by1 - by0) / py_mm, 2),
                "dx_px": round((bx0 + bx1) * 0.5 - exp_cx, 1),
                "dy_px": round((by0 + by1) * 0.5 - exp_cy, 1),
                "channel": ch_key_c,
                "channel_label": rainbow_channel_label(ch_key_c),
                "shape_tag": shape_tag_c,
                "score": round(score, 3),
                "extent": round(extent, 2),
                "contour": cnt_shifted,
                "from_bound_light": bool(from_bound),
            })

    # 若指定／綁定了虛擬 AOI 光源（如暗場提亮 Gamma、去綠漆、青銀帽、暗場浮雕等），
    # 直接在該虛擬光源渲染影像上執行暗體／亮體／低彩暗IC／梯度閉合等多極性分割重算橘框或 PIN1 紅框！
    if pref_ch and bound_vis is not None:
        lab_bound = cv2.cvtColor(bound_vis, cv2.COLOR_BGR2Lab).astype(np.float32)
        for b_tag, b_fg, b_mask in _extract_bound_light_masks(bound_vis, target_mode=target_mode):
            _collect_contours_from_mask(b_fg, b_mask, pref_ch, b_tag, tight_split_c=False, from_bound=True, ref_lab=lab_bound)

    # 雙端黑體 SMD 晶片被動元件（01005/0201/0402/0603 電阻、二極體等）：
    # 直接由對齊之雙端亮銀焊帽橋接中間黑體，產出「雙端電阻本體」、「雙端含焊腳」與「中間黑體」候選！
    if target_mode == "body":
        for lv_key, ch_key, tag_full in (
            ("tight", "chip_2term", "雙端電阻本體"),
            ("pad", "chip_2term_pad", "雙端含焊腳"),
        ):
            pairs, _ = _find_two_terminal_chip_pairs(roi, level=lv_key)
            for pr in pairs:
                px0, py0, px1, py1 = pr["rect"]
                pw, ph = px1 - px0, py1 - py0
                if pw < 6 or ph < 6 or (pw * ph) < min_body_area or (pw * ph) > roi_area * 0.92:
                    continue
                bx0, by0, bx1, by1 = rx0 + px0, ry0 + py0, rx0 + px1, ry0 + py1
                cx_c, cy_c = (bx0 + bx1) * 0.5, (by0 + by1) * 0.5
                dist_norm = math.hypot((cx_c - exp_cx) / max(rw * 0.5, 1.0), (cy_c - exp_cy) / max(rh * 0.5, 1.0))
                center_sc = math.exp(-dist_norm * dist_norm * 1.6)
                sz_ratio = min(pw / exp_w, exp_w / max(pw, 1)) * min(ph / exp_h, exp_h / max(ph, 1))
                sz_sc = float(np.clip(sz_ratio ** 0.50, 0.18, 1.0))
                sc_pair = float(np.clip(0.42 * pr["q"] + 0.28 * center_sc + 0.22 * sz_sc + 0.10, 0.0, 1.0))
                if pr["orient"] == "D":
                    cnt_p = pr["hull"].copy()
                    ext_p = float(cv2.contourArea(cnt_p)) / max(float(pw * ph), 1.0)
                else:
                    cnt_p = np.array([[[px0, py0]], [[px1, py0]], [[px1, py1]], [[px0, py1]]], dtype=np.int32)
                    ext_p = 1.0
                cnt_p[:, 0, 0] += rx0
                cnt_p[:, 0, 1] += ry0
                raw_cands.append({
                    "rect": [int(bx0), int(by0), int(bx1), int(by1)],
                    "w_mm": round((bx1 - bx0) / px_mm, 2),
                    "h_mm": round((by1 - by0) / py_mm, 2),
                    "dx_px": round(cx_c - exp_cx, 1),
                    "dy_px": round(cy_c - exp_cy, 1),
                    "channel": ch_key,
                    "channel_label": rainbow_channel_label(ch_key),
                    "shape_tag": tag_full,
                    "score": round(sc_pair, 3),
                    "extent": round(ext_p, 2),
                    "contour": cnt_p,
                    "from_bound_light": bool(pref_ch and pref_ch == ch_key),
                })
                # 另提供「中間黑體」（介於兩亮帽之間的純黑電阻本體）供需要只框中間本體時選用
                if lv_key == "tight" and pr["orient"] in ("V", "H"):
                    mx0, my0, mx1, my1 = pr["bridge_rect"]
                    mw, mh = mx1 - mx0, my1 - my0
                    if mw >= 6 and mh >= 6 and (mw * mh) >= max(24.0, min_body_area * 0.5):
                        mbx0, mby0, mbx1, mby1 = rx0 + mx0, ry0 + my0, rx0 + mx1, ry0 + my1
                        mcx, mcy = (mbx0 + mbx1) * 0.5, (mby0 + mby1) * 0.5
                        md_n = math.hypot((mcx - exp_cx) / max(rw * 0.5, 1.0), (mcy - exp_cy) / max(rh * 0.5, 1.0))
                        mc_sc = math.exp(-md_n * md_n * 1.6)
                        msz_r = min(mw / exp_w, exp_w / max(mw, 1)) * min(mh / exp_h, exp_h / max(mh, 1))
                        msz_sc = float(np.clip(msz_r ** 0.50, 0.18, 1.0))
                        sc_mid = float(np.clip(0.38 * pr["q"] + 0.30 * mc_sc + 0.22 * msz_sc, 0.0, 0.92))
                        cnt_m = np.array([[[mx0, my0]], [[mx1, my0]], [[mx1, my1]], [[mx0, my1]]], dtype=np.int32)
                        cnt_m[:, 0, 0] += rx0
                        cnt_m[:, 0, 1] += ry0
                        raw_cands.append({
                            "rect": [int(mbx0), int(mby0), int(mbx1), int(mby1)],
                            "w_mm": round((mbx1 - mbx0) / px_mm, 2),
                            "h_mm": round((mby1 - mby0) / py_mm, 2),
                            "dx_px": round(mcx - exp_cx, 1),
                            "dy_px": round(mcy - exp_cy, 1),
                            "channel": ch_key,
                            "channel_label": rainbow_channel_label(ch_key),
                            "shape_tag": "中間黑體",
                            "score": round(sc_mid, 3),
                            "extent": 1.0,
                            "contour": cnt_m,
                            "from_bound_light": bool(pref_ch and pref_ch == ch_key),
                        })

    for ch_key, shape_tag, tight_split in ch_plan:
        fg, mask = _extract_rainbow_channel_fg(roi, ch_key)
        _collect_contours_from_mask(fg, mask, ch_key, shape_tag, tight_split_c=tight_split, from_bound=False)

    # 依信心分數排序並跨通道嚴格幾何 NMS 去重（杜絕同顆焊帽被 7 個通道重複佔滿宮格，只留真正不同形狀／尺度）
    # 若已綁定或指定 prefer_channel 虛擬光源，直接由該光源算出的候選形狀排至最前列！
    raw_cands.sort(key=lambda c: (
        0 if c.get("from_bound_light") else (1 if (pref_ch and c["channel"] == pref_ch) else 2),
        -c["score"],
        -c["extent"],
    ))
    iou_thr = 0.68 if target_mode == "pin1" else (0.72 if pref_ch else 0.78)
    kept = []
    for c in raw_cands:
        dup = False
        for k in kept:
            if _rect_iou(c["rect"], k["rect"]) >= iou_thr:
                dup = True
                break
        if not dup:
            kept.append(c)
            if len(kept) >= int(max_items):
                break

    # 為每個候選形狀產生清晰預覽圖（若已套用綁定光源，直接以該光源渲染圖為底圖疊畫發光輪廓線＋候選框）
    use_bvis = bool(use_bound_light_view and bound_vis is not None)
    base_preview = bound_vis if use_bvis else roi
    box_col = (40, 60, 245) if target_mode == "pin1" else (0, 155, 255)
    for c in kept:
        prev = base_preview.copy()
        accent = RAINBOW_CHANNEL_COLORS.get(c["channel"], (0, 230, 180))
        cnt_local = c["contour"].copy()
        cnt_local[:, 0, 0] -= rx0
        cnt_local[:, 0, 1] -= ry0
        overlay = prev.copy()
        cv2.drawContours(overlay, [cnt_local], -1, accent, -1)
        prev = cv2.addWeighted(prev, 0.78, overlay, 0.22, 0.0)
        cv2.drawContours(prev, [cnt_local], -1, accent, max(1, min(2, min(rw, rh) // 80 + 1)))
        lx0, ly0, lx1, ly1 = c["rect"][0] - rx0, c["rect"][1] - ry0, c["rect"][2] - rx0, c["rect"][3] - ry0
        cv2.rectangle(prev, (lx0, ly0), (lx1, ly1), box_col, max(1, min(2, min(rw, rh) // 90 + 1)))
        c["preview_bgr"] = prev
        c["light_view_channel"] = pref_ch if use_bvis else ""
    return kept


def _lab_foreground_u8(bgr, body_channel=""):
    """快速局部前景輪廓圖（0~255），若品名已透過 16 宮格綁定特定彩虹色差通道則優先採用，讓深色電感與亮色元件都能緊貼外輪廓對位。"""
    if body_channel and body_channel in RAINBOW_CHANNEL_LABELS:
        fg, _ = _extract_rainbow_channel_fg(bgr, body_channel)
        if fg is not None:
            return (np.clip(fg, 0.0, 1.0) * 255.0).astype(np.uint8)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2Lab).astype(np.float32)
    L = lab[:, :, 0]
    p15 = float(np.percentile(L, 15))
    if p15 <= 28.0:
        bg_mask = L <= max(p15, 10.0)
        bg_lab = np.median(lab[bg_mask], axis=0) if np.count_nonzero(bg_mask) >= 10 else np.array([0.0, 128.0, 128.0], dtype=np.float32)
    else:
        wh_l, ww_l = L.shape[:2]
        rm_y, rm_x = max(2, wh_l // 7), max(2, ww_l // 7)
        ring = np.zeros((wh_l, ww_l), dtype=bool)
        ring[:rm_y, :] = True
        ring[-rm_y:, :] = True
        ring[:, :rm_x] = True
        ring[:, -rm_x:] = True
        bg_lab = np.median(lab[ring], axis=0)
    d_lab = np.sqrt(np.sum((lab - bg_lab) ** 2, axis=2))
    return (np.clip((d_lab - 6.0) / 14.0, 0.0, 1.0) * 255.0).astype(np.uint8)


def _build_body_align_mask(rw, rh, feature_list):
    """建立本體對位遮罩（255=本體、0=排除之特徵帶）：
    對於已學習 PIN1／極性點的元件，對位階段排除會橫向印刷漂移的局部極性點區域（保留外圈 14% 實體邊框），
    防止深色均勻電感因亮綠點偏移 20~50 px 而被整顆拖飛偏離實體中心。
    """
    if not feature_list or rw < 12 or rh < 12:
        return None
    mask = np.full((rh, rw), 255, dtype=np.uint8)
    aspect_tall = rh >= 1.18 * rw
    aspect_wide = rw >= 1.18 * rh
    for feat in feature_list:
        rect = feat.get("rect") or feat.get("rel_rect")
        if not rect or len(rect) != 4:
            continue
        x0, y0, x1, y1 = [int(round(v)) for v in rect]
        cx_rel = ((x0 + x1) * 0.5) / max(float(rw), 1.0)
        cy_rel = ((y0 + y1) * 0.5) / max(float(rh), 1.0)
        px0, py0 = max(0, x0 - 4), max(0, y0 - 4)
        px1, py1 = min(rw, x1 + 4), min(rh, y1 + 4)
        mask[py0:py1, px0:px1] = 0
        if aspect_tall and (cy_rel <= 0.42 or cy_rel >= 0.58):
            bx0, bx1 = max(4, int(round(rw * 0.14))), min(rw - 4, int(round(rw * 0.86)))
            by0, by1 = max(0, y0 - 6), min(rh, y1 + 6)
            if bx1 > bx0 and by1 > by0:
                mask[by0:by1, bx0:bx1] = 0
        elif aspect_wide and (cx_rel <= 0.42 or cx_rel >= 0.58):
            by0, by1 = max(4, int(round(rh * 0.14))), min(rh - 4, int(round(rh * 0.86)))
            bx0, bx1 = max(0, x0 - 6), min(rw, x1 + 6)
            if bx1 > bx0 and by1 > by0:
                mask[by0:by1, bx0:bx1] = 0
    if float(np.mean(mask > 0)) < 0.55:
        return None
    return mask


def _score_body_excluding_rects(ref_patch, aligned_tgt, exclude_rects, model_mode="hybrid_aoi", onnx_path=""):
    """僅在已學習特徵點（PIN1）已於合法同極性端驗證通過後呼叫：
    排除標準件與實測件局部偏移特徵點的小範圍（其餘本體面積須 >=60%），重算元件本體四模態分數，
    避免深色電感僅因綠點於同極性側內橫向印刷公差（20~40 px）就被誤壓成 0.46 NG。
    """
    if ref_patch is None or aligned_tgt is None or ref_patch.shape[:2] != aligned_tgt.shape[:2]:
        return None, None
    rh, rw = ref_patch.shape[:2]
    bm = np.ones((rh, rw), dtype=bool)
    for rect in (exclude_rects or []):
        if not rect or len(rect) != 4:
            continue
        x0, y0, x1, y1 = [int(round(v)) for v in rect]
        bm[max(0, y0 - 2):min(rh, y1 + 2), max(0, x0 - 2):min(rw, x1 + 2)] = False
    if float(np.mean(bm)) < 0.60:
        return None, None

    rc_clahe = _apply_clahe(to_gray(ref_patch))
    tc_clahe = _apply_clahe(to_gray(aligned_tgt))
    rv = rc_clahe[bm].astype(np.float32)
    tv = tc_clahe[bm].astype(np.float32)
    sr, st = float(np.std(rv)), float(np.std(tv))
    if sr < 4.0 or st < 4.0:
        return None, None
    s_clahe = float(np.clip(float(np.mean((rv - float(np.mean(rv))) * (tv - float(np.mean(tv))))) / max(sr * st, 1e-6), -1.0, 1.0))

    # 遮罩內梯度餘弦（內縮 2 px 避免遮罩邊界假梯度）
    bm_e = cv2.erode(bm.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    if int(np.count_nonzero(bm_e)) >= 16:
        f1, f2 = rc_clahe.astype(np.float32), tc_clahe.astype(np.float32)
        gx1, gy1 = cv2.Sobel(f1, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(f1, cv2.CV_32F, 0, 1, ksize=3)
        gx2, gy2 = cv2.Sobel(f2, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(f2, cv2.CV_32F, 0, 1, ksize=3)
        n1 = float(math.sqrt(float(np.sum(gx1[bm_e] ** 2 + gy1[bm_e] ** 2))))
        n2 = float(math.sqrt(float(np.sum(gx2[bm_e] ** 2 + gy2[bm_e] ** 2))))
        if n1 < 1e-4 and n2 < 1e-4:
            s_grad = 1.0
        elif n1 < 1e-4 or n2 < 1e-4:
            s_grad = 0.0
        else:
            dot = float(np.sum(gx1[bm_e] * gx2[bm_e] + gy1[bm_e] * gy2[bm_e])) / (n1 * n2)
            er = (2.0 * n1 * n2 + 25.0) / (n1 * n1 + n2 * n2 + 25.0)
            s_grad = float(np.clip(max(0.0, dot) * (0.30 + 0.70 * er), 0.0, 1.0))
    else:
        s_grad = _compute_grad_cosine(rc_clahe, tc_clahe)

    # 遮罩內 SSIM
    x_f, y_f = rc_clahe.astype(np.float32), tc_clahe.astype(np.float32)
    C1, C2 = 6.5025, 58.5225
    if rh >= 7 and rw >= 7:
        ux = cv2.GaussianBlur(x_f, (5, 5), 1.2)
        uy = cv2.GaussianBlur(y_f, (5, 5), 1.2)
        uxx = cv2.GaussianBlur(x_f * x_f, (5, 5), 1.2) - ux * ux
        uyy = cv2.GaussianBlur(y_f * y_f, (5, 5), 1.2) - uy * uy
        uxy = cv2.GaussianBlur(x_f * y_f, (5, 5), 1.2) - ux * uy
        smap = ((2.0 * ux * uy + C1) * (2.0 * uxy + C2)) / np.maximum((ux * ux + uy * uy + C1) * (np.maximum(0.0, uxx) + np.maximum(0.0, uyy) + C2), 1e-6)
        s_ssim = float(np.clip(float(np.mean(smap[bm])), 0.0, 1.0))
    else:
        s_ssim = _compute_ssim(rc_clahe, tc_clahe)

    # 遮罩內 Lab 色度相似度
    s_lab = None
    if ref_patch.ndim == 3 and aligned_tgt.ndim == 3:
        lab1 = cv2.cvtColor(ref_patch, cv2.COLOR_BGR2LAB).astype(np.float32)
        lab2 = cv2.cvtColor(aligned_tgt, cv2.COLOR_BGR2LAB).astype(np.float32)
        dab = np.hypot(lab1[:, :, 1] - lab2[:, :, 1], lab1[:, :, 2] - lab2[:, :, 2])
        s_lab = float(np.clip(math.exp(-float(np.mean(dab[bm])) / 18.0), 0.0, 1.0))

    if model_mode == "edge_pin1":
        parts = [("clahe", s_clahe, 0.30), ("grad", s_grad, 0.46), ("ssim", s_ssim, 0.16)]
        if s_lab is not None:
            parts.append(("lab", s_lab, 0.08))
    else:
        parts = [("clahe", s_clahe, 0.34), ("grad", s_grad, 0.30), ("ssim", s_ssim, 0.18)]
        if s_lab is not None:
            parts.append(("lab", s_lab, 0.18))
    if model_mode == "onnx_hybrid" and OFFLINE_ONNX_ENGINE.load_model(onnx_path):
        s_onnx = OFFLINE_ONNX_ENGINE.cosine_similarity(ref_patch, aligned_tgt)
        if s_onnx is not None:
            parts.append(("onnx", s_onnx, 0.55))

    w_sum = sum(w for _, _, w in parts)
    final_sc = sum(v * w for _, v, w in parts) / max(w_sum, 1e-6)
    breakdown = {k: round(float(v), 3) for k, v, _ in parts}
    return float(np.clip(final_sc, -1.0, 1.0)), breakdown


def match_component_patch(ref_patch, target_area, model_mode="hybrid_aoi", onnx_path="", feature_list=None, body_channel=""):
    """離線 AOI 核心比對函式（雙階段：次像素精準定位 + 多模態特徵融合評分）。
    當傳入已學習之 feature_list（如 PIN1 綠點）且搜尋區大於元件本體時，定位階段優先採用「排除極性點本體遮罩＋Lab／指定彩虹色差外輪廓」，
    避免深色均勻電感被印刷橫移之單一亮綠點把整個主框拉飛偏離本體。
    回傳 (score: float, ox: float, oy: float, breakdown: dict)
    """
    if ref_patch is None or target_area is None or ref_patch.size == 0 or target_area.size == 0:
        return -1.0, 0.0, 0.0, {}
    rh, rw = ref_patch.shape[:2]
    th, tw = target_area.shape[:2]
    if th < rh or tw < rw:
        return -1.0, 0.0, 0.0, {}

    r_gray, t_gray = to_gray(ref_patch), to_gray(target_area)

    # 舊版相容單通道 ZNCC
    if model_mode == "legacy_zncc":
        res = cv2.matchTemplate(t_gray, r_gray, cv2.TM_CCOEFF_NORMED)
        _, mx, _, loc = cv2.minMaxLoc(res)
        ox = float(loc[0] + rw / 2.0 - tw / 2.0)
        oy = float(loc[1] + rh / 2.0 - th / 2.0)
        sc = float(mx) if np.isfinite(mx) else 0.0
        return sc, ox, oy, {"zncc": round(sc, 3)}

    # Stage 1: CLAHE + Sobel 梯度雙通道抗反光次像素定位（有學習 PIN1 或已綁定彩虹色差通道時優先採本體輪廓對位防拉偏）
    rc_clahe, tc_clahe = _apply_clahe(r_gray), _apply_clahe(t_gray)
    rc_grad, tc_grad = _grad_mag_u8(rc_clahe), _grad_mag_u8(tc_clahe)

    comb_map = None
    if feature_list and (th > rh or tw > rw):
        align_mask = _build_body_align_mask(rw, rh, feature_list)
        if align_mask is not None and float(np.std(rc_clahe[align_mask > 0])) >= 6.0:
            try:
                map_cm = np.nan_to_num(
                    cv2.matchTemplate(tc_clahe, rc_clahe, cv2.TM_CCOEFF_NORMED, mask=align_mask),
                    nan=-1.0, posinf=-1.0, neginf=-1.0,
                )
                cand_map = map_cm
                if ref_patch.ndim == 3 and target_area.ndim == 3:
                    rfg = _lab_foreground_u8(ref_patch, body_channel=body_channel)
                    tfg = _lab_foreground_u8(target_area, body_channel=body_channel)
                    if float(np.std(rfg)) >= 12.0 and float(np.std(tfg)) >= 12.0:
                        map_fg = np.nan_to_num(
                            cv2.matchTemplate(tfg, rfg, cv2.TM_CCOEFF_NORMED),
                            nan=-1.0, posinf=-1.0, neginf=-1.0,
                        )
                        fg_w = 0.50 if body_channel else 0.40
                        cand_map = (1.0 - fg_w) * map_cm + fg_w * map_fg
                if float(np.max(cand_map)) > 0.15:
                    comb_map = cand_map
            except Exception:
                comb_map = None

    if comb_map is None:
        map_c = cv2.matchTemplate(tc_clahe, rc_clahe, cv2.TM_CCOEFF_NORMED)
        if float(np.std(rc_grad)) > 1.5 and float(np.std(tc_grad)) > 1.5:
            map_g = cv2.matchTemplate(tc_grad, rc_grad, cv2.TM_CCOEFF_NORMED)
            comb_map = 0.55 * np.nan_to_num(map_c, nan=0.0) + 0.45 * np.nan_to_num(map_g, nan=0.0)
        else:
            comb_map = np.nan_to_num(map_c, nan=0.0)
        # 若無學習 PIN1 但使用者已透過 16 宮格為該品名指定了彩虹本體色差通道，融合該通道外輪廓以穩定對位
        if body_channel and body_channel in RAINBOW_CHANNEL_LABELS and (th > rh or tw > rw) and ref_patch.ndim == 3 and target_area.ndim == 3:
            try:
                rfg = _lab_foreground_u8(ref_patch, body_channel=body_channel)
                tfg = _lab_foreground_u8(target_area, body_channel=body_channel)
                if float(np.std(rfg)) >= 12.0 and float(np.std(tfg)) >= 12.0:
                    map_fg = np.nan_to_num(cv2.matchTemplate(tfg, rfg, cv2.TM_CCOEFF_NORMED), nan=0.0)
                    comb_map = 0.72 * comb_map + 0.28 * map_fg
            except Exception:
                pass

    _, _, _, loc = cv2.minMaxLoc(comb_map)
    sub_x, sub_y = _subpixel_peak(comb_map, loc[0], loc[1])
    ix = max(0, min(tw - rw, int(round(sub_x))))
    iy = max(0, min(th - rh, int(round(sub_y))))
    ox = float(sub_x + rw / 2.0 - tw / 2.0)
    oy = float(sub_y + rh / 2.0 - th / 2.0)

    aligned_tgt = target_area[iy:iy + rh, ix:ix + rw]
    aligned_tc = tc_clahe[iy:iy + rh, ix:ix + rw]

    # Stage 2: 四模態工業 AOI 精細評分
    s_clahe = _compute_zncc(rc_clahe, aligned_tc)
    s_grad = _compute_grad_cosine(rc_clahe, aligned_tc)
    s_ssim = _compute_ssim(rc_clahe, aligned_tc)
    s_lab = _compute_lab_chroma_score(ref_patch, aligned_tgt)

    parts = []
    if model_mode == "edge_pin1":
        parts = [("clahe", s_clahe, 0.30), ("grad", s_grad, 0.46), ("ssim", s_ssim, 0.16)]
        if s_lab is not None:
            parts.append(("lab", s_lab, 0.08))
    else:
        parts = [("clahe", s_clahe, 0.34), ("grad", s_grad, 0.30), ("ssim", s_ssim, 0.18)]
        if s_lab is not None:
            parts.append(("lab", s_lab, 0.18))

    if model_mode == "onnx_hybrid":
        if OFFLINE_ONNX_ENGINE.load_model(onnx_path):
            s_onnx = OFFLINE_ONNX_ENGINE.cosine_similarity(ref_patch, aligned_tgt)
            if s_onnx is not None:
                parts.append(("onnx", s_onnx, 0.55))

    w_sum = sum(w for _, _, w in parts)
    final_sc = sum(v * w for _, v, w in parts) / max(w_sum, 1e-6)
    breakdown = {k: round(float(v), 3) for k, v, _ in parts}
    return float(np.clip(final_sc, -1.0, 1.0)), ox, oy, breakdown


def match_score(ref_patch, target_area, model_mode="hybrid_aoi", onnx_path=""):
    sc, ox, oy, _ = match_component_patch(ref_patch, target_area, model_mode=model_mode, onnx_path=onnx_path)
    return sc, ox, oy


def check_ref_features(target_comp_patch, feature_list, pad_px=6, light_channel=None, allow_polarity_band=False, prefer_channel=""):
    """比對標準件位號內已學習的所有特徵點／PIN1 點（支援多光源光譜通道同步驗證、CIE Lab 色度把關與 16 宮格指定色差通道增強）。
    - feature_list: [{'name': str, 'rect' (或 'rel_rect'): [x0,y0,x1,y1], 'min_score': float, 'tpl' (或 'img'): ndarray}]
    - allow_polarity_band=True（比對階段啟用）：對於長寬比 >=1.18 的兩端長方形極性元件（如電感 PIND_0605），
      若原始小搜尋框未命中，會以嚴格 Lab 色度把關在「同一極性半邊（絕不跨越中線）」內自動搜尋橫向印刷公差之 PIN1 點；
      180° 反向不良品、缺點不良品或正方形 IC 90° 誤轉皆維持嚴格判 NG！
    - prefer_channel：若使用者於 16 宮格替此品名指定了 PIN1 彩虹色差通道（如 rgb_g_minus_r / lab_a_neg / tophat_bright），
      峰值定位時融合該高反差通道，防止背景或焊盤反光搶走極性點。
    回傳 (all_ok: bool, details: list[dict])，每筆 detail 另含 matched_rect 與 shift_px 供本體評分聯動。
    """
    if not feature_list:
        return True, []
    if target_comp_patch is None or target_comp_patch.size == 0:
        return False, [{"name": f.get("name", "PIN1"), "score": -1.0, "min_score": float(f.get("min_score", 0.70)), "ok": False} for f in feature_list]

    tgt_src = extract_optical_light_image(target_comp_patch, light_channel) if light_channel else target_comp_patch
    th_t, tw_t = tgt_src.shape[:2]

    def _score_in_window(ref_src, sub, win_x0, win_y0, require_color=False):
        rg, sg = to_gray(ref_src), to_gray(sub)
        rh_f, rw_f = rg.shape[:2]
        if sg.shape[0] < rh_f or sg.shape[1] < rw_f:
            return -1.0, None
        res_zncc = np.nan_to_num(cv2.matchTemplate(sg, rg, cv2.TM_CCOEFF_NORMED), nan=-1.0)
        use_color = (light_channel is None and ref_src.ndim == 3 and sub.ndim == 3)
        chroma_sim_map = None
        is_chromatic = False
        if use_color:
            r_lab = cv2.cvtColor(ref_src, cv2.COLOR_BGR2Lab).astype(np.float32)
            s_lab = cv2.cvtColor(sub, cv2.COLOR_BGR2Lab).astype(np.float32)
            ab_dev = np.hypot(r_lab[:, :, 1] - 128.0, r_lab[:, :, 2] - 128.0)
            is_chromatic = float(np.percentile(ab_dev, 85)) >= 16.0
            if is_chromatic or require_color:
                sq_a = cv2.matchTemplate(s_lab[:, :, 1], r_lab[:, :, 1], cv2.TM_SQDIFF)
                sq_b = cv2.matchTemplate(s_lab[:, :, 2], r_lab[:, :, 2], cv2.TM_SQDIFF)
                chroma_rms = np.sqrt(np.maximum(0.0, (sq_a + sq_b) / max(float(rg.size), 1.0)))
                chroma_sim_map = np.exp(-chroma_rms / 28.0)
                peak_map = np.maximum(0.0, res_zncc) * (0.45 + 0.55 * chroma_sim_map)
            else:
                peak_map = res_zncc
            # 若品名綁定了 16 宮格指定的 PIN1 彩虹通道，融合該通道定位峰值
            if prefer_channel and prefer_channel in RAINBOW_CHANNEL_LABELS:
                try:
                    rf_p, _ = _extract_rainbow_channel_fg(ref_src, prefer_channel)
                    sf_p, _ = _extract_rainbow_channel_fg(sub, prefer_channel)
                    if rf_p is not None and sf_p is not None and float(np.std(rf_p)) >= 0.06 and float(np.std(sf_p)) >= 0.06:
                        res_pref = np.nan_to_num(cv2.matchTemplate(sf_p, rf_p, cv2.TM_CCOEFF_NORMED), nan=0.0)
                        peak_map = 0.65 * peak_map + 0.35 * np.maximum(0.0, res_pref)
                except Exception:
                    pass
        else:
            peak_map = res_zncc

        _, _, _, loc = cv2.minMaxLoc(peak_map)
        ix, iy = int(loc[0]), int(loc[1])
        zncc_raw = float(res_zncc[iy, ix]) if np.isfinite(res_zncc[iy, ix]) else 0.0
        aligned_sg = sg[iy:iy + rh_f, ix:ix + rw_f]
        std_r, std_s = float(np.std(rg)), float(np.std(aligned_sg))
        c_ratio = (2.0 * std_r * std_s + 2.0) / (std_r * std_r + std_s * std_s + 2.0)
        g_cos = _compute_grad_cosine(rg, aligned_sg)
        sc_val = float(np.clip((0.55 * max(0.0, zncc_raw) + 0.45 * g_cos) * c_ratio, 0.0, 1.0))
        if chroma_sim_map is not None and is_chromatic:
            cs = float(chroma_sim_map[iy, ix])
            color_gate = min(1.0, cs / 0.72) if cs >= 0.35 else (cs * 0.5)
            sc_val *= color_gate
        mrect = [int(win_x0 + ix), int(win_y0 + iy), int(win_x0 + ix + rw_f), int(win_y0 + iy + rh_f)]
        return float(np.clip(sc_val, 0.0, 1.0)), mrect

    all_ok = True
    details = []
    for feat in feature_list:
        fimg = feat.get("tpl")
        if fimg is None:
            fimg = feat.get("img")
        rect = feat.get("rect") or feat.get("rel_rect")
        if fimg is None or fimg.size == 0 or not rect or len(rect) != 4:
            continue
        ref_src = extract_optical_light_image(fimg, light_channel) if light_channel else fimg
        x0, y0, x1, y1 = [int(round(v)) for v in rect]
        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        rw_f, rh_f = max(1, x1 - x0), max(1, y1 - y0)
        srect = feat.get("search_rect")
        if srect and len(srect) == 4:
            sx0, sy0, sx1, sy1 = [int(round(v)) for v in srect]
            if sx0 > sx1:
                sx0, sx1 = sx1, sx0
            if sy0 > sy1:
                sy0, sy1 = sy1, sy0
            sx0 = max(0, min(tw_t, min(sx0, x0)))
            sy0 = max(0, min(th_t, min(sy0, y0)))
            sx1 = max(0, min(tw_t, max(sx1, x1)))
            sy1 = max(0, min(th_t, max(sy1, y1)))
            if sx1 > sx0 and sy1 > sy0:
                sub = tgt_src[sy0:sy1, sx0:sx1]
                wx0, wy0 = sx0, sy0
            else:
                sw_f, sh_f = rw_f + 2 * pad_px, rh_f + 2 * pad_px
                sub = safe_crop(tgt_src, cx, cy, sw_f, sh_f)
                wx0, wy0 = int(round(cx - sw_f / 2.0)), int(round(cy - sh_f / 2.0))
        else:
            f_pad = max(1, int(feat.get("search_pad_px", pad_px)))
            if allow_polarity_band and min(tw_t, th_t) >= 100:
                f_pad = max(f_pad, int(round(0.08 * min(tw_t, th_t))))
            sw_f, sh_f = rw_f + 2 * f_pad, rh_f + 2 * f_pad
            sub = safe_crop(tgt_src, cx, cy, sw_f, sh_f)
            wx0, wy0 = int(round(cx - sw_f / 2.0)), int(round(cy - sh_f / 2.0))

        sc, mrect = _score_in_window(ref_src, sub, wx0, wy0, require_color=False)
        thr = float(feat.get("min_score", 0.70))

        # 兩端長方形極性元件（長寬比 >=1.18，如電感 PIND_0605）同極性半邊安全搜尋：
        # 容許綠點／極性點於「同一極性端內」橫向印刷漂移，嚴格以 50% 中線阻隔，180° 反向與正方形 IC 90° 轉向仍必判 NG！
        if allow_polarity_band and sc < thr:
            cx_rel = cx / max(float(tw_t), 1.0)
            cy_rel = cy / max(float(th_t), 1.0)
            px0 = py0 = px1 = py1 = None
            if th_t >= 1.18 * tw_t:
                if cy_rel <= 0.42:
                    px0, py0, px1, py1 = 0, 0, tw_t, max(y1 + 2, int(round(th_t * 0.48)))
                elif cy_rel >= 0.58:
                    px0, py0, px1, py1 = 0, min(y0 - 2, int(round(th_t * 0.52))), tw_t, th_t
            elif tw_t >= 1.18 * th_t:
                if cx_rel <= 0.42:
                    px0, py0, px1, py1 = 0, 0, max(x1 + 2, int(round(tw_t * 0.48))), th_t
                elif cx_rel >= 0.58:
                    px0, py0, px1, py1 = min(x0 - 2, int(round(tw_t * 0.52))), 0, tw_t, th_t
            if px0 is not None:
                px0, py0 = max(0, px0), max(0, py0)
                px1, py1 = min(tw_t, px1), min(th_t, py1)
                if (px1 - px0) >= ref_src.shape[1] and (py1 - py0) >= ref_src.shape[0]:
                    sub_pol = tgt_src[py0:py1, px0:px1]
                    sc_pol, mrect_pol = _score_in_window(ref_src, sub_pol, px0, py0, require_color=True)
                    if sc_pol > sc:
                        sc, mrect = sc_pol, mrect_pol

        ok = sc >= thr
        if not ok:
            all_ok = False
        shift_px = 0.0
        if mrect is not None:
            mcx = (mrect[0] + mrect[2]) * 0.5
            mcy = (mrect[1] + mrect[3]) * 0.5
            shift_px = round(float(math.hypot(mcx - cx, mcy - cy)), 1)
        details.append({
            "name": feat.get("name", "PIN1"),
            "score": round(sc, 3),
            "min_score": thr,
            "ok": ok,
            "rect": [x0, y0, x1, y1],
            "matched_rect": mrect,
            "shift_px": shift_px,
        })
    return all_ok, details


def _snap_feature_in_target(ar_main, rot_tpl, t_rect, t_srect=None, g_px=10.0, g_py=10.0):
    """在目標主料小圖中為旋轉後的 PIN1／特徵點執行「色彩＋灰度＋梯度」聯合吸附，並支援同極性半邊安全救援：
    1. 第一階段在 t_srect（未自訂時依解析度自動縮放 ±max(8, 0.14*ppm) px）內搜尋，結合 ZNCC、梯度餘弦、
       對比係數與 BGR 色彩相似度，防止亮白／橘色焊盤邊緣搶走綠色／特定色 PIN1 點。
    2. 第二階段（同極性半邊救援）：若第一階段未達標 (<0.60) 且特徵具明顯極性方向，僅於「同一極性半邊」內搜尋
       （絕不跨越中線進入 180° 反向半邊），達 >=0.65 才吸附，可修正同極性側橫向位置差異且維持 180° 反向必抓 NG。
    3. 吸附位移 (sdx, sdy) 時同步平移 t_srect，確保 PIN1 專屬搜尋框跟著特徵移動而不貼邊失效。
    4. 若裁切區為無紋理黑體 (std < 3.0) 且匹配分數 < 0.45，保留旋轉樣板 rot_tpl 而非存成空白黑塊。
    回傳 (new_t_rect, new_t_srect, ar_crop, best_score)
    """
    th, tw = ar_main.shape[:2]
    ox0, oy0, ox1, oy1 = [int(v) for v in t_rect]
    rw, rh = max(3, ox1 - ox0), max(3, oy1 - oy0)
    ox0 = max(0, min(tw - rw, ox0))
    oy0 = max(0, min(th - rh, oy0))
    ox1, oy1 = min(tw, ox0 + rw), min(th, oy0 + rh)
    orig_rect = (ox0, oy0, ox1, oy1)

    tpl_resized = None
    if rot_tpl is not None and rot_tpl.size > 0:
        if rot_tpl.shape[1] != rw or rot_tpl.shape[0] != rh:
            tpl_resized = cv2.resize(rot_tpl, (rw, rh), interpolation=cv2.INTER_AREA)
        else:
            tpl_resized = rot_tpl.copy()

    def _ensure_bgr(im):
        if im.ndim == 2:
            return cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
        return im

    def _search_win(wx0, wy0, wx1, wy1):
        if tpl_resized is None:
            return None
        wx0 = max(0, min(tw - rw, int(wx0)))
        wy0 = max(0, min(th - rh, int(wy0)))
        wx1 = max(wx0 + rw, min(tw, int(wx1)))
        wy1 = max(wy0 + rh, min(th, int(wy1)))
        win_bgr = ar_main[wy0:wy1, wx0:wx1]
        if win_bgr.shape[0] < rh or win_bgr.shape[1] < rw:
            return None
        rg = to_gray(tpl_resized)
        sg = to_gray(win_bgr)
        std_r = float(np.std(rg))
        if std_r <= 2.0 or float(np.std(sg)) <= 2.0:
            return None
        res_z = cv2.matchTemplate(sg, rg, cv2.TM_CCOEFF_NORMED)
        res_z = np.where(np.isfinite(res_z), res_z, 0.0)
        win_f = _ensure_bgr(win_bgr).astype(np.float32)
        tpl_f = _ensure_bgr(tpl_resized).astype(np.float32)
        sq = cv2.matchTemplate(win_f, tpl_f, cv2.TM_SQDIFF)
        rmse = np.sqrt(np.maximum(0.0, sq / max(1.0, float(3 * rh * rw))))
        col_map = np.exp(-((rmse / 42.0) ** 2))
        coarse = 0.50 * np.maximum(0.0, res_z) + 0.50 * col_map

        best_hit = None
        mh, mw = coarse.shape[:2]
        rad_y, rad_x = max(1, rh // 2), max(1, rw // 2)
        for _ in range(4):
            _, mv, _, loc = cv2.minMaxLoc(coarse)
            if not np.isfinite(mv) or mv < 0.0:
                break
            ix, iy = int(loc[0]), int(loc[1])
            zncc_v = float(res_z[iy, ix])
            col_v = float(col_map[iy, ix])
            aligned_sg = sg[iy:iy + rh, ix:ix + rw]
            std_s = float(np.std(aligned_sg))
            c_ratio = (2.0 * std_r * std_s + 2.0) / (std_r * std_r + std_s * std_s + 2.0)
            g_cos = _compute_grad_cosine(rg, aligned_sg)
            sc = float(np.clip((0.45 * max(0.0, zncc_v) + 0.25 * g_cos) * c_ratio + 0.30 * col_v, 0.0, 1.0))
            if best_hit is None or sc > best_hit[2]:
                best_hit = (wx0 + ix, wy0 + iy, sc)
            coarse[max(0, iy - rad_y):min(mh, iy + rad_y + 1), max(0, ix - rad_x):min(mw, ix + rad_x + 1)] = -1.0
        return best_hit

    # 第一階段：於旋轉後的搜尋框（或依解析度縮放的預設半徑）內聯合吸附
    if t_srect is not None:
        w1x0, w1y0, w1x1, w1y1 = [int(v) for v in t_srect]
    else:
        rx_def = max(8, int(round(0.14 * max(float(g_px or 10.0), 1.0))))
        ry_def = max(8, int(round(0.14 * max(float(g_py or 10.0), 1.0))))
        w1x0, w1y0 = max(0, ox0 - rx_def), max(0, oy0 - ry_def)
        w1x1, w1y1 = min(tw, ox1 + rx_def), min(th, oy1 + ry_def)
    w1x0, w1y0 = max(0, min(w1x0, ox0)), max(0, min(w1y0, oy0))
    w1x1, w1y1 = min(tw, max(w1x1, ox1)), min(th, max(w1y1, oy1))

    new_rect = orig_rect
    best_sc = 0.0
    snapped = False
    hit1 = _search_win(w1x0, w1y0, w1x1, w1y1)
    if hit1 is not None:
        best_sc = hit1[2]
        if hit1[2] >= 0.60:
            nx0, ny0 = hit1[0], hit1[1]
            new_rect = (nx0, ny0, min(tw, nx0 + rw), min(th, ny0 + rh))
            snapped = True

    # 第二階段（同極性半邊安全救援）：補償同極性端不同橫向偏移（如右上／左上或左中），但嚴禁跨越至 180° 反向半邊
    if not snapped and tpl_resized is not None:
        dx_c = ((ox0 + ox1) / 2.0) / max(float(tw), 1.0) - 0.5
        dy_c = ((oy0 + oy1) / 2.0) / max(float(th), 1.0) - 0.5
        if max(abs(dx_c), abs(dy_c)) >= 0.10:
            if abs(dy_c) >= abs(dx_c):
                if dy_c < 0.0:
                    w2 = (0, 0, tw, max(oy1, int(round(th * 0.58))))
                else:
                    w2 = (0, min(oy0, int(round(th * 0.42))), tw, th)
            else:
                if dx_c < 0.0:
                    w2 = (0, 0, max(ox1, int(round(tw * 0.58))), th)
                else:
                    w2 = (min(ox0, int(round(tw * 0.42))), 0, tw, th)
            hit2 = _search_win(*w2)
            if hit2 is not None and hit2[2] > best_sc:
                best_sc = hit2[2]
            if hit2 is not None and hit2[2] >= 0.65:
                nx0, ny0 = hit2[0], hit2[1]
                new_rect = (nx0, ny0, min(tw, nx0 + rw), min(th, ny0 + rh))
                snapped = True

    # 若發生吸附位移，同步平移 t_srect，避免 PIN1 貼在搜尋框邊界而失效
    new_srect = t_srect
    if t_srect is not None:
        sdx = new_rect[0] - orig_rect[0]
        sdy = new_rect[1] - orig_rect[1]
        sx0 = max(0, min(new_rect[0], int(t_srect[0]) + sdx))
        sy0 = max(0, min(new_rect[1], int(t_srect[1]) + sdy))
        sx1 = min(tw, max(new_rect[2], int(t_srect[2]) + sdx))
        sy1 = min(th, max(new_rect[3], int(t_srect[3]) + sdy))
        new_srect = (sx0, sy0, sx1, sy1)

    ar_crop = ar_main[new_rect[1]:new_rect[3], new_rect[0]:new_rect[2]].copy()
    if (
        best_sc < 0.45
        and tpl_resized is not None
        and ar_crop.size > 0
        and float(np.std(to_gray(ar_crop))) < 3.0
        and float(np.std(to_gray(tpl_resized))) > 5.0
    ):
        ar_crop = tpl_resized.copy()
    return new_rect, new_srect, ar_crop, best_sc


def _snap_component_body_near_coord(
    img, cx, cy, sw, sh, ppm_x=10.0, ppm_y=10.0,
    ref_tpl=None, max_shift_frac=0.45, max_shift_mm=0.35, min_blob_gain=0.14,
    body_channel="",
):
    """在指定 CAD 座標 (cx, cy) 附近自動追蹤色差圖塊（CIE Lab 細縫邊界＋色彩一致度積分圖，支援 16 宮格指定之彩虹色差通道）並結合可選之旋轉參考樣板，
    將因座標偏移而裁到一半形狀的元件自動拉回元件正中心。
    - 採用貼緊元件邊緣的細縫外環（2~4 px）與低門檻飽和前景，深黑綠電感與亮色電容權重平等，不被相鄰亮件搶走。
    - 加入框內 Lab 色差離散度懲罰與滿箱置中保護，已置中元件（含小於實體之預設方框）絕不飄移。
    - 位移上限嚴格受限於元件自身寬高的 <=45%（且 <=0.35mm），絕不誤跳至相鄰同款元件。
    回傳 (dx_px, dy_px, score, mode_tag)
    """
    if img is None or img.size == 0 or sw < 6.0 or sh < 6.0:
        return 0.0, 0.0, 0.0, "none"
    H, W = img.shape[:2]
    bw = max(8, int(round(sw)))
    bh = max(8, int(round(sh)))
    sx = max(2, int(round(min(bw * max_shift_frac, max(8.0, max_shift_mm * max(float(ppm_x or 10.0), 1.0))))))
    sy = max(2, int(round(min(bh * max_shift_frac, max(8.0, max_shift_mm * max(float(ppm_y or 10.0), 1.0))))))
    # 高密度 SMT 元件間的黑縫僅 2~4 px，外環 moat 必須貼緊元件邊緣，不可寬到跨入隔壁元件
    shell = max(2, min(4, int(round(min(bw, bh) * 0.06))))
    pad_x = bw // 2 + sx + shell + 4
    pad_y = bh // 2 + sy + shell + 4
    x0, y0 = int(round(cx)) - pad_x, int(round(cy)) - pad_y
    x1, y1 = x0 + 2 * pad_x, y0 + 2 * pad_y

    src_x0, src_y0 = max(0, x0), max(0, y0)
    src_x1, src_y1 = min(W, x1), min(H, y1)
    if src_x1 <= src_x0 + 4 or src_y1 <= src_y0 + 4:
        return 0.0, 0.0, 0.0, "none"
    win = np.zeros((y1 - y0, x1 - x0, 3), dtype=np.uint8)
    sub_src = img[src_y0:src_y1, src_x0:src_x1]
    if sub_src.ndim == 2:
        sub_src = cv2.cvtColor(sub_src, cv2.COLOR_GRAY2BGR)
    win[src_y0 - y0:src_y1 - y0, src_x0 - x0:src_x1 - x0] = sub_src

    # Stage A：CIE Lab 局部色差前景（或使用者於 16 宮格綁定之彩虹色差通道）＋四邊細縫對稱性＋框內色彩一致度評分
    lab = cv2.cvtColor(win, cv2.COLOR_BGR2Lab).astype(np.float32)
    fg = None
    is_two_term_chip = body_channel in ("chip_2term", "chip_2term_pad")
    if body_channel and body_channel in RAINBOW_CHANNEL_LABELS:
        fg_ch, _ = _extract_rainbow_channel_fg(win, body_channel)
        if fg_ch is not None and float(np.std(fg_ch)) >= 0.05:
            fg = fg_ch.astype(np.float32)
    if fg is None:
        L = lab[:, :, 0]
        p15 = float(np.percentile(L, 15))
        if p15 <= 28.0:
            bg_mask = L <= max(p15, 10.0)
            bg_lab = np.median(lab[bg_mask], axis=0) if np.count_nonzero(bg_mask) >= 10 else np.array([0.0, 128.0, 128.0], dtype=np.float32)
        else:
            wh_l, ww_l = L.shape[:2]
            rm_y, rm_x = max(2, wh_l // 7), max(2, ww_l // 7)
            ring = np.zeros((wh_l, ww_l), dtype=bool)
            ring[:rm_y, :] = True
            ring[-rm_y:, :] = True
            ring[:, :rm_x] = True
            ring[:, -rm_x:] = True
            bg_lab = np.median(lab[ring], axis=0)
        d_lab = np.sqrt(np.sum((lab - bg_lab) ** 2, axis=2))
        # 固定低門檻飽和（d_lab >= 20 即視為完整前景 1.0），深色電感與亮色電容權重平等
        fg = np.clip((d_lab - 6.0) / 14.0, 0.0, 1.0).astype(np.float32)
        # 針對未指定色差通道的黑體 2 端晶片電阻（兩端白銀帽＋中間黑體 L≈0）：
        # 若視窗內存在尺寸吻合目標框且中間前景空洞 (<0.38) 的高信心對稱雙端晶片，自動切用乾淨雙端橋接前景以排除微弱綠銅線干擾！
        auto_pairs, auto_caps = _find_two_terminal_chip_pairs(win, level="tight")
        matched_auto = []
        for pr in auto_pairs:
            px0, py0, px1, py1 = pr["rect"]
            pw_p, ph_p = px1 - px0, py1 - py0
            if pr["q"] >= 0.65 and (0.50 * bw <= pw_p <= 1.65 * bw) and (0.50 * bh <= ph_p <= 1.65 * bh):
                mx0, my0, mx1, my1 = pr["bridge_rect"]
                if mx1 > mx0 and my1 > my0 and float(np.mean(fg[my0:my1, mx0:mx1])) < 0.38:
                    matched_auto.append(pr)
        if matched_auto:
            fg_clean = np.zeros_like(fg)
            for pr in matched_auto:
                px0, py0, px1, py1 = pr["rect"]
                if pr["orient"] == "D":
                    pm_d = np.zeros(fg.shape[:2], dtype=np.uint8)
                    cv2.drawContours(pm_d, [pr["hull"]], -1, 255, -1)
                    fg_clean[pm_d > 0] = 0.78
                else:
                    fg_clean[py0:py1, px0:px1] = 0.78
                if auto_caps is not None:
                    sub_c = (auto_caps[py0:py1, px0:px1] > 0)
                    fg_clean[py0:py1, px0:px1][sub_c] = 1.0
            fg = fg_clean
            is_two_term_chip = True
    ii_fg = cv2.integral(fg)
    ii_L = cv2.integral(lab[:, :, 0])
    ii_L2 = cv2.integral(lab[:, :, 0] ** 2)
    ii_a = cv2.integral(lab[:, :, 1])
    ii_a2 = cv2.integral(lab[:, :, 1] ** 2)
    ii_b = cv2.integral(lab[:, :, 2])
    ii_b2 = cv2.integral(lab[:, :, 2] ** 2)

    wh, ww = win.shape[:2]
    cx_w, cy_w = ww // 2, wh // 2
    cw_c = max(4, int(round(bw * 0.65)))
    ch_c = max(4, int(round(bh * 0.65)))
    in_area = float(bw * bh)
    core_area = float(cw_c * ch_c)
    lr_area = float(shell * bh)
    tb_area = float(bw * shell)
    out_area = float((bw + 2 * shell) * (bh + 2 * shell) - bw * bh)
    coh_w = 0.0 if is_two_term_chip else 0.25

    def _rsum(ii, rx0, ry0, rx1, ry1):
        return ii[ry1, rx1] - ii[ry0, rx1] - ii[ry1, rx0] + ii[ry0, rx0]

    def _eval_blob(dx_i, dy_i):
        bx0 = cx_w + dx_i - bw // 2
        by0 = cy_w + dy_i - bh // 2
        bx1, by1 = bx0 + bw, by0 + bh
        ox0, oy0 = bx0 - shell, by0 - shell
        ox1, oy1 = bx1 + shell, by1 + shell
        if ox0 < 0 or oy0 < 0 or ox1 > ww or oy1 > wh:
            return -9.0, 0.0, 0.0
        s_in = _rsum(ii_fg, bx0, by0, bx1, by1)
        s_tot = _rsum(ii_fg, ox0, oy0, ox1, oy1)
        ccx0 = bx0 + (bw - cw_c) // 2
        ccy0 = by0 + (bh - ch_c) // 2
        s_core = _rsum(ii_fg, ccx0, ccy0, ccx0 + cw_c, ccy0 + ch_c)
        s_L = _rsum(ii_fg, ox0, by0, bx0, by1) / lr_area
        s_R = _rsum(ii_fg, bx1, by0, ox1, by1) / lr_area
        s_T = _rsum(ii_fg, bx0, oy0, bx1, by0) / tb_area
        s_B = _rsum(ii_fg, bx0, by1, bx1, oy1) / tb_area
        m_in = s_in / in_area
        m_core = s_core / core_area
        m_out = (s_tot - s_in) / max(out_area, 1.0)
        asym = abs(s_L - s_R) + abs(s_T - s_B)
        vL = max(0.0, _rsum(ii_L2, bx0, by0, bx1, by1) / in_area - (_rsum(ii_L, bx0, by0, bx1, by1) / in_area) ** 2)
        va = max(0.0, _rsum(ii_a2, bx0, by0, bx1, by1) / in_area - (_rsum(ii_a, bx0, by0, bx1, by1) / in_area) ** 2)
        vb = max(0.0, _rsum(ii_b2, bx0, by0, bx1, by1) / in_area - (_rsum(ii_b, bx0, by0, bx1, by1) / in_area) ** 2)
        coh_pen = coh_w * min(1.0, math.sqrt(vL + va + vb) / 85.0)
        dist_pen = 0.08 * ((dx_i / max(float(sx), 1.0)) ** 2 + (dy_i / max(float(sy), 1.0)) ** 2)
        sc = float(m_in + 0.30 * m_core - 0.35 * asym - 0.45 * m_out - coh_pen - dist_pen)
        return sc, float(m_in), float(m_core)

    base_sc, base_in, base_core = _eval_blob(0, 0)
    best_sc, best_in, best_core, best_dx, best_dy = base_sc, base_in, base_core, 0, 0
    step = 2 if max(sx, sy) > 16 else 1
    for dy_i in range(-sy, sy + 1, step):
        for dx_i in range(-sx, sx + 1, step):
            sc, mi, mc = _eval_blob(dx_i, dy_i)
            if sc > best_sc:
                best_sc, best_in, best_core, best_dx, best_dy = sc, mi, mc, dx_i, dy_i
    if step > 1:
        for dy_i in range(max(-sy, best_dy - 2), min(sy, best_dy + 2) + 1):
            for dx_i in range(max(-sx, best_dx - 2), min(sx, best_dx + 2) + 1):
                sc, mi, mc = _eval_blob(dx_i, dy_i)
                if sc > best_sc:
                    best_sc, best_in, best_core, best_dx, best_dy = sc, mi, mc, dx_i, dy_i
    blob_gain = best_sc - base_sc
    in_gain = best_in - base_in
    core_gain = best_core - base_core

    # Stage B：若有同品名旋轉樣板 ref_tpl，結合外型樣板精細鎖心；僅在原位未滿箱或鎖心後顯著改善時才套用，絕不拉偏已置中元件
    if ref_tpl is not None and ref_tpl.size > 0:
        tpl_r = cv2.resize(ref_tpl, (bw, bh), interpolation=cv2.INTER_AREA) if (ref_tpl.shape[1] != bw or ref_tpl.shape[0] != bh) else ref_tpl
        area = safe_crop(img, cx, cy, bw + 2.0 * sx, bh + 2.0 * sy)
        if area.shape[0] >= bh and area.shape[1] >= bw:
            tsc, tdx, tdy, _ = match_component_patch(tpl_r, area, model_mode="hybrid_aoi", body_channel=body_channel)
            if np.isfinite(tsc) and tsc >= 0.55 and abs(tdx) <= sx + 1 and abs(tdy) <= sy + 1:
                t_sc, t_in, _t_core = _eval_blob(int(round(tdx)), int(round(tdy)))
                t_gain = t_sc - base_sc
                t_in_gain = t_in - base_in
                if t_sc >= 0.25 and (
                    (t_gain >= max(0.08, float(min_blob_gain) * 0.55) and (t_in_gain >= 0.04 or base_in < 0.85))
                    or (tsc >= 0.72 and t_in_gain >= 0.08 and t_gain >= 0.04)
                ):
                    return float(tdx), float(tdy), float(tsc), "template+blob"

    if best_sc >= 0.25 and blob_gain >= float(min_blob_gain) and (
        in_gain >= 0.05 or (base_in < 0.85 and core_gain >= 0.07) or (blob_gain >= 0.26 and in_gain >= -0.02)
    ):
        return float(best_dx), float(best_dy), float(best_sc), "color_blob"
    return 0.0, 0.0, float(base_sc), "none"


def multi_light_recheck_component(
    refs, feats, primary_tu, sec_unit_tuples, cx, cy, sw, sh,
    search_px_x, search_px_y, sec_thr,
    enable_spectral=True, spectral_channels=None,
    model_mode="hybrid_aoi", onnx_path="",
    ref_feats=None, body_channel="", pin1_channel="",
):
    """離線 AOI 多光源二次檢引擎：
    針對初檢疑似 NG 的元件，依序執行：
      1) 實拍副光源大圖二次檢（同軸光／低角光／側藍光等多張 AOI 實拍影像）
      2) 多光譜光學通道二次檢（CLAHE 去反光、R 低角紅光、G 中角綠光、B 高角藍光、B-R 抑眩光等）
    只有元件本體達標【且】所有已學 PIN1／特徵點（含該代料專屬特徵點）亦在該光源通過時，才判定二次檢救回 `OK(二次檢)`。
    """
    if not refs:
        return {"rescued": False, "best_score": -1.0, "ox": 0.0, "oy": 0.0, "light_tag": "", "note": "", "feat_ok": False}

    def _active_feats_and_tpl(best_idx):
        tpl = refs[best_idx] if (0 <= best_idx < len(refs)) else refs[0]
        if ref_feats and 0 <= best_idx < len(ref_feats) and ref_feats[best_idx]:
            return ref_feats[best_idx], tpl
        return feats, refs[0]

    best_overall = {"score": -1.0, "ox": 0.0, "oy": 0.0, "tag": "", "feat_ok": True, "feat_note": ""}

    # (A) 實拍異光源 AOI 大圖二次檢（1 張實拍副光源高分通過 + PIN1 通過即可確認良品）
    for light_label, sec_tu, sdx, sdy in (sec_unit_tuples or []):
        area = safe_crop(sec_tu, cx + sdx, cy + sdy, sw + 2.0 * search_px_x, sh + 2.0 * search_px_y)
        best = (-1.0, 0.0, 0.0, 0)
        for idx_r, rp in enumerate(refs):
            f_for_r = ref_feats[idx_r] if (ref_feats and 0 <= idx_r < len(ref_feats) and ref_feats[idx_r]) else feats
            sc, ox, oy, _ = match_component_patch(
                rp, area, model_mode=model_mode, onnx_path=onnx_path,
                feature_list=f_for_r, body_channel=body_channel,
            )
            if sc > best[0]:
                best = (sc, ox, oy, idx_r)
        f_ok, f_det = True, []
        best_sc = best[0]
        active_feats, ref_tpl = _active_feats_and_tpl(best[3])
        if active_feats:
            mp_w = float(ref_tpl.shape[1]) if (ref_tpl is not None and ref_tpl.size > 0) else sw
            mp_h = float(ref_tpl.shape[0]) if (ref_tpl is not None and ref_tpl.size > 0) else sh
            mp = safe_crop(sec_tu, cx + sdx + best[1], cy + sdy + best[2], mp_w, mp_h)
            if ref_tpl is not None and mp.shape[:2] != ref_tpl.shape[:2]:
                mp = cv2.resize(mp, (ref_tpl.shape[1], ref_tpl.shape[0]), interpolation=cv2.INTER_AREA)
            f_ok, f_det = check_ref_features(mp, active_feats, allow_polarity_band=True, prefer_channel=pin1_channel)
            if f_ok and ref_tpl is not None:
                excl = []
                for fd in f_det:
                    if fd.get("shift_px", 0.0) >= 4.0 and fd.get("matched_rect"):
                        excl.append(fd.get("rect"))
                        excl.append(fd.get("matched_rect"))
                if excl:
                    bsc, _ = _score_body_excluding_rects(ref_tpl, mp, excl, model_mode=model_mode, onnx_path=onnx_path)
                    if bsc is not None and bsc > best_sc:
                        best_sc = bsc
        if best_sc > best_overall["score"]:
            best_overall = {"score": best_sc, "ox": best[1], "oy": best[2], "tag": f"副光源[{light_label}]", "feat_ok": f_ok}
        if best_sc >= sec_thr and f_ok:
            f_tag = (f"，特徵OK({','.join(d['name'] for d in f_det)})") if f_det else ""
            return {
                "rescued": True, "best_score": best_sc, "ox": best[1], "oy": best[2],
                "light_tag": f"副光源:{light_label}",
                "note": f"二次檢PASS［副光源 {light_label}: {best_sc:.3f} ≥ {sec_thr:.2f}{f_tag}］",
                "feat_ok": True,
            }

    # (B) 多光譜光學通道二次檢（排除單一波長表面反光／眩光造成的假性 NG）
    if enable_spectral and primary_tu is not None:
        ch_list = spectral_channels or [k for k, _ in MULTI_LIGHT_CHANNELS]
        ch_names = dict(MULTI_LIGHT_CHANNELS)
        passed_channels = []
        area_full = safe_crop(primary_tu, cx, cy, sw + 2.0 * search_px_x, sh + 2.0 * search_px_y)
        for ch_key in ch_list:
            t_ch = extract_optical_light_image(area_full, ch_key)
            if t_ch is None:
                continue
            best_ch = (-1.0, 0.0, 0.0, 0)
            for idx_r, rp in enumerate(refs):
                r_ch = extract_optical_light_image(rp, ch_key)
                if r_ch is None:
                    continue
                f_for_r = ref_feats[idx_r] if (ref_feats and 0 <= idx_r < len(ref_feats) and ref_feats[idx_r]) else feats
                # 對比度守門：防止缺件空焊盤在單一色光通道誤過
                sr = float(np.std(to_gray(r_ch)))
                sc_ch, ox_ch, oy_ch, _ = match_component_patch(r_ch, t_ch, model_mode="edge_pin1", feature_list=f_for_r)
                ix = max(0, min(t_ch.shape[1] - r_ch.shape[1], int(round(ox_ch + t_ch.shape[1] / 2.0 - r_ch.shape[1] / 2.0))))
                iy = max(0, min(t_ch.shape[0] - r_ch.shape[0], int(round(oy_ch + t_ch.shape[0] / 2.0 - r_ch.shape[0] / 2.0))))
                st = float(np.std(to_gray(t_ch[iy:iy + r_ch.shape[0], ix:ix + r_ch.shape[1]])))
                if max(sr, st) > 1e-3 and (min(sr, st) / max(sr, st)) < 0.42:
                    sc_ch *= 0.55
                if sc_ch > best_ch[0]:
                    best_ch = (sc_ch, ox_ch, oy_ch, idx_r)

            f_ok, f_det = True, []
            ch_sc = best_ch[0]
            active_feats, ref_tpl = _active_feats_and_tpl(best_ch[3])
            if active_feats:
                mp_w = float(ref_tpl.shape[1]) if (ref_tpl is not None and ref_tpl.size > 0) else sw
                mp_h = float(ref_tpl.shape[0]) if (ref_tpl is not None and ref_tpl.size > 0) else sh
                mp = safe_crop(primary_tu, cx + best_ch[1], cy + best_ch[2], mp_w, mp_h)
                if ref_tpl is not None and mp.shape[:2] != ref_tpl.shape[:2]:
                    mp = cv2.resize(mp, (ref_tpl.shape[1], ref_tpl.shape[0]), interpolation=cv2.INTER_AREA)
                f_ok, f_det = check_ref_features(mp, active_feats, light_channel=ch_key, allow_polarity_band=True, prefer_channel=pin1_channel)
                if f_ok and ref_tpl is not None:
                    excl = []
                    for fd in f_det:
                        if fd.get("shift_px", 0.0) >= 4.0 and fd.get("matched_rect"):
                            excl.append(fd.get("rect"))
                            excl.append(fd.get("matched_rect"))
                    if excl:
                        r_ch_ref = extract_optical_light_image(ref_tpl, ch_key)
                        m_ch_tgt = extract_optical_light_image(mp, ch_key)
                        if r_ch_ref is not None and m_ch_tgt is not None:
                            bsc, _ = _score_body_excluding_rects(r_ch_ref, m_ch_tgt, excl, model_mode="edge_pin1")
                            if bsc is not None and bsc > ch_sc:
                                ch_sc = bsc

            if ch_sc > best_overall["score"]:
                best_overall = {"score": ch_sc, "ox": best_ch[1], "oy": best_ch[2], "tag": ch_names.get(ch_key, ch_key), "feat_ok": f_ok}
            if ch_sc >= sec_thr and f_ok:
                passed_channels.append((ch_key, ch_names.get(ch_key, ch_key), ch_sc, best_ch[1], best_ch[2], best_ch[3]))

        # 至少 2 個互補光譜通道通過（彩色影像需至少含 1 組真實色光光譜通道，且去眩光 Lab 色度一致，防止錯色料僅靠外型／單波段巧合誤過）
        has_spectral_ok = (primary_tu.ndim == 2) or any(str(c[0]).upper() in MULTI_LIGHT_SPECTRAL_KEYS for c in passed_channels)
        if len(passed_channels) >= 2 and has_spectral_ok:
            passed_channels.sort(key=lambda x: x[2], reverse=True)
            top_ch = passed_channels[0]
            chroma_ok = True
            chroma_sc = 1.0
            if primary_tu.ndim == 3:
                _, ref_top = _active_feats_and_tpl(top_ch[5])
                if ref_top is not None and ref_top.ndim == 3 and ref_top.size > 0:
                    mp_c = safe_crop(primary_tu, cx + top_ch[3], cy + top_ch[4], float(ref_top.shape[1]), float(ref_top.shape[0]))
                    if mp_c.shape[:2] != ref_top.shape[:2]:
                        mp_c = cv2.resize(mp_c, (ref_top.shape[1], ref_top.shape[0]), interpolation=cv2.INTER_AREA)
                    lab_r = cv2.cvtColor(ref_top, cv2.COLOR_BGR2Lab).astype(np.float32)
                    lab_t = cv2.cvtColor(mp_c, cv2.COLOR_BGR2Lab).astype(np.float32)
                    # 排除爆白鏡面眩光像素 (L>220)，僅比較真實漫反射色度 (a*, b*)
                    valid_c = (lab_r[:, :, 0] <= 220.0) & (lab_t[:, :, 0] <= 220.0)
                    dab = np.hypot(lab_r[:, :, 1] - lab_t[:, :, 1], lab_r[:, :, 2] - lab_t[:, :, 2])
                    mean_dab = float(np.mean(dab[valid_c])) if float(np.mean(valid_c)) >= 0.35 else float(np.mean(dab))
                    chroma_sc = float(np.clip(math.exp(-mean_dab / 18.0), 0.0, 1.0))
                    if chroma_sc < 0.42:
                        chroma_ok = False
            if chroma_ok:
                tags = ", ".join(f"{c[0]}:{c[2]:.2f}" for c in passed_channels[:3])
                return {
                    "rescued": True, "best_score": top_ch[2], "ox": top_ch[3], "oy": top_ch[4],
                    "light_tag": f"多光譜({top_ch[0]})",
                    "note": f"二次檢PASS［多光譜 {len(passed_channels)} 通道通過: {tags}］",
                    "feat_ok": True,
                }
            return {
                "rescued": False, "best_score": round(top_ch[2] * chroma_sc, 3),
                "ox": top_ch[3], "oy": top_ch[4],
                "light_tag": f"多光譜({top_ch[0]})",
                "note": f"二次檢駁回［去眩光Lab色度不符 {chroma_sc:.2f}<0.42，疑似錯色料］",
                "feat_ok": True,
            }

    fail_tag = f"二次檢未過(最高 {best_overall['tag']}={best_overall['score']:.2f})" if best_overall["tag"] else "二次檢未過"
    return {
        "rescued": False, "best_score": best_overall["score"],
        "ox": best_overall["ox"], "oy": best_overall["oy"],
        "light_tag": best_overall["tag"], "note": fail_tag,
        "feat_ok": best_overall["feat_ok"],
    }


def default_align_mark_cfg(name="點 1"):
    return {
        "name": name, "unit_no": 1, "cad_x": None, "cad_y": None,
        "mark_rect": None, "search_rect": None, "ref_center": None,
        "rgb_channel": "gray", "binarize": False, "bin_mode": "manual", "bin_thr": 128,
        "min_score": 0.70, "last_score": None, "last_pos": None, "mean_rgb": None,
    }


def default_recipe(bd="", device="", machine_model="ALL", process="", process_type="", bd_code=""):
    return {
        "bd": bd,
        "program": {"device": device, "bd": bd_code, "machine_model": machine_model, "process": process, "process_type": process_type},
        "build": APP_BUILD,
        "panel": {
            "rows": 3, "cols": 10, "blocks": 1, "block_cols": [], "block_anchors": [],
            "unit_w": 10.0, "unit_h": 40.0,
            "pitch_x": 0.0, "pitch_y": 0.0, "ref_unit": 1, "block_gap_mm": 0.0, "expand_from_unit": False,
            "start_corner": "RB", "col_first": True, "serpentine": False,
            "mirror": False, "block_continuous": True, "skip_units": [],
        },
        "coords": {
            "file": "", "unit": "um", "origin": "center",
            "flip_x": False, "flip_y": False, "rot90": False,
            "off_x": 0.0, "off_y": 0.0, "rows": [],
            "teach_anchors": [], "teach_unit_rect": None, "ref_offset_mm": {},
        },
        "alignment": {
            "mode": "panel_first",
            "panel_marks": [default_align_mark_cfg("大板 1")],
            "unit_marks": [default_align_mark_cfg("小板 1")],
        },
        "crop_mm": {"C": 1.0, "R": 1.0, "L": 1.6, "U": 3.0, "Y": 2.5, "RT": 1.0, "*": 1.5},
        "compare": {
            "threshold": 0.65,
            "search_mm": 0.3,
            "vision_model": "hybrid_aoi",
            "onnx_path": "",
            "multi_light_recheck": True,
            "spectral_recheck": True,
            "sec_threshold": 0.62,
            "spec_rules": {},
        },
        "smd_bom": {"file": "", "selected_type": "", "filter_nc": True, "smd_types": [], "rows": []},
        "fullboard": {},
        "compmap": {},
        "machines": {},
        "history": [],
    }


def np2pix(img):
    if img is None or img.size == 0:
        return QPixmap()
    if img.ndim == 2:
        img_c = np.ascontiguousarray(img)
        h, w = img_c.shape
        q = QImage(img_c.data, w, h, w, QImage.Format_Grayscale8)
        return QPixmap.fromImage(q)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    if not rgb.flags["C_CONTIGUOUS"]:
        rgb = np.ascontiguousarray(rgb)
    h, w, _ = rgb.shape
    q = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888)
    return QPixmap.fromImage(q)


def _get_local_cache_dir():
    base = os.environ.get("LOCALAPPDATA") or tempfile.gettempdir()
    d = os.path.join(base, "Auto_PIN1_Cache")
    try:
        os.makedirs(d, exist_ok=True)
        return d
    except Exception:
        return ""


def read_bytes_cached(path, min_cache_bytes=262144, max_cache_files=24):
    """對大型檔案（如 NAS 上數十 MB 的 fov_image.jpg 與 golden_pack.zip）提供本機 SSD 讀取快取。
    快取鍵包含「完整路徑 + 檔案大小 + 修改時間 (mtime_ns)」，只要 NAS 檔案有異動即自動失效並重新下載，絕不讀到舊檔。
    """
    path = normalize_file_path(path)
    if not path:
        return None
    try:
        st = os.stat(path)
    except Exception:
        return None
    if st.st_size <= 0:
        return None
    if st.st_size < min_cache_bytes:
        try:
            with open(path, "rb") as f:
                return f.read()
        except Exception:
            return None

    cdir = _get_local_cache_dir()
    cpath = ""
    if cdir:
        h = hashlib.md5(os.path.abspath(path).lower().encode("utf-8", errors="ignore")).hexdigest()[:16]
        cpath = os.path.join(cdir, f"{h}_{st.st_size}_{st.st_mtime_ns}.bin")
        try:
            if os.path.isfile(cpath):
                with open(cpath, "rb") as f:
                    data = f.read()
                if len(data) == st.st_size:
                    try:
                        os.utime(cpath, None)
                    except Exception:
                        pass
                    return data
        except Exception:
            pass

    try:
        with open(path, "rb") as f:
            data = f.read()
    except Exception:
        return None

    if cpath and data:
        try:
            tmp_p = cpath + f".{os.getpid()}.tmp"
            with open(tmp_p, "wb") as f:
                f.write(data)
            os.replace(tmp_p, cpath)
            # 自動維持最多 max_cache_files 份快取，避免佔用本機磁碟空間
            bins = sorted(
                (e for e in os.scandir(cdir) if e.is_file() and e.name.endswith(".bin")),
                key=lambda e: e.stat().st_mtime,
                reverse=True,
            )
            for old_e in bins[max_cache_files:]:
                try:
                    os.remove(old_e.path)
                except Exception:
                    pass
        except Exception:
            pass
    return data


def imread_any(path):
    path = normalize_file_path(path)
    if not path:
        return None
    try:
        raw = read_bytes_cached(path, min_cache_bytes=262144)
        if not raw:
            return None
        return cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    except Exception:
        return None


def imwrite_any(path, img):
    ext = os.path.splitext(path)[1] or ".png"
    ok, buf = cv2.imencode(ext, img)
    if ok:
        with open(path, "wb") as f:
            f.write(buf.tobytes())
    return ok


def now_ms_stamp():
    """跨平台（Windows/Linux）毫秒時間戳記；避免 Windows UCRT 的 time.strftime('%f') 拋出 ValueError 導致按鈕靜默失效。"""
    t = time.time()
    return f"{time.strftime('%Y%m%d%H%M%S', time.localtime(t))}{int((t % 1.0) * 1000):03d}"


# ======================================================================
#  Google 簡約淺色風樣式表 + 強制淺色 Palette
# ======================================================================

class WheelLockFilter(QObject):
    """全域鎖定所有下拉選單與輸入框（QComboBox / QSpinBox / QDoubleSpinBox / QLineEdit）的滑鼠滾輪，
    防止捲動面板時誤改參數；同時將滾輪平滑轉發給外層 QScrollArea（不影響捲動頁面、大圖縮放與展開後清單捲動）。"""

    def eventFilter(self, obj, event):
        if event.type() == QEvent.Wheel and isinstance(obj, (QComboBox, QAbstractSpinBox, QLineEdit)):
            event.ignore()
            p = obj.parentWidget()
            while p is not None:
                if isinstance(p, QScrollArea):
                    QApplication.sendEvent(p.viewport(), event)
                    break
                p = p.parentWidget()
            return True
        return super().eventFilter(obj, event)


def apply_google_light_theme(app):
    if getattr(app, "_google_light_applied", False):
        return
    app.setStyle("Fusion")
    pal = QPalette()
    pal.setColor(QPalette.Window, QColor("#f8f9fa"))
    pal.setColor(QPalette.WindowText, QColor("#202124"))
    pal.setColor(QPalette.Base, QColor("#ffffff"))
    pal.setColor(QPalette.AlternateBase, QColor("#f1f3f4"))
    pal.setColor(QPalette.ToolTipBase, QColor("#202124"))
    pal.setColor(QPalette.ToolTipText, QColor("#ffffff"))
    pal.setColor(QPalette.Text, QColor("#202124"))
    pal.setColor(QPalette.Button, QColor("#ffffff"))
    pal.setColor(QPalette.ButtonText, QColor("#202124"))
    pal.setColor(QPalette.BrightText, QColor("#d93025"))
    pal.setColor(QPalette.Highlight, QColor("#1a73e8"))
    pal.setColor(QPalette.HighlightedText, QColor("#ffffff"))
    pal.setColor(QPalette.PlaceholderText, QColor("#80868b"))
    app.setPalette(pal)
    if not hasattr(app, "_wheel_lock_filter"):
        flt = WheelLockFilter(app)
        app.installEventFilter(flt)
        app._wheel_lock_filter = flt
    app._google_light_applied = True


GOOGLE_LIGHT_QSS = """
QMainWindow, QWidget {
    background-color: #f8f9fa;
    color: #202124;
    font-family: "Microsoft JhengHei UI", "Segoe UI", "Noto Sans TC", sans-serif;
    font-size: 12px;
}
QToolTip {
    background-color: #202124;
    color: #ffffff;
    border: 1px solid #3c4043;
    border-radius: 4px;
    padding: 4px 8px;
}
QFrame#HeaderBar, QFrame#ModeBar {
    background-color: #ffffff;
    border-bottom: 1px solid #dadce0;
}
QFrame#SectionCard {
    background-color: #ffffff;
    border: 1px solid #dadce0;
    border-radius: 8px;
}
QWidget#TabPage {
    background-color: #ffffff;
}
QLabel {
    background-color: transparent;
    color: #202124;
}
QLabel#TitleBadge {
    color: #1a73e8;
    font-size: 16px;
    font-weight: bold;
}
QLabel#ProgramPreview {
    background-color: #e8f0fe;
    color: #174ea6;
    border: 1px solid #aecbfa;
    border-radius: 6px;
    padding: 3px 10px;
    font-weight: bold;
}
QLabel#SectionTitle {
    color: #1a73e8;
    font-weight: bold;
    font-size: 13px;
}
QLabel#MutedLabel {
    color: #5f6368;
    font-size: 11px;
}
QLabel#ThumbBox {
    background-color: #f1f3f4;
    border: 1px solid #dadce0;
    border-radius: 6px;
    color: #5f6368;
}
QLabel#StatusBarPill {
    background-color: #ffffff;
    border: 1px solid #dadce0;
    border-radius: 6px;
    padding: 4px 10px;
    color: #3c4043;
}
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QTextEdit {
    background-color: #ffffff;
    color: #202124;
    border: 1px solid #dadce0;
    border-radius: 6px;
    padding: 3px 7px;
    selection-background-color: #d2e3fc;
    selection-color: #174ea6;
}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {
    border: 1.5px solid #1a73e8;
}
QComboBox QAbstractItemView {
    background-color: #ffffff;
    color: #202124;
    border: 1px solid #dadce0;
    selection-background-color: #e8f0fe;
    selection-color: #174ea6;
    outline: none;
}
QPushButton {
    background-color: #ffffff;
    color: #3c4043;
    border: 1px solid #dadce0;
    border-radius: 6px;
    padding: 4px 10px;
    font-weight: 500;
}
QPushButton:hover {
    background-color: #f1f3f4;
    border-color: #bdc1c6;
    color: #202124;
}
QPushButton#ModeBtn {
    background-color: #f1f3f4;
    color: #3c4043;
    border: 1.5px solid #dadce0;
    border-radius: 10px;
    font-size: 16px;
    font-weight: bold;
    padding: 8px 20px;
}
QPushButton#ModeBtn:hover {
    background-color: #e8f0fe;
    border-color: #aecbfa;
    color: #174ea6;
}
QPushButton#ModeBtnActive {
    background-color: #1a73e8;
    color: #ffffff;
    border: 1.5px solid #1a73e8;
    border-radius: 10px;
    font-size: 16px;
    font-weight: bold;
    padding: 8px 20px;
}
QPushButton#PrimaryBtn {
    background-color: #1a73e8;
    border: 1px solid #1a73e8;
    color: #ffffff;
    font-weight: bold;
}
QPushButton#PrimaryBtn:hover {
    background-color: #1557b0;
    border-color: #1557b0;
    color: #ffffff;
}
QPushButton#PrimaryBtn:disabled,
QPushButton#SuccessBtn:disabled,
QPushButton#DangerBtn:disabled,
QPushButton#SmallMarkBtn:disabled {
    background-color: #e8eaed;
    border: 1px solid #dadce0;
    color: #80868b;
    font-weight: normal;
}
QPushButton#SuccessBtn {
    background-color: #1e8e3e;
    border: 1px solid #1e8e3e;
    color: #ffffff;
    font-weight: bold;
}
QPushButton#SuccessBtn:hover {
    background-color: #137333;
    border-color: #137333;
    color: #ffffff;
}
QPushButton#DangerBtn {
    background-color: #ffffff;
    border: 1px solid #f28b82;
    color: #c5221f;
    font-weight: 500;
}
QPushButton#DangerBtn:hover {
    background-color: #fce8e6;
    border-color: #d93025;
}
QPushButton#SmallMarkBtn {
    background-color: #e8f0fe;
    border: 1px solid #aecbfa;
    color: #1967d2;
    border-radius: 4px;
    padding: 2px 6px;
    font-weight: bold;
}
QPushButton#SmallMarkBtn:hover {
    background-color: #d2e3fc;
}
QPushButton#IconEditBtn {
    background-color: #e8f0fe;
    border: 1px solid #aecbfa;
    color: #1967d2;
    border-radius: 4px;
    padding: 1px 4px;
    font-weight: bold;
}
QPushButton#IconDelBtn {
    background-color: #fce8e6;
    border: 1px solid #f28b82;
    color: #d93025;
    border-radius: 4px;
    padding: 1px 4px;
    font-weight: bold;
}
QTabWidget::pane {
    border: 1px solid #dadce0;
    background-color: #ffffff;
    border-radius: 8px;
}
QTabBar::tab {
    background-color: #f1f3f4;
    color: #5f6368;
    border: 1px solid #dadce0;
    border-bottom: none;
    padding: 6px 12px;
    margin-right: 3px;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
}
QTabBar::tab:selected {
    background-color: #ffffff;
    color: #1a73e8;
    font-weight: bold;
    border-bottom: 2px solid #1a73e8;
}
QTableWidget, QListWidget {
    background-color: #ffffff;
    alternate-background-color: #f8f9fa;
    color: #202124;
    border: 1px solid #dadce0;
    border-radius: 6px;
    gridline-color: #e8eaed;
    selection-background-color: #e8f0fe;
    selection-color: #174ea6;
}
QHeaderView::section {
    background-color: #f1f3f4;
    color: #3c4043;
    border: none;
    border-right: 1px solid #dadce0;
    border-bottom: 1px solid #dadce0;
    padding: 4px 6px;
    font-weight: bold;
}
QCheckBox {
    spacing: 6px;
    color: #202124;
    background-color: transparent;
}
QCheckBox::indicator {
    width: 15px;
    height: 15px;
    border-radius: 3px;
    border: 1.5px solid #80868b;
    background-color: #ffffff;
}
QCheckBox::indicator:checked {
    background-color: #1a73e8;
    border-color: #1a73e8;
}
QGroupBox {
    background-color: #ffffff;
    border: 1px solid #dadce0;
    border-radius: 8px;
    margin-top: 10px;
    padding: 8px;
    font-weight: bold;
    color: #1a73e8;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 6px;
    background-color: #ffffff;
}
QProgressBar {
    background-color: #e8eaed;
    border: none;
    border-radius: 4px;
    text-align: center;
    color: #202124;
    font-weight: bold;
}
QProgressBar::chunk {
    background-color: #1a73e8;
    border-radius: 4px;
}
QScrollArea {
    border: none;
    background-color: #ffffff;
}
QScrollBar:vertical { background: #f8f9fa; width: 10px; }
QScrollBar::handle:vertical { background: #bdc1c6; min-height: 24px; border-radius: 5px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QScrollBar:horizontal { background: #f8f9fa; height: 10px; }
QScrollBar::handle:horizontal { background: #bdc1c6; min-width: 24px; border-radius: 5px; }
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal { width: 0; }
"""


# ======================================================================
#  內嵌通知／確認列、拖曳貼上輸入框、影像檢視器、選項維護浮動視窗
# ======================================================================

class InlineBanner(QFrame):
    def __init__(self):
        super().__init__()
        self.setFixedHeight(34)
        self._confirm_cb = None
        lay = QHBoxLayout(self)
        lay.setContentsMargins(10, 2, 10, 2)
        lay.setSpacing(8)
        self.lb_tag = QLabel("系統")
        self.lb_tag.setFixedWidth(56)
        self.lb_tag.setAlignment(Qt.AlignCenter)
        self.lb_msg = QLabel("就緒｜請選擇「開啟程式」比對或點擊「程式維護」開始作業")
        self.btn_yes = QPushButton("確認執行")
        self.btn_yes.setObjectName("DangerBtn")
        self.btn_yes.setFixedHeight(24)
        self.btn_yes.clicked.connect(self._on_yes)
        self.btn_no = QPushButton("取消")
        self.btn_no.setFixedHeight(24)
        self.btn_no.clicked.connect(self._on_no)
        self.btn_yes.hide()
        self.btn_no.hide()
        lay.addWidget(self.lb_tag)
        lay.addWidget(self.lb_msg, 1)
        lay.addWidget(self.btn_yes)
        lay.addWidget(self.btn_no)
        self.notify("info", "就緒｜程式名稱支援模糊搜尋，設定檔存於執行檔同層資料夾")

    def _apply_theme(self, level):
        styles = {
            "info": ("#e8f0fe", "#aecbfa", "#174ea6", "#1a73e8", "資訊"),
            "ok": ("#e6f4ea", "#a8dab5", "#137333", "#1e8e3e", "完成"),
            "warn": ("#fef7e0", "#fde293", "#b06000", "#f9ab00", "提醒"),
            "error": ("#fce8e6", "#f6aea9", "#a50e0e", "#d93025", "錯誤"),
            "confirm": ("#fef7e0", "#fbbc04", "#b06000", "#e37400", "請確認"),
        }
        bg, bd, fg, pill, tag = styles.get(level, styles["info"])
        self.setStyleSheet(f"QFrame {{ background-color: {bg}; border-bottom: 1px solid {bd}; }}")
        self.lb_tag.setText(tag)
        self.lb_tag.setStyleSheet(f"background-color: {pill}; color: #ffffff; font-weight: bold; border-radius: 4px; padding: 1px 6px;")
        self.lb_msg.setStyleSheet(f"color: {fg}; background: transparent; border: none; font-weight: 500;")

    def notify(self, level, msg):
        self._confirm_cb = None
        self.btn_yes.hide()
        self.btn_no.hide()
        self._apply_theme(level)
        self.lb_msg.setText(msg)

    def ask_confirm(self, msg, on_confirm, confirm_text="確認執行"):
        self._confirm_cb = on_confirm
        self._apply_theme("confirm")
        self.lb_msg.setText(msg)
        self.btn_yes.setText(confirm_text)
        self.btn_yes.show()
        self.btn_no.show()

    def _on_yes(self):
        cb = self._confirm_cb
        self._confirm_cb = None
        self.btn_yes.hide()
        self.btn_no.hide()
        if cb:
            cb()

    def _on_no(self):
        self.notify("info", "已取消操作")


class AnchoredCalloutTip(QWidget):
    """非模態、不搶焦點的指向型懸浮提示氣泡（附三角箭頭直接指向缺填的輸入框；以宿主視窗內座標定位，免疫 Windows DPI 縮放偏移，輸入即自動收起）。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WA_ShowWithoutActivating, True)
        self._arrow_pos = "bottom"  # 預設浮在目標上方，箭頭朝下指向目標
        self._arrow_x = 40
        self._target_widget = None
        self._orig_style = ""

        lay = QHBoxLayout(self)
        lay.setContentsMargins(14, 10, 10, 18)
        lay.setSpacing(8)
        self.lb_msg = QLabel("")
        self.lb_msg.setStyleSheet("color:#c5221f;font-weight:700;font-size:13px;background:transparent;border:none;")
        self.lb_msg.setWordWrap(False)
        lay.addWidget(self.lb_msg)

        b_x = QPushButton("✕")
        b_x.setFixedSize(20, 20)
        b_x.setCursor(Qt.PointingHandCursor)
        b_x.setStyleSheet(
            "QPushButton { background:transparent; color:#c5221f; border:none; font-weight:700; padding:0; }"
            "QPushButton:hover { background:#fad2cf; border-radius:10px; }"
        )
        b_x.clicked.connect(self.dismiss)
        lay.addWidget(b_x)

        self._hide_timer = QTimer(self)
        self._hide_timer.setSingleShot(True)
        self._hide_timer.timeout.connect(self.dismiss)
        self.hide()

    def _restore_target_style(self):
        tw = self._target_widget
        if tw is not None:
            try:
                tw.setStyleSheet(self._orig_style)
            except Exception:
                pass
            try:
                if isinstance(tw, QLineEdit):
                    tw.textChanged.disconnect(self._on_target_typed)
            except Exception:
                pass
        self._target_widget = None
        self._orig_style = ""

    def _on_target_typed(self, txt):
        if str(txt or "").strip():
            self.dismiss()

    def dismiss(self):
        self._hide_timer.stop()
        self._restore_target_style()
        self.hide()

    def show_pointing_to(self, target_widget, message, duration_ms=4200):
        self._hide_timer.stop()
        self._restore_target_style()
        self._target_widget = target_widget
        self.lb_msg.setText(f"⚠ {message}")

        host = target_widget.window() if target_widget is not None else self.parentWidget()
        if host is not None and self.parentWidget() is not host:
            self.setParent(host)

        if target_widget is not None:
            try:
                self._orig_style = target_widget.styleSheet()
                target_widget.setStyleSheet(
                    "QLineEdit { border: 2px solid #d93025; background: #fff4f2; border-radius: 5px; padding: 4px 8px; }"
                )
                target_widget.setFocus()
                if isinstance(target_widget, QLineEdit):
                    target_widget.textChanged.connect(self._on_target_typed)
            except Exception:
                pass

        self.layout().setContentsMargins(14, 10, 10, 18)
        self.adjustSize()
        w, h = self.width(), self.height()
        if target_widget is not None and host is not None:
            rel_tl = target_widget.mapTo(host, QPoint(0, 0))
            tw_w = max(40, target_widget.width())
            tw_h = max(20, target_widget.height())
            host_w = max(w + 16, host.width())
            anchor_cx = rel_tl.x() + min(tw_w // 2, 130)
            px = max(8, min(host_w - w - 8, anchor_cx - w // 2))
            py = rel_tl.y() - h + 2
            if py < 8:
                self._arrow_pos = "top"
                self.layout().setContentsMargins(14, 18, 10, 10)
                self.adjustSize()
                w, h = self.width(), self.height()
                px = max(8, min(host_w - w - 8, anchor_cx - w // 2))
                py = rel_tl.y() + tw_h - 2
            else:
                self._arrow_pos = "bottom"
            self._arrow_x = max(22, min(w - 22, anchor_cx - px))
            self.move(px, py)
        self.show()
        self.raise_()
        self.update()
        if duration_ms > 0:
            self._hide_timer.start(int(duration_ms))

    def paintEvent(self, _e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        w, h = self.width(), self.height()
        aw = 9
        ah = 9
        if self._arrow_pos == "bottom":
            body = QRectF(2, 2, w - 4, h - ah - 4)
            ax = float(self._arrow_x)
            tip = QPolygonF([
                QPointF(ax - aw, body.bottom()),
                QPointF(ax + aw, body.bottom()),
                QPointF(ax, body.bottom() + ah),
            ])
        else:
            body = QRectF(2, ah + 2, w - 4, h - ah - 4)
            ax = float(self._arrow_x)
            tip = QPolygonF([
                QPointF(ax - aw, body.top()),
                QPointF(ax + aw, body.top()),
                QPointF(ax, body.top() - ah),
            ])
        path = QPainterPath()
        path.addRoundedRect(body, 8, 8)
        tri = QPainterPath()
        tri.addPolygon(tip)
        tri.closeSubpath()
        merged = path.united(tri)
        p.setBrush(QBrush(QColor("#fce8e6")))
        p.setPen(QPen(QColor("#d93025"), 1.8))
        p.drawPath(merged)


class DropLine(QLineEdit):
    dropped = Signal(str)

    def __init__(self, ph="", expect="file"):
        super().__init__()
        self.expect = expect
        self._last_emitted = ""
        self.setAcceptDrops(True)
        self.setPlaceholderText(ph)
        self._paste_timer = QTimer(self)
        self._paste_timer.setSingleShot(True)
        self._paste_timer.setInterval(260)
        self._paste_timer.timeout.connect(self._check_auto_load)
        self.textChanged.connect(lambda _t: self._paste_timer.start())

    def set_path_silently(self, path):
        clean = normalize_file_path(path)
        self._last_emitted = clean
        self.blockSignals(True)
        self.setText(clean)
        self.blockSignals(False)

    def _check_auto_load(self):
        clean = normalize_file_path(self.text())
        if not clean or clean == self._last_emitted:
            return
        exists = os.path.isdir(clean) if self.expect == "dir" else os.path.isfile(clean)
        if exists:
            self._last_emitted = clean
            if clean != self.text():
                self.blockSignals(True)
                self.setText(clean)
                self.blockSignals(False)
            self.dropped.emit(clean)

    def dragEnterEvent(self, e: QDragEnterEvent):
        if e.mimeData().hasUrls() or e.mimeData().hasText():
            e.acceptProposedAction()

    def dragMoveEvent(self, e):
        if e.mimeData().hasUrls() or e.mimeData().hasText():
            e.acceptProposedAction()

    def dropEvent(self, e: QDropEvent):
        path = extract_path_from_mime(e.mimeData())
        if path:
            e.acceptProposedAction()
            self._last_emitted = path
            self.blockSignals(True)
            self.setText(path)
            self.blockSignals(False)
            self.dropped.emit(path)


class ImageView(QGraphicsView):
    boxPicked = Signal(float, float, float, float)
    clicked = Signal(float, float)
    pickCancelled = Signal()
    pickTargetChanged = Signal(str)
    fileDropped = Signal(str)
    teachDropped = Signal(str, float, float)

    def __init__(self):
        super().__init__()
        self.scene_ = QGraphicsScene(self)
        self.setScene(self.scene_)
        self.setBackgroundBrush(QBrush(QColor("#202124")))
        self.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        self.setDragMode(QGraphicsView.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setAcceptDrops(True)
        self.viewport().setAcceptDrops(True)

        self.pix_item = None
        self.overlay = []
        self.measure_items = []
        self.pick_markers = []
        self.highlight_item = None
        self.pick_mode = False
        self.pick_first = None
        self.pick_target = "box"
        self.rubber = None
        self.box_item = None
        self.setMouseTracking(True)

        self.teach_mode = ""
        self.teach_scope = "unit"
        self.teach_comp_items = []
        self._breath_items = []
        self.teach_drag_ref = None
        self.teach_drag_origin = None
        self.teach_drag_size = (24.0, 24.0)
        self.teach_drag_items = []
        self._mid_pan_last = None
        self._breath_phase = 0.0
        self._breath_timer = QTimer(self)
        self._breath_timer.setInterval(55)
        self._breath_timer.timeout.connect(self._tick_breath)

        self.hud_label = QLabel(self.viewport())
        self.hud_label.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self.hud_label.move(14, 14)
        self.hud_label.hide()

    def show_hud(self, text, bg_rgba="rgba(230, 81, 0, 235)"):
        self.hud_label.setText(text)
        self.hud_label.setStyleSheet(
            f"background-color: {bg_rgba}; color: #ffffff; border: 1px solid #ffffff; "
            "border-radius: 6px; padding: 6px 14px; font-size: 13px; font-weight: bold;"
        )
        self.hud_label.adjustSize()
        self.hud_label.move(14, 14)
        self.hud_label.raise_()
        self.hud_label.show()

    def hide_hud(self):
        self.hud_label.hide()

    def _pen(self, color, width, dashed=False):
        p = QPen(QColor(color), width)
        p.setCosmetic(True)
        if dashed:
            p.setStyle(Qt.DashLine)
        return p

    def _scene_pos(self, e):
        inv, ok = self.viewportTransform().inverted()
        return inv.map(e.position()) if ok else self.mapToScene(e.position().toPoint())

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls() or e.mimeData().hasText():
            e.acceptProposedAction()

    def dragMoveEvent(self, e):
        if e.mimeData().hasUrls() or e.mimeData().hasText():
            e.acceptProposedAction()

    def dropEvent(self, e):
        p = extract_path_from_mime(e.mimeData())
        if p:
            e.acceptProposedAction()
            self.fileDropped.emit(p)

    def _clear_teach_drag_items(self):
        for it in self.teach_drag_items:
            try:
                self.scene_.removeItem(it)
            except Exception:
                pass
        self.teach_drag_items = []

    def cancel_teach_mode(self):
        self._breath_timer.stop()
        self.teach_mode = ""
        self.teach_drag_ref = None
        self.teach_drag_origin = None
        self._clear_teach_drag_items()
        self.hide_hud()
        for entry in self.teach_comp_items:
            try:
                base_col = "#00bcd4" if entry.get("is_beacon") else "#ff8f00"
                base_w = 2.4 if entry.get("is_beacon") else 1.8
                entry["rect_item"].setPen(self._pen(base_col, base_w))
            except Exception:
                pass
        self.setDragMode(QGraphicsView.ScrollHandDrag)

    def start_teach_select(self, comp_items, scope="unit", hud_text=None):
        self.pick_mode = False
        self.pick_first = None
        self._end_rubber()
        self._clear_pick_markers()
        self._clear_teach_drag_items()
        self.teach_scope = scope
        self.teach_comp_items = list(comp_items)
        # 若整板點位破千顆，挑選角點信標 + 均勻抽樣點位執行 18FPS 呼吸動畫以保持極致流暢，所有點位仍皆可點擊選取
        beacons = [e for e in self.teach_comp_items if e.get("is_beacon")]
        others = [e for e in self.teach_comp_items if not e.get("is_beacon")]
        step = max(1, len(others) // 420)
        self._breath_items = beacons + others[::step]
        self.teach_mode = "select"
        self.teach_drag_ref = None
        self.teach_drag_origin = None
        self._breath_phase = 0.0
        self.setDragMode(QGraphicsView.NoDrag)
        default_hud = (
            "請點選右側浮動呼吸的全板遮罩點位（優先建議四角信標點，滾輪縮放／中鍵平移／右鍵結束）"
            if scope == "fullboard"
            else "請選擇要 teach in 的坐標（右鍵取消）"
        )
        self.show_hud(hud_text or default_hud, "rgba(230, 81, 0, 238)")
        self._breath_timer.start()

    def start_teach_drag_for(self, ref, bw=24.0, bh=24.0, orig_xy=None, scope=None):
        self._breath_timer.stop()
        if scope is not None:
            self.teach_scope = scope
        self.pick_mode = False
        self.teach_mode = "drag"
        self.teach_drag_ref = ref
        self.teach_drag_origin = tuple(orig_xy) if orig_xy is not None else None
        self.teach_drag_size = (max(float(bw), 10.0), max(float(bh), 10.0))
        self._clear_teach_drag_items()
        self.setDragMode(QGraphicsView.NoDrag)
        self.show_hud(f"拖曳到適配位置 [{ref}]（虛線為遮罩原位 → 移動至實測元件點擊放置，右鍵取消）", "rgba(26, 115, 232, 238)")

    def _tick_breath(self):
        if self.teach_mode != "select":
            self._breath_timer.stop()
            return
        self._breath_phase += 0.25
        pulse = 0.5 + 0.5 * math.sin(self._breath_phase)
        pen_norm = QPen(QColor(255, int(110 + 115 * pulse), int(35 * pulse)), 1.6 + 2.4 * pulse)
        pen_norm.setCosmetic(True)
        pen_beacon = QPen(QColor(int(30 + 225 * pulse), int(210 + 40 * pulse), int(255 - 180 * pulse)), 2.4 + 3.2 * pulse)
        pen_beacon.setCosmetic(True)
        for entry in self._breath_items:
            try:
                entry["rect_item"].setPen(pen_beacon if entry.get("is_beacon") else pen_norm)
            except Exception:
                pass

    def _update_teach_drag_visual(self, p):
        bw, bh = self.teach_drag_size
        ox, oy = self.teach_drag_origin if self.teach_drag_origin is not None else (p.x(), p.y())
        if not self.teach_drag_items:
            tether = QGraphicsLineItem(ox, oy, p.x(), p.y())
            tether.setPen(self._pen("#00e5ff", 2.2, dashed=True))
            tether.setZValue(10)
            orig_box = QGraphicsRectItem(ox - bw / 2.0, oy - bh / 2.0, bw, bh)
            orig_box.setPen(self._pen("#00e5ff", 1.8, dashed=True))
            orig_box.setZValue(10)
            rect = QGraphicsRectItem(p.x() - bw / 2.0, p.y() - bh / 2.0, bw, bh)
            rect.setPen(self._pen("#ff6d00", 2.8))
            rect.setBrush(QBrush(QColor(255, 145, 0, 70)))
            rect.setZValue(11)
            c1 = QGraphicsLineItem(p.x() - 14, p.y(), p.x() + 14, p.y())
            c2 = QGraphicsLineItem(p.x(), p.y() - 14, p.x(), p.y() + 14)
            for c in (c1, c2):
                c.setPen(self._pen("#ffffff", 1.8))
                c.setZValue(12)
            lbl = QGraphicsTextItem(str(self.teach_drag_ref))
            lbl.setDefaultTextColor(QColor("#ffea00"))
            f = QFont()
            f.setPointSize(11)
            f.setBold(True)
            lbl.setFont(f)
            lbl.setFlag(QGraphicsTextItem.ItemIgnoresTransformations, True)
            lbl.setPos(p.x() + bw / 2.0 + 4, p.y() - bh / 2.0)
            lbl.setZValue(12)
            for it in (tether, orig_box, rect, c1, c2, lbl):
                self.scene_.addItem(it)
            self.teach_drag_items = [tether, orig_box, rect, c1, c2, lbl]
        else:
            tether, orig_box, rect, c1, c2, lbl = self.teach_drag_items
            tether.setLine(ox, oy, p.x(), p.y())
            orig_box.setRect(ox - bw / 2.0, oy - bh / 2.0, bw, bh)
            rect.setRect(p.x() - bw / 2.0, p.y() - bh / 2.0, bw, bh)
            c1.setLine(p.x() - 14, p.y(), p.x() + 14, p.y())
            c2.setLine(p.x(), p.y() - 14, p.x(), p.y() + 14)
            lbl.setPos(p.x() + bw / 2.0 + 4, p.y() - bh / 2.0)

    def _clear_pick_markers(self):
        for it in self.pick_markers:
            try:
                self.scene_.removeItem(it)
            except Exception:
                pass
        self.pick_markers = []

    def clear_measure_line(self):
        for it in self.measure_items:
            try:
                self.scene_.removeItem(it)
            except Exception:
                pass
        self.measure_items = []

    def set_measure_line(self, x0, y0, x1, y1, color="#4285f4", width=2.5, label=None):
        self.clear_measure_line()
        it = QGraphicsLineItem(x0, y0, x1, y1)
        it.setPen(self._pen(color, width))
        it.setZValue(9)
        self.scene_.addItem(it)
        self.measure_items.append(it)
        for px, py in ((x0, y0), (x1, y1)):
            for lx0, ly0, lx1, ly1 in ((px - 8, py, px + 8, py), (px, py - 8, px, py + 8)):
                c = QGraphicsLineItem(lx0, ly0, lx1, ly1)
                c.setPen(self._pen(color, 2))
                c.setZValue(9)
                self.scene_.addItem(c)
                self.measure_items.append(c)
        if label:
            t = QGraphicsTextItem(label)
            t.setDefaultTextColor(QColor("#ffffff"))
            f = QFont()
            f.setPointSize(11)
            f.setBold(True)
            t.setFont(f)
            t.setPos((x0 + x1) / 2.0 + 4, (y0 + y1) / 2.0 + 4)
            t.setZValue(10)
            self.scene_.addItem(t)
            self.measure_items.append(t)

    def show_box(self, x0, y0, x1, y1, color="#e91e63"):
        if self.box_item is not None:
            try:
                self.scene_.removeItem(self.box_item)
            except Exception:
                pass
        self.box_item = QGraphicsRectItem(QRectF(QPointF(x0, y0), QPointF(x1, y1)).normalized())
        self.box_item.setPen(self._pen(color, 3))
        self.box_item.setZValue(8)
        self.scene_.addItem(self.box_item)

    def _end_rubber(self):
        if self.rubber is not None:
            try:
                self.scene_.removeItem(self.rubber)
            except Exception:
                pass
            self.rubber = None

    def set_image(self, pix):
        self.cancel_teach_mode()
        self.scene_.clear()
        self.overlay = []
        self.measure_items = []
        self.pick_markers = []
        self.teach_comp_items = []
        self.highlight_item = None
        self.rubber = None
        self.box_item = None
        self.pick_mode = False
        self.pick_first = None
        self.setDragMode(QGraphicsView.ScrollHandDrag)
        self.pix_item = self.scene_.addPixmap(pix)
        self.setSceneRect(QRectF(pix.rect()))
        self.fit_view()

    def fit_view(self):
        if self.pix_item is not None and not self.sceneRect().isEmpty():
            self.fitInView(self.sceneRect(), Qt.KeepAspectRatio)

    def clear_overlay(self, keep_measure=False):
        self.cancel_teach_mode()
        self._end_rubber()
        self._clear_pick_markers()
        self.teach_comp_items = []
        if not keep_measure:
            self.clear_measure_line()
        for it in self.overlay:
            try:
                self.scene_.removeItem(it)
            except Exception:
                pass
        self.overlay = []

    def add_rect(self, x, y, w, h, color, width=2, label=None, fontsize=14, dashed=False):
        it = QGraphicsRectItem(x, y, w, h)
        it.setPen(self._pen(color, width, dashed=dashed))
        it.setZValue(5)
        self.scene_.addItem(it)
        self.overlay.append(it)
        if label is not None:
            t = QGraphicsTextItem(str(label))
            t.setDefaultTextColor(QColor(color))
            f = QFont()
            f.setPointSize(max(6, min(int(fontsize), 14)))
            f.setBold(True)
            t.setFont(f)
            t.setFlag(QGraphicsTextItem.ItemIgnoresTransformations, True)
            t.setPos(x, y - 2)
            t.setZValue(6)
            self.scene_.addItem(t)
            self.overlay.append(t)
        return it

    def add_cross(self, x, y, color="#34a853", size=10, label=None):
        for lx0, ly0, lx1, ly1 in ((x - size, y, x + size, y), (x, y - size, x, y + size)):
            it = QGraphicsLineItem(lx0, ly0, lx1, ly1)
            it.setPen(self._pen(color, 2))
            it.setZValue(7)
            self.scene_.addItem(it)
            self.overlay.append(it)
        if label:
            t = QGraphicsTextItem(str(label))
            t.setDefaultTextColor(QColor(color))
            f = QFont()
            f.setPointSize(10)
            f.setBold(True)
            t.setFont(f)
            t.setFlag(QGraphicsTextItem.ItemIgnoresTransformations, True)
            t.setPos(x + 4, y + 2)
            t.setZValue(7)
            self.scene_.addItem(t)
            self.overlay.append(t)

    def add_dot(self, cx, cy, radius=6.5, color="#d93025", border="#ffffff", label="", fontsize=9):
        """繪製不受縮放影響的醒目圓點（供大板異常總覽紅點地圖使用）。"""
        r = float(radius)
        it = QGraphicsEllipseItem(-r, -r, r * 2.0, r * 2.0)
        pen = QPen(QColor(border), 1.8)
        pen.setCosmetic(True)
        it.setPen(pen)
        it.setBrush(QBrush(QColor(color)))
        it.setFlag(QGraphicsEllipseItem.ItemIgnoresTransformations, True)
        it.setPos(cx, cy)
        it.setZValue(14)
        self.scene_.addItem(it)
        self.overlay.append(it)
        if label:
            t = QGraphicsTextItem(str(label))
            t.setDefaultTextColor(QColor(color))
            f = QFont()
            f.setPointSize(fontsize)
            f.setBold(True)
            t.setFont(f)
            t.setFlag(QGraphicsTextItem.ItemIgnoresTransformations, True)
            t.setPos(cx + 6, cy - 10)
            t.setZValue(15)
            self.scene_.addItem(t)
            self.overlay.append(t)
        return it

    def add_x_mark(self, cx, cy, size=2.8, color="#d93025", width=1.5, label="", fontsize=8):
        """繪製不受縮放影響的超小細緻叉叉 ×（單一 QGraphicsPathItem，完全不遮擋元件與 PIN1）。"""
        s = float(size)
        path = QPainterPath()
        path.moveTo(-s, -s)
        path.lineTo(s, s)
        path.moveTo(-s, s)
        path.lineTo(s, -s)
        it = QGraphicsPathItem(path)
        pen = QPen(QColor(color), float(width))
        pen.setCosmetic(True)
        pen.setCapStyle(Qt.RoundCap)
        it.setPen(pen)
        it.setFlag(QGraphicsPathItem.ItemIgnoresTransformations, True)
        it.setPos(cx, cy)
        it.setZValue(14)
        self.scene_.addItem(it)
        self.overlay.append(it)
        if label:
            t = QGraphicsTextItem(str(label))
            t.setDefaultTextColor(QColor(color))
            f = QFont()
            f.setPointSize(fontsize)
            f.setBold(True)
            t.setFont(f)
            t.setFlag(QGraphicsTextItem.ItemIgnoresTransformations, True)
            t.setPos(cx + 4, cy - 9)
            t.setZValue(15)
            self.scene_.addItem(t)
            self.overlay.append(t)
        return it

    def wheelEvent(self, e):
        f = 1.15 if e.angleDelta().y() > 0 else 1.0 / 1.15
        self.scale(f, f)

    def mouseMoveEvent(self, e):
        if self._mid_pan_last is not None:
            delta = e.position().toPoint() - self._mid_pan_last
            self._mid_pan_last = e.position().toPoint()
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - delta.x())
            self.verticalScrollBar().setValue(self.verticalScrollBar().value() - delta.y())
            e.accept()
            return
        if self.pix_item is not None:
            p = self._scene_pos(e)
            if self.teach_mode == "drag":
                self._update_teach_drag_visual(p)
                super().mouseMoveEvent(e)
                return
            if self.pick_mode and self.pick_first is not None:
                if self.pick_target == "measure":
                    if self.rubber is None:
                        self.rubber = QGraphicsLineItem()
                        self.rubber.setPen(self._pen("#4285f4", 2.5, True))
                        self.rubber.setZValue(9)
                        self.scene_.addItem(self.rubber)
                    self.rubber.setLine(self.pick_first.x(), self.pick_first.y(), p.x(), p.y())
                else:
                    col = {
                        "unit_fov": "#34a853", "panel_mark": "#ea4335", "panel_search": "#ff9800",
                        "unit_mark": "#00bcd4", "unit_search": "#ab47bc",
                        "block_anchor": "#ff6d00", "fb_corner": "#1a73e8", "map_single": "#1a73e8",
                    }.get(self.pick_target, "#e91e63")
                    r = QRectF(self.pick_first, p).normalized()
                    if self.rubber is None:
                        self.rubber = QGraphicsRectItem()
                        self.rubber.setPen(self._pen(col, 2.5, True))
                        self.rubber.setZValue(9)
                        qc = QColor(col)
                        qc.setAlpha(40)
                        self.rubber.setBrush(QBrush(qc))
                        self.scene_.addItem(self.rubber)
                    self.rubber.setRect(r)
        super().mouseMoveEvent(e)

    def mouseReleaseEvent(self, e):
        if e.button() == Qt.MiddleButton and self._mid_pan_last is not None:
            self._mid_pan_last = None
            e.accept()
            return
        if (
            e.button() == Qt.LeftButton
            and self.pix_item is not None
            and self.pick_mode
            and self.pick_target == "map_single"
            and self.pick_first is not None
        ):
            p = self._scene_pos(e)
            a = self.pick_first
            if math.hypot(p.x() - a.x(), p.y() - a.y()) >= 4.0:
                self.pick_first = None
                self.pick_mode = False
                self.setDragMode(QGraphicsView.ScrollHandDrag)
                self._end_rubber()
                self._clear_pick_markers()
                self.boxPicked.emit(a.x(), a.y(), p.x(), p.y())
                e.accept()
                return
        super().mouseReleaseEvent(e)

    def mousePressEvent(self, e):
        if e.button() == Qt.MiddleButton:
            self._mid_pan_last = e.position().toPoint()
            e.accept()
            return

        if e.button() == Qt.RightButton:
            if self.teach_mode:
                self.cancel_teach_mode()
                self.pickCancelled.emit()
                return
            if self.pick_mode:
                self.pick_mode = False
                self.pick_first = None
                self._end_rubber()
                self._clear_pick_markers()
                self.setDragMode(QGraphicsView.ScrollHandDrag)
                self.pickCancelled.emit()
                return

        if e.button() == Qt.LeftButton and self.pix_item is not None:
            p = self._scene_pos(e)
            if self.teach_mode == "select" and self.teach_comp_items:
                best = min(
                    self.teach_comp_items,
                    key=lambda c: math.hypot(c["cx"] - p.x(), c["cy"] - p.y()) * (0.75 if c.get("is_beacon") else 1.0),
                )
                self.start_teach_drag_for(
                    best["ref"], best["bw"], best["bh"],
                    orig_xy=(best["cx"], best["cy"]), scope=self.teach_scope,
                )
                self._update_teach_drag_visual(p)
                return
            if self.teach_mode == "drag" and self.teach_drag_ref:
                ref = self.teach_drag_ref
                self.cancel_teach_mode()
                self.teachDropped.emit(ref, float(p.x()), float(p.y()))
                return
            if self.pick_mode:
                if self.pick_first is None:
                    self.pick_first = p
                    col = "#4285f4" if self.pick_target == "measure" else "#fbbc04"
                    for lx0, ly0, lx1, ly1 in ((p.x() - 12, p.y(), p.x() + 12, p.y()), (p.x(), p.y() - 12, p.x(), p.y() + 12)):
                        it = QGraphicsLineItem(lx0, ly0, lx1, ly1)
                        it.setPen(self._pen(col, 2))
                        it.setZValue(9)
                        self.scene_.addItem(it)
                        self.pick_markers.append(it)
                else:
                    a = self.pick_first
                    self.pick_first = None
                    self.pick_mode = False
                    self.setDragMode(QGraphicsView.ScrollHandDrag)
                    self._end_rubber()
                    self._clear_pick_markers()
                    if self.pick_target == "box":
                        self.show_box(a.x(), a.y(), p.x(), p.y())
                    self.boxPicked.emit(a.x(), a.y(), p.x(), p.y())
                return
            else:
                self.clicked.emit(p.x(), p.y())
        super().mousePressEvent(e)

    def start_pick(self, target="box"):
        self.cancel_teach_mode()
        self._end_rubber()
        self._clear_pick_markers()
        if target == "measure":
            self.clear_measure_line()
        self.pick_mode = True
        self.pick_first = None
        self.pick_target = target
        self.setDragMode(QGraphicsView.NoDrag)
        self.pickTargetChanged.emit(target)


class OptionsFloatingWindow(QWidget):
    """獨立浮動選項維護視窗：點擊「維護選項」叫出，右上角 × 直接關閉。"""

    def __init__(self, main_win):
        super().__init__(main_win, Qt.Window)
        self.setWindowTitle("程式名稱選項維護（機型 ＆ 製程 ＆ 製程種類）")
        self.setAttribute(Qt.WA_QuitOnClose, False)
        self.resize(840, 470)
        self.setMinimumSize(760, 400)
        self.setStyleSheet(GOOGLE_LIGHT_QSS)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(8)

        info = QLabel(
            "程式名稱規則：Device - 機型 - 製程 - 製程種類。\n"
            "下方可即時維護「機型」、「製程」與「製程種類」清單（自動同步存檔至公用槽與執行檔旁設定檔）。"
        )
        info.setWordWrap(True)
        lay.addWidget(info)

        self.lb_opt_path = QLabel("設定來源：" + LOCAL_CONFIG_PATH)
        self.lb_opt_path.setObjectName("MutedLabel")
        self.lb_opt_path.setWordWrap(True)
        lay.addWidget(self.lb_opt_path)

        cols = QHBoxLayout()
        cols.setSpacing(10)

        def make_col(title, kind, ph):
            gb = QGroupBox(title)
            v = QVBoxLayout(gb)
            lst = QListWidget()
            ed = QLineEdit()
            ed.setPlaceholderText(ph)
            lst.currentTextChanged.connect(lambda t, e=ed: e.setText(t) if t else None)
            ed.returnPressed.connect(lambda k=kind: main_win.opt_add(k))
            v.addWidget(lst, 1)
            v.addWidget(ed)
            h1 = QHBoxLayout()
            for txt, obj, fn in (("新增", "SuccessBtn", lambda _=False, k=kind: main_win.opt_add(k)),
                                 ("修改", "PrimaryBtn", lambda _=False, k=kind: main_win.opt_rename(k)),
                                 ("刪除", "DangerBtn", lambda _=False, k=kind: main_win.opt_delete(k))):
                b = QPushButton(txt)
                b.setObjectName(obj)
                b.clicked.connect(fn)
                h1.addWidget(b)
            v.addLayout(h1)
            h2 = QHBoxLayout()
            for txt, fn in (("上移", lambda _=False, k=kind: main_win.opt_move(k, -1)),
                            ("下移", lambda _=False, k=kind: main_win.opt_move(k, 1)),
                            ("重設預設", lambda _=False, k=kind: main_win.opt_reset(k))):
                b = QPushButton(txt)
                b.clicked.connect(fn)
                h2.addWidget(b)
            v.addLayout(h2)
            cols.addWidget(gb, 1)
            return lst, ed

        self.lst_opt_model, self.ed_opt_model = make_col("機型維護（預設 ALL / PARMI / TRI）", "machine_model", "輸入機型（例：KOHYOUNG）")
        self.lst_opt_proc, self.ed_opt_proc = make_col("製程維護（預設 SMT / SMT1~3）", "process", "輸入製程（例：SMT4）")
        self.lst_opt_type, self.ed_opt_type = make_col("製程種類維護（預設 未切割 / Re-con / 單顆）", "process_type", "輸入種類（例：條狀）")

        lay.addLayout(cols, 1)


class _CropCanvas(QGraphicsView):
    """浮動裁切視窗內的互動畫布：支援左鍵框選橘框範圍（青框→橘虛線）、PIN1／特徵點（紅框）與 PIN1 專屬搜尋框（紫虛線）。"""
    rectSelected = Signal(int, int, int, int)
    featRectSelected = Signal(int, int, int, int)
    featSearchRectSelected = Signal(int, int, int, int)

    def __init__(self):
        super().__init__()
        self.scene_ = QGraphicsScene(self)
        self.setScene(self.scene_)
        self.setBackgroundBrush(QBrush(QColor("#202124")))
        self.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        self.setFrameShape(QFrame.NoFrame)
        self.setAlignment(Qt.AlignCenter)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._pix = None
        self._drag_start = None
        self._drag_role = "crop"
        self._sel_item = None
        self._sel_rect = None
        self._feat_item = None
        self._feat_rect = None
        self._feat_search_item = None
        self._feat_search_rect = None
        self._img_w = 0
        self._img_h = 0

    def fit_full(self):
        """完整置中顯示整張元件圖與藍／橘框，杜絕開窗或縮放時上方／下方被遮擋裁切。"""
        if self._pix is None or self._img_w <= 0 or self._img_h <= 0:
            return
        vp = self.viewport().rect()
        if vp.width() < 16 or vp.height() < 16:
            return
        self.resetTransform()
        pad_x = max(4.0, self._img_w * 0.06)
        pad_top = max(4.0, self._img_h * 0.05)
        pad_bot = max(7.0, self._img_h * 0.11)
        fit_rc = QRectF(-pad_x, -pad_top, self._img_w + 2.0 * pad_x, self._img_h + pad_top + pad_bot)
        self.setSceneRect(fit_rc)
        self.fitInView(fit_rc, Qt.KeepAspectRatio)

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        self.fit_full()

    def showEvent(self, ev):
        super().showEvent(ev)
        QTimer.singleShot(0, self.fit_full)

    def set_drag_role(self, role):
        if role in ("feature", "feat_search"):
            self._drag_role = role
        else:
            self._drag_role = "crop"

    def clear_feat_rect(self):
        if self._feat_item is not None:
            try:
                self.scene_.removeItem(self._feat_item)
            except Exception:
                pass
            self._feat_item = None
        self._feat_rect = None

    def clear_feat_search_rect(self):
        if self._feat_search_item is not None:
            try:
                self.scene_.removeItem(self._feat_search_item)
            except Exception:
                pass
            self._feat_search_item = None
        self._feat_search_rect = None

    def set_feat_rect(self, rect):
        self.clear_feat_rect()
        if not rect or self._pix is None:
            return
        x0, y0, x1, y1 = rect
        it = QGraphicsRectItem(x0, y0, max(2.0, x1 - x0), max(2.0, y1 - y0))
        pen = QPen(QColor("#e91e63"), 2.4)
        pen.setCosmetic(True)
        it.setPen(pen)
        it.setBrush(QBrush(QColor(233, 30, 99, 50)))
        it.setZValue(12)
        self.scene_.addItem(it)
        self._feat_item = it
        self._feat_rect = (int(x0), int(y0), int(x1), int(y1))

    def set_feat_search_rect(self, rect):
        self.clear_feat_search_rect()
        if not rect or self._pix is None:
            return
        x0, y0, x1, y1 = rect
        it = QGraphicsRectItem(x0, y0, max(2.0, x1 - x0), max(2.0, y1 - y0))
        pen = QPen(QColor("#ab47bc"), 2.0)
        pen.setCosmetic(True)
        pen.setStyle(Qt.DashLine)
        it.setPen(pen)
        it.setBrush(QBrush(QColor(171, 71, 188, 28)))
        it.setZValue(11)
        self.scene_.addItem(it)
        self._feat_search_item = it
        self._feat_search_rect = (int(x0), int(y0), int(x1), int(y1))

    def load_patch(self, img_bgr, orange_box=None, search_box=None, feat_box=None, feat_search_box=None):
        self.scene_.clear()
        self._sel_item = None
        self._sel_rect = None
        self._feat_item = None
        self._feat_rect = None
        self._feat_search_item = None
        self._feat_search_rect = None
        self._drag_start = None
        if img_bgr is None or img_bgr.size == 0:
            return
        self._img_h, self._img_w = img_bgr.shape[:2]
        pix = np2pix(img_bgr)
        self._pix = self.scene_.addPixmap(pix)
        self.setSceneRect(QRectF(0, 0, self._img_w, self._img_h))
        if search_box is not None:
            sx0, sy0, sx1, sy1 = search_box
            spen = QPen(QColor("#1a73e8"), 1.6)
            spen.setCosmetic(True)
            spen.setStyle(Qt.DotLine)
            sr = QGraphicsRectItem(sx0, sy0, max(2.0, sx1 - sx0), max(2.0, sy1 - sy0))
            sr.setPen(spen)
            sr.setZValue(4)
            self.scene_.addItem(sr)
        if orange_box is not None:
            ox0, oy0, ox1, oy1 = orange_box
            pen = QPen(QColor("#ff8f00"), 2.2)
            pen.setCosmetic(True)
            pen.setStyle(Qt.DashLine)
            r = QGraphicsRectItem(ox0, oy0, max(2.0, ox1 - ox0), max(2.0, oy1 - oy0))
            r.setPen(pen)
            r.setZValue(5)
            self.scene_.addItem(r)
        if feat_search_box is not None:
            self.set_feat_search_rect(feat_search_box)
        if feat_box is not None:
            self.set_feat_rect(feat_box)
        self.fit_full()

    def _clamp_pt(self, p):
        return QPointF(max(0.0, min(float(self._img_w), p.x())), max(0.0, min(float(self._img_h), p.y())))

    def _scene_pt(self, e):
        inv, ok = self.viewportTransform().inverted()
        return self._clamp_pt(inv.map(e.position()) if ok else self.mapToScene(e.position().toPoint()))

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton and self._pix is not None:
            self._drag_start = self._scene_pt(e)
            if self._drag_role == "feature":
                self.clear_feat_rect()
            elif self._drag_role == "feat_search":
                self.clear_feat_search_rect()
            else:
                if self._sel_item is not None:
                    try:
                        self.scene_.removeItem(self._sel_item)
                    except Exception:
                        pass
                    self._sel_item = None
        super().mousePressEvent(e)

    def mouseMoveEvent(self, e):
        if self._drag_start is not None and self._pix is not None:
            p = self._scene_pt(e)
            r = QRectF(self._drag_start, p).normalized()
            if self._drag_role == "feature":
                if self._feat_item is None:
                    self._feat_item = QGraphicsRectItem()
                    pen = QPen(QColor("#e91e63"), 2.4)
                    pen.setCosmetic(True)
                    self._feat_item.setPen(pen)
                    self._feat_item.setBrush(QBrush(QColor(233, 30, 99, 50)))
                    self._feat_item.setZValue(12)
                    self.scene_.addItem(self._feat_item)
                self._feat_item.setRect(r)
            elif self._drag_role == "feat_search":
                if self._feat_search_item is None:
                    self._feat_search_item = QGraphicsRectItem()
                    pen = QPen(QColor("#ab47bc"), 2.0)
                    pen.setCosmetic(True)
                    pen.setStyle(Qt.DashLine)
                    self._feat_search_item.setPen(pen)
                    self._feat_search_item.setBrush(QBrush(QColor(171, 71, 188, 28)))
                    self._feat_search_item.setZValue(11)
                    self.scene_.addItem(self._feat_search_item)
                self._feat_search_item.setRect(r)
            else:
                if self._sel_item is None:
                    self._sel_item = QGraphicsRectItem()
                    pen = QPen(QColor("#00e5ff"), 2.5)
                    pen.setCosmetic(True)
                    self._sel_item.setPen(pen)
                    self._sel_item.setBrush(QBrush(QColor(0, 229, 255, 45)))
                    self._sel_item.setZValue(10)
                    self.scene_.addItem(self._sel_item)
                self._sel_item.setRect(r)
        super().mouseMoveEvent(e)

    def mouseReleaseEvent(self, e):
        if e.button() == Qt.LeftButton and self._drag_start is not None:
            p = self._scene_pt(e)
            r = QRectF(self._drag_start, p).normalized()
            self._drag_start = None
            if r.width() >= 4 and r.height() >= 4:
                x0, y0 = int(round(r.left())), int(round(r.top()))
                x1, y1 = int(round(r.right())), int(round(r.bottom()))
                if self._drag_role == "feature":
                    self._feat_rect = (x0, y0, x1, y1)
                    self.featRectSelected.emit(x0, y0, x1, y1)
                elif self._drag_role == "feat_search":
                    self._feat_search_rect = (x0, y0, x1, y1)
                    self.featSearchRectSelected.emit(x0, y0, x1, y1)
                else:
                    self._sel_rect = (x0, y0, x1, y1)
                    self.rectSelected.emit(x0, y0, x1, y1)
        super().mouseReleaseEvent(e)


class _CropCornerGrip(QWidget):
    """元件預覽框四角落可按住拖曳放大／縮小視圖的互動角點手把（TL / TR / BL / BR）。"""
    dragStarted = Signal(str, QPoint)
    dragMoved = Signal(str, int, int)
    dragFinished = Signal(str)
    doubleClicked = Signal(str)

    def __init__(self, corner, parent=None):
        super().__init__(parent)
        self.corner = str(corner).lower()
        self._hovered = False
        self._dragging = False
        self._press_global = QPoint()
        self.setFixedSize(22, 22)
        self.setMouseTracking(True)
        self.setCursor(Qt.SizeFDiagCursor if self.corner in ("tl", "br") else Qt.SizeBDiagCursor)
        self.setToolTip("按住拖曳此角點可放大／縮小元件預覽視圖（雙擊可快速放大／還原）")

    def enterEvent(self, ev):
        self._hovered = True
        self.update()
        super().enterEvent(ev)

    def leaveEvent(self, ev):
        self._hovered = False
        self.update()
        super().leaveEvent(ev)

    def mousePressEvent(self, ev):
        if ev.button() == Qt.LeftButton:
            self._dragging = True
            self._press_global = ev.globalPosition().toPoint()
            self.dragStarted.emit(self.corner, self._press_global)
            self.update()
            ev.accept()
            return
        super().mousePressEvent(ev)

    def mouseMoveEvent(self, ev):
        if self._dragging:
            gp = ev.globalPosition().toPoint()
            self.dragMoved.emit(self.corner, gp.x() - self._press_global.x(), gp.y() - self._press_global.y())
            ev.accept()
            return
        super().mouseMoveEvent(ev)

    def mouseReleaseEvent(self, ev):
        if self._dragging and ev.button() == Qt.LeftButton:
            self._dragging = False
            self.dragFinished.emit(self.corner)
            self.update()
            ev.accept()
            return
        super().mouseReleaseEvent(ev)

    def mouseDoubleClickEvent(self, ev):
        if ev.button() == Qt.LeftButton:
            self._dragging = False
            self.doubleClicked.emit(self.corner)
            self.update()
            ev.accept()
            return
        super().mouseDoubleClickEvent(ev)

    def paintEvent(self, _ev):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        w, h = float(self.width()), float(self.height())
        if self._dragging:
            bg = QColor(0, 176, 255, 250)
            bd = QColor(255, 255, 255, 255)
            bd_w = 1.8
        elif self._hovered:
            bg = QColor(26, 115, 232, 245)
            bd = QColor(255, 255, 255, 255)
            bd_w = 1.6
        else:
            bg = QColor(26, 115, 232, 205)
            bd = QColor(255, 255, 255, 215)
            bd_w = 1.3

        p.setPen(QPen(bd, bd_w))
        p.setBrush(QBrush(bg))
        p.drawRoundedRect(QRectF(1.5, 1.5, w - 3.0, h - 3.0), 5.0, 5.0)

        # 繪製對應角落的白色 L 型角括號與內角小點，直覺辨識可向外拖曳放大
        pen = QPen(QColor("#ffffff"), 2.1, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
        p.setPen(pen)
        p.setBrush(Qt.NoBrush)
        m = 5.5
        arm = 7.5
        if self.corner == "tl":
            cx, cy, ex, ey, dx, dy = m, m, m + arm, m + arm, m + 5.5, m + 5.5
        elif self.corner == "tr":
            cx, cy, ex, ey, dx, dy = w - m, m, w - m - arm, m + arm, w - m - 5.5, m + 5.5
        elif self.corner == "bl":
            cx, cy, ex, ey, dx, dy = m, h - m, m + arm, h - m - arm, m + 5.5, h - m - 5.5
        else:  # br
            cx, cy, ex, ey, dx, dy = w - m, h - m, w - m - arm, h - m - arm, w - m - 5.5, h - m - 5.5

        path = QPainterPath()
        path.moveTo(ex, cy)
        path.lineTo(cx, cy)
        path.lineTo(cx, ey)
        p.drawPath(path)

        p.setPen(Qt.NoPen)
        p.setBrush(QBrush(QColor("#e8f0fe")))
        p.drawEllipse(QPointF(dx, dy), 1.6, 1.6)
        p.end()


class _ResizableCropPreviewFrame(QFrame):
    """包覆 _CropCanvas 的元件預覽容器：於四角落內嵌藍白拖曳角點（TL/TR/BL/BR）與底部輕量提示膠囊。"""

    def __init__(self, canvas, parent=None):
        super().__init__(parent)
        self.canvas = canvas
        self._expanded = False
        self.setObjectName("CropPreviewFrame")
        self.setMinimumHeight(180)
        self._apply_frame_style(dragging=False)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(2, 2, 2, 2)
        lay.setSpacing(0)
        lay.addWidget(self.canvas, 1)

        self.grips = {}
        for c in ("tl", "tr", "bl", "br"):
            g = _CropCornerGrip(c, self)
            self.grips[c] = g

        self.lb_grip_hint = QLabel("四角藍點按住拖曳可放大視圖｜雙擊快速放大／還原", self)
        self.lb_grip_hint.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self.lb_grip_hint.setAlignment(Qt.AlignCenter)
        self._apply_hint_style(dragging=False)

    def _apply_frame_style(self, dragging=False):
        bd_color = "#1a73e8" if dragging else "#5f6368"
        self.setStyleSheet(
            f"#CropPreviewFrame {{ background-color: #202124; border: 2px solid {bd_color}; border-radius: 6px; }}"
        )

    def _apply_hint_style(self, dragging=False):
        if dragging:
            self.lb_grip_hint.setStyleSheet(
                "background-color: rgba(26, 115, 232, 230); color: #ffffff; "
                "border: 1px solid rgba(255, 255, 255, 210); border-radius: 8px; "
                "padding: 1px 10px; font-size: 10px; font-weight: bold;"
            )
        else:
            self.lb_grip_hint.setStyleSheet(
                "background-color: rgba(32, 33, 36, 188); color: #e8eaed; "
                "border: 1px solid rgba(138, 180, 248, 145); border-radius: 8px; "
                "padding: 1px 9px; font-size: 10px;"
            )

    def set_expanded_hint(self, expanded):
        self._expanded = bool(expanded)
        self.lb_grip_hint.setText(
            "已放大預覽視圖｜拖曳四角微調或雙擊還原"
            if self._expanded
            else "四角藍點按住拖曳可放大視圖｜雙擊快速放大／還原"
        )
        self._place_overlays()

    def set_dragging_visual(self, active, size_text=""):
        self._apply_frame_style(dragging=bool(active))
        self._apply_hint_style(dragging=bool(active))
        if active and size_text:
            self.lb_grip_hint.setText(size_text)
        else:
            self.set_expanded_hint(self._expanded)
        self._place_overlays()

    def _place_overlays(self):
        w, h = self.width(), self.height()
        if w <= 0 or h <= 0:
            return
        pad = 3
        for c, g in self.grips.items():
            gw, gh = g.width(), g.height()
            x = pad if c in ("tl", "bl") else max(pad, w - gw - pad)
            y = pad if c in ("tl", "tr") else max(pad, h - gh - pad)
            g.move(x, y)
            g.raise_()
        self.lb_grip_hint.adjustSize()
        bw = min(max(120, self.lb_grip_hint.sizeHint().width() + 8), max(120, w - 64))
        bh = max(17, self.lb_grip_hint.sizeHint().height())
        self.lb_grip_hint.resize(bw, bh)
        self.lb_grip_hint.move(max(28, (w - bw) // 2), max(4, h - bh - 3))
        self.lb_grip_hint.setVisible(w >= 260 and h >= 120)
        self.lb_grip_hint.raise_()

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        self._place_overlays()

    def showEvent(self, ev):
        super().showEvent(ev)
        self._place_overlays()


def _make_rainbow_passive_icon(size=26):
    """繪製小巧的「彩虹色 SMD 被動元件（電阻／電容晶片）」向量圖示：兩端銀色金屬焊端＋中間六色彩虹本體。"""
    sz = max(18, int(size))
    pix = QPixmap(sz, sz)
    pix.fill(Qt.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.Antialiasing, True)
    pad_x = sz * 0.06
    w_tot = sz - 2.0 * pad_x
    h_tot = sz * 0.56
    y_top = (sz - h_tot) * 0.5
    cap_w = w_tot * 0.22
    rad = max(2.0, sz * 0.11)

    # 左／右銀色金屬焊端
    metal_grad = QLinearGradient(0, y_top, 0, y_top + h_tot)
    metal_grad.setColorAt(0.0, QColor("#f4f7fa"))
    metal_grad.setColorAt(0.35, QColor("#d5dde5"))
    metal_grad.setColorAt(0.75, QColor("#9aa3ad"))
    metal_grad.setColorAt(1.0, QColor("#c9d2db"))

    # 中間六色彩虹被動元件本體
    rb_grad = QLinearGradient(pad_x + cap_w, y_top, pad_x + w_tot - cap_w, y_top + h_tot)
    rb_grad.setColorAt(0.00, QColor("#ff3b30"))  # 紅
    rb_grad.setColorAt(0.20, QColor("#ff9500"))  # 橘
    rb_grad.setColorAt(0.40, QColor("#ffd60a"))  # 黃
    rb_grad.setColorAt(0.60, QColor("#34c759"))  # 綠
    rb_grad.setColorAt(0.80, QColor("#007aff"))  # 藍
    rb_grad.setColorAt(1.00, QColor("#af52de"))  # 紫

    # 先畫完整圓角外殼底色（銀色焊端），再覆蓋中間彩虹本體
    outer_rect = QRectF(pad_x, y_top, w_tot, h_tot)
    p.setPen(QPen(QColor("#5f6368"), max(1.0, sz * 0.05)))
    p.setBrush(QBrush(metal_grad))
    p.drawRoundedRect(outer_rect, rad, rad)

    body_rect = QRectF(pad_x + cap_w, y_top + 0.6, w_tot - 2.0 * cap_w, h_tot - 1.2)
    p.setPen(Qt.NoPen)
    p.setBrush(QBrush(rb_grad))
    p.drawRect(body_rect)

    # 上緣微光澤反光條，增加立體晶片質感
    gloss_rect = QRectF(pad_x + cap_w, y_top + 1.0, w_tot - 2.0 * cap_w, h_tot * 0.28)
    p.setBrush(QColor(255, 255, 255, 95))
    p.drawRect(gloss_rect)

    # 兩端焊端分隔細線與外框收邊
    p.setPen(QPen(QColor("#5f6368"), max(0.9, sz * 0.045)))
    p.drawLine(QPointF(pad_x + cap_w, y_top + 0.5), QPointF(pad_x + cap_w, y_top + h_tot - 0.5))
    p.drawLine(QPointF(pad_x + w_tot - cap_w, y_top + 0.5), QPointF(pad_x + w_tot - cap_w, y_top + h_tot - 0.5))
    p.setBrush(Qt.NoBrush)
    p.drawRoundedRect(outer_rect, rad, rad)
    p.end()
    return QIcon(pix)


class _ShapeTile16(QFrame):
    """16 宮格浮動選形視窗中的單格候選形狀卡片（單擊選取、雙擊直接套用）。"""
    clicked = Signal(int)
    doubleClicked = Signal(int)

    def __init__(self, idx, parent=None):
        super().__init__(parent)
        self.setObjectName("ShapeTile16")
        self.idx = idx
        self._active = False
        self._selected = False
        self.setFrameShape(QFrame.NoFrame)
        self.setCursor(Qt.PointingHandCursor)
        self.setFixedSize(196, 150)
        vl = QVBoxLayout(self)
        vl.setContentsMargins(6, 5, 6, 5)
        vl.setSpacing(3)
        self.lb_img = QLabel("—")
        self.lb_img.setAlignment(Qt.AlignCenter)
        self.lb_img.setFixedSize(184, 96)
        self.lb_img.setStyleSheet("border:none; background:#1e1f22; border-radius:4px; color:#80868b; font-size:11px;")
        vl.addWidget(self.lb_img)
        self.lb_title = QLabel("")
        self.lb_title.setAlignment(Qt.AlignCenter)
        self.lb_title.setStyleSheet("border:none; background:transparent; font-size:11px; font-weight:700; color:#202124;")
        vl.addWidget(self.lb_title)
        self.lb_sub = QLabel("")
        self.lb_sub.setAlignment(Qt.AlignCenter)
        self.lb_sub.setStyleSheet("border:none; background:transparent; font-size:10px; color:#5f6368;")
        vl.addWidget(self.lb_sub)
        self._refresh_style()

    def set_candidate(self, cand):
        if cand is None:
            self._active = False
            self._selected = False
            self.setEnabled(False)
            self.lb_img.clear()
            self.lb_img.setText("—")
            self.lb_img.setStyleSheet("border:none; background:#f1f3f4; border-radius:4px; color:#bdc1c6; font-size:11px;")
            self.lb_title.setText("")
            self.lb_sub.setText("")
            self.setToolTip("")
            self._refresh_style()
            return
        self._active = True
        self.setEnabled(True)
        self.lb_img.setStyleSheet("border:none; background:#111214; border-radius:4px;")
        prev = cand.get("preview_bgr")
        if prev is not None and prev.size > 0:
            self.lb_img.setPixmap(np2pix(prev).scaled(182, 94, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        if cand.get("is_light_view"):
            badge = f" {cand['bound_badge']}" if cand.get("bound_badge") else ""
            self.lb_title.setText(f"#{self.idx + 1} {cand['channel_label']}{badge}")
            self.lb_sub.setText(f"{cand['shape_tag']}｜對比 {int(round(cand['score'] * 100))}%")
            self.setToolTip(
                f"#{self.idx + 1} {cand['channel_label']}{badge}\n"
                f"光學用途：{cand.get('desc', cand['shape_tag'])}\n"
                f"目前畫面對比度：{int(round(cand['score'] * 100))}%\n"
                f"單擊查看說明，雙擊或點下方按鈕綁定為本體／PIN1 光源"
            )
        else:
            self.lb_title.setText(f"#{self.idx + 1} {cand['channel_label']}")
            self.lb_sub.setText(f"{cand['w_mm']:.2f}×{cand['h_mm']:.2f}mm｜{cand['shape_tag']}｜{int(round(cand['score'] * 100))}%")
            self.setToolTip(
                f"#{self.idx + 1} {cand['channel_label']}（{cand['shape_tag']}）\n"
                f"尺寸：{cand['w_mm']:.2f} × {cand['h_mm']:.2f} mm｜中心偏移：({cand['dx_px']:+.1f}, {cand['dy_px']:+.1f}) px\n"
                f"矩形充實度：{cand['extent']:.2f}｜信心分數：{int(round(cand['score'] * 100))}%\n"
                f"單擊預覽、雙擊立即套用"
            )
        self._refresh_style()

    def set_selected(self, sel):
        self._selected = bool(sel) and self._active
        self._refresh_style()

    def _refresh_style(self):
        if not self._active:
            self.setStyleSheet("#ShapeTile16 { background:#f8f9fa; border:1px solid #eceff1; border-radius:7px; }")
        elif self._selected:
            self.setStyleSheet("#ShapeTile16 { background:#e8f0fe; border:2px solid #1a73e8; border-radius:7px; }")
        else:
            self.setStyleSheet("#ShapeTile16 { background:#ffffff; border:1px solid #dadce0; border-radius:7px; } #ShapeTile16:hover { border:1.5px solid #4285f4; background:#f8fbff; }")

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton and self._active:
            self.clicked.emit(self.idx)
        super().mousePressEvent(e)

    def mouseDoubleClickEvent(self, e):
        if e.button() == Qt.LeftButton and self._active:
            self.doubleClicked.emit(self.idx)
        super().mouseDoubleClickEvent(e)


class ShapePicker16Window(QWidget):
    """彩虹色差 4×4（16 宮格）候選形狀 ＆ 純光源濾鏡對照浮動視窗：
    - 元件本體形狀（套橘框）與 PIN1／極性點形狀（套紅框）：以 24 組虛擬 AOI 光源即時分割、嚴格去重後呈現最多 16 種獨立形狀。
    - 純光源視圖（16 光源）：以 16 種互補虛擬光源同步渲染目前元件，無框線遮擋直接比對清晰度，一鍵綁定為品名本體／PIN1 光源或切回算形狀。
    """

    def __init__(self, crop_win):
        super().__init__(crop_win, Qt.Window)
        self.crop_win = crop_win
        self.setAttribute(Qt.WA_QuitOnClose, False)
        self.setWindowTitle("彩虹色差選形 ＆ 16 光源濾鏡（16 宮格）")
        self.setWindowIcon(_make_rainbow_passive_icon(24))
        self.setStyleSheet(GOOGLE_LIGHT_QSS)
        self.resize(838, 756)
        self.setMinimumSize(824, 712)

        self._target_mode = "body"
        self._candidates = []
        self._sel_idx = -1

        vl = QVBoxLayout(self)
        vl.setContentsMargins(10, 8, 10, 8)
        vl.setSpacing(6)

        # 頂部三模式切換與色差綁定選項列
        top = QHBoxLayout()
        top.setSpacing(5)
        self.btn_mode_body = QPushButton("元件本體（套橘框）")
        self.btn_mode_body.setCheckable(True)
        self.btn_mode_body.setChecked(True)
        self.btn_mode_body.clicked.connect(lambda: self.scan_and_show("body"))
        top.addWidget(self.btn_mode_body)

        self.btn_mode_pin1 = QPushButton("PIN1（套紅框）")
        self.btn_mode_pin1.setCheckable(True)
        self.btn_mode_pin1.clicked.connect(lambda: self.scan_and_show("pin1"))
        top.addWidget(self.btn_mode_pin1)

        self.btn_mode_lights = QPushButton("純光源視圖（16光源）")
        self.btn_mode_lights.setCheckable(True)
        self.btn_mode_lights.setToolTip("同步以 16 種虛擬 AOI 光源檢視此元件（無框線遮擋），挑選最清楚的光源綁定至品名")
        self.btn_mode_lights.clicked.connect(lambda: self.scan_and_show("lights"))
        top.addWidget(self.btn_mode_lights)

        self.ck_bind_spec = QCheckBox("記住光源通道並綁定品名")
        self.ck_bind_spec.setChecked(True)
        self.ck_bind_spec.setToolTip("勾選後，套用所選形狀時會把該色差／虛擬光源通道存入此品名規格，讓同品名群組自動追中與實機掃檢都優先採用")
        top.addWidget(self.ck_bind_spec, 1)

        b_rescan = QPushButton("重新算圖")
        b_rescan.clicked.connect(lambda: self.scan_and_show(self._target_mode))
        top.addWidget(b_rescan)
        vl.addLayout(top)

        sum_row = QHBoxLayout()
        sum_row.setSpacing(8)
        self.lb_summary = QLabel("正在分析目前範圍內的多光譜色差形狀...")
        self.lb_summary.setStyleSheet("font-size:12px; font-weight:600; color:#1a73e8;")
        sum_row.addWidget(self.lb_summary, 1)

        self.ck_use_bound_light = QCheckBox("以已綁定光源顯示並重算")
        self.ck_use_bound_light.setChecked(True)
        self.ck_use_bound_light.setToolTip("勾選時，16 宮格直接套用此品名已綁定之虛擬光源畫面並重算候選框；取消勾選可暫時切回原始 RGB 全 24 光源掃描")
        self.ck_use_bound_light.toggled.connect(self._on_toggle_use_bound_light)
        self.ck_use_bound_light.hide()
        sum_row.addWidget(self.ck_use_bound_light)
        vl.addLayout(sum_row)

        # 中央 4×4 十六宮格
        grid_w = QWidget()
        gl = QGridLayout(grid_w)
        gl.setContentsMargins(0, 0, 0, 0)
        gl.setSpacing(6)
        self.tiles = []
        for i in range(16):
            tile = _ShapeTile16(i, grid_w)
            tile.clicked.connect(self._on_tile_selected)
            tile.doubleClicked.connect(self._on_tile_double_clicked)
            gl.addWidget(tile, i // 4, i % 4)
            self.tiles.append(tile)
        vl.addWidget(grid_w, 1)

        # 底部細節與套用列
        bot = QHBoxLayout()
        bot.setSpacing(6)
        self.lb_detail = QLabel("請點選上方任一候選形狀（雙擊直接套用）")
        self.lb_detail.setObjectName("MutedLabel")
        self.lb_detail.setWordWrap(True)
        bot.addWidget(self.lb_detail, 1)

        self.btn_bind_body_light = QPushButton("綁定本體光源並重算橘框")
        self.btn_bind_body_light.setObjectName("PrimaryBtn")
        self.btn_bind_body_light.setToolTip("將所選虛擬光源綁定為此品名本體光源，立即切換主預覽畫面為此光源並重算橘框候選")
        self.btn_bind_body_light.clicked.connect(lambda: self._bind_selected_light("body"))
        self.btn_bind_body_light.hide()
        bot.addWidget(self.btn_bind_body_light)

        self.btn_bind_pin1_light = QPushButton("綁定 PIN1 光源並重算紅框")
        self.btn_bind_pin1_light.setStyleSheet("background:#fce8e6; color:#c5221f; border:1px solid #e91e63; font-weight:700;")
        self.btn_bind_pin1_light.setToolTip("將所選虛擬光源綁定為此品名 PIN1 光源，立即切換主預覽畫面為此光源並重算 PIN1 紅框候選")
        self.btn_bind_pin1_light.clicked.connect(lambda: self._bind_selected_light("pin1"))
        self.btn_bind_pin1_light.hide()
        bot.addWidget(self.btn_bind_pin1_light)

        self.btn_scan_with_light = QPushButton("以此光源試算(不綁定)")
        self.btn_scan_with_light.setToolTip("不修改品名綁定，直接以此虛擬光源畫面切回形狀模式試算候選形狀")
        self.btn_scan_with_light.clicked.connect(self._scan_shapes_with_selected_light)
        self.btn_scan_with_light.hide()
        bot.addWidget(self.btn_scan_with_light)

        self.btn_apply = QPushButton("套用所選形狀")
        self.btn_apply.setObjectName("PrimaryBtn")
        self.btn_apply.setEnabled(False)
        self.btn_apply.clicked.connect(self._apply_current)
        bot.addWidget(self.btn_apply)

        b_close = QPushButton("關閉")
        b_close.clicked.connect(self.close)
        bot.addWidget(b_close)
        vl.addLayout(bot)

    def _on_toggle_use_bound_light(self, _checked):
        if self._target_mode in ("body", "pin1") and self.isVisible():
            self.scan_and_show(self._target_mode)

    def _sync_mode_buttons(self):
        is_body = (self._target_mode == "body")
        is_pin1 = (self._target_mode == "pin1")
        is_lights = (self._target_mode == "lights")
        self.btn_mode_body.setChecked(is_body)
        self.btn_mode_pin1.setChecked(is_pin1)
        self.btn_mode_lights.setChecked(is_lights)
        self.btn_mode_body.setStyleSheet("background:#fff3e0; color:#e65100; border:1.5px solid #ff8f00; font-weight:700;" if is_body else "")
        self.btn_mode_pin1.setStyleSheet("background:#fce8e6; color:#c5221f; border:1.5px solid #e91e63; font-weight:700;" if is_pin1 else "")
        self.btn_mode_lights.setStyleSheet("background:#e8f0fe; color:#1a73e8; border:1.5px solid #1a73e8; font-weight:700;" if is_lights else "")
        self.ck_bind_spec.setVisible(not is_lights)
        self.btn_apply.setVisible(not is_lights)
        self.btn_bind_body_light.setVisible(is_lights)
        self.btn_bind_pin1_light.setVisible(is_lights)
        self.btn_scan_with_light.setVisible(is_lights)

    def scan_and_show(self, target_mode="body", prefer_channel=""):
        cw = self.crop_win
        if cw._patch_bgr is None or cw._patch_bgr.size == 0:
            return []
        if target_mode == "lights":
            self._target_mode = "lights"
        elif cw._mode == "feature" or target_mode == "pin1":
            self._target_mode = "pin1"
        else:
            self._target_mode = "body"
        self.btn_mode_body.setEnabled(cw._mode != "feature")
        self._sync_mode_buttons()

        spec_key = cw.main_win._ref_spec_text(cw._ref) or cw._ref
        _, cur_body_ch, cur_pin1_ch = cw.main_win._get_spec_channels(cw._ref)

        if self._target_mode == "lights":
            self.ck_use_bound_light.hide()
            roi_rect = cw._calc_search_rect() if cw._mode != "feature" else cw._orange_rect
            self._candidates = render_rainbow_light_gallery(
                cw._patch_bgr, roi_rect=roi_rect, orange_rect=cw._orange_rect,
                bound_body=cur_body_ch, bound_pin1=cur_pin1_ch,
            )
            for i, tile in enumerate(self.tiles):
                tile.set_candidate(self._candidates[i] if i < len(self._candidates) else None)
            self.setWindowTitle(f"純光源濾鏡視圖 16 宮格 — {cw._ref}（{spec_key}）")
            self.lb_summary.setText(
                f"同步顯示 16 種虛擬 AOI 光源（無框線遮擋）｜目前品名綁定：本體[{rainbow_channel_label(cur_body_ch) or '自動'}]・PIN1[{rainbow_channel_label(cur_pin1_ch) or '自動'}]"
            )
            if self._candidates:
                self._on_tile_selected(0)
        else:
            bound_ch = cur_body_ch if self._target_mode == "body" else cur_pin1_ch
            if bound_ch:
                self.ck_use_bound_light.setText("套用已綁定光源重算")
                self.ck_use_bound_light.setToolTip(
                    f"目前綁定光源：{rainbow_channel_label(bound_ch)}（勾選時直接以該光源畫面重算；取消可切回原圖 24 光源）"
                )
                self.ck_use_bound_light.show()
            else:
                self.ck_use_bound_light.hide()

            eff_ch = str(prefer_channel or "").strip()
            if not eff_ch and bound_ch and self.ck_use_bound_light.isChecked():
                eff_ch = bound_ch
            use_bview = bool(eff_ch)

            roi_rect = cw._calc_search_rect() if self._target_mode == "body" else cw._orange_rect
            self._candidates = extract_rainbow_shape_candidates(
                cw._patch_bgr,
                roi_rect=roi_rect,
                orange_rect=cw._orange_rect,
                ppm_x=cw._ppm_x,
                ppm_y=cw._ppm_y,
                target_mode=self._target_mode,
                max_items=16,
                prefer_channel=eff_ch,
                use_bound_light_view=use_bview,
            )
            for i, tile in enumerate(self.tiles):
                tile.set_candidate(self._candidates[i] if i < len(self._candidates) else None)
            mode_lbl = "元件本體（藍搜尋框範圍）" if self._target_mode == "body" else "PIN1／極性點（橘框範圍內）"
            short_lbl = "橘框" if self._target_mode == "body" else "PIN1 紅框"
            self.setWindowTitle(f"彩虹色差選形 16 宮格 — {cw._ref}（{spec_key}）")
            if self._candidates:
                if eff_ch:
                    self.lb_summary.setText(
                        f"已以［{rainbow_channel_label(eff_ch)}］畫面重算 {len(self._candidates)} 種{short_lbl}候選（單擊預覽、雙擊套用）"
                    )
                else:
                    self.lb_summary.setText(
                        f"於「{mode_lbl}」以 24 組虛擬光源分割出 {len(self._candidates)} 種獨立候選形狀（單擊預覽、雙擊套用）"
                    )
                self._on_tile_selected(0)
            else:
                self._sel_idx = -1
                self.btn_apply.setEnabled(False)
                self.lb_summary.setText(f"於「{mode_lbl}」未偵測到明顯色差輪廓，可切至「純光源視圖」檢視或手動框選")
                self.lb_detail.setText("目前無可套用之候選形狀")

        self.show()
        self.raise_()
        self.activateWindow()
        return self._candidates

    def _on_tile_selected(self, idx):
        if not (0 <= idx < len(self._candidates)):
            return
        self._sel_idx = idx
        for i, tile in enumerate(self.tiles):
            tile.set_selected(i == idx)
        c = self._candidates[idx]
        if self._target_mode == "lights":
            self.lb_detail.setText(
                f"已選光源 #{idx + 1}［{c['channel_label']}］：{c.get('desc', c['shape_tag'])}｜對比度 {int(round(c['score'] * 100))}%"
            )
            self.btn_bind_body_light.setEnabled(self.crop_win._mode != "feature")
            self.btn_bind_pin1_light.setEnabled(True)
            self.btn_scan_with_light.setEnabled(True)
        else:
            act_txt = "套用橘框" if self._target_mode == "body" else "套用 PIN1 紅框"
            self.lb_detail.setText(
                f"已選 #{idx + 1}［{c['channel_label']}・{c['shape_tag']}］："
                f"{c['w_mm']:.2f}×{c['h_mm']:.2f} mm｜中心偏移 ({c['dx_px']:+.1f}, {c['dy_px']:+.1f}) px｜"
                f"信心 {int(round(c['score'] * 100))}% → 點「{act_txt}」生效"
            )
            self.btn_apply.setText(act_txt)
            self.btn_apply.setEnabled(True)

    def _on_tile_double_clicked(self, idx):
        self._on_tile_selected(idx)
        if self._target_mode == "lights":
            kind = "pin1" if self.crop_win._mode == "feature" else "body"
            self._bind_selected_light(kind)
        else:
            self._apply_current()

    def _bind_selected_light(self, kind="body", auto_rescan=True):
        if not (0 <= self._sel_idx < len(self._candidates)):
            return False
        cand = self._candidates[self._sel_idx]
        ch_key = cand.get("channel") or ""
        if not ch_key:
            return False
        ok = self.crop_win._bind_rainbow_light_only(ch_key, kind=kind)
        if ok:
            self.ck_use_bound_light.blockSignals(True)
            self.ck_use_bound_light.setChecked(True)
            self.ck_use_bound_light.blockSignals(False)
            if auto_rescan:
                nxt_mode = "pin1" if (kind == "pin1" or self.crop_win._mode == "feature") else "body"
                self.scan_and_show(nxt_mode, prefer_channel=ch_key)
            else:
                prev_idx = self._sel_idx
                self.scan_and_show("lights")
                if 0 <= prev_idx < len(self._candidates):
                    self._on_tile_selected(prev_idx)
        return ok

    def _scan_shapes_with_selected_light(self):
        if not (0 <= self._sel_idx < len(self._candidates)):
            return []
        ch_key = self._candidates[self._sel_idx].get("channel") or ""
        nxt_mode = "pin1" if self.crop_win._mode == "feature" else "body"
        return self.scan_and_show(nxt_mode, prefer_channel=ch_key)

    def _apply_current(self):
        if self._target_mode == "lights":
            kind = "pin1" if self.crop_win._mode == "feature" else "body"
            return self._bind_selected_light(kind)
        if not (0 <= self._sel_idx < len(self._candidates)):
            return False
        cand = self._candidates[self._sel_idx]
        ok = self.crop_win._apply_rainbow_shape_choice(
            cand,
            target_mode=self._target_mode,
            bind_spec_rule=bool(self.ck_bind_spec.isChecked()),
        )
        if ok:
            self.close()
        return ok


class PatchCropFloatingWindow(QWidget):
    """浮動放大裁切視窗：
    - mode='alt'     : 顯示位號橘框及周圍環境，直接拖曳即可精準調整橘框位置與大小（保留中心偏移不跑位），
                       支援依 SMD 規格／封裝安全同步群組、以及設定代料專屬 PIN1 與 PIN1 獨立搜尋框。
    - mode='feature' : 顯示標準件主料橘框，框選 PIN1／特徵點（紅框）與 PIN1 專屬搜尋框（紫虛線）。
    """

    def __init__(self, main_win):
        super().__init__(main_win, Qt.Window)
        self.main_win = main_win
        self.setAttribute(Qt.WA_QuitOnClose, False)
        self.resize(700, 840)
        self.setMinimumSize(560, 620)
        self.setStyleSheet(GOOGLE_LIGHT_QSS)

        self._mode = "alt"
        self._ref = ""
        self._patch_bgr = None
        self._orange_rect = None
        self._orange_center_offset_px = (0.0, 0.0)
        self._ppm_x = 1.0
        self._ppm_y = 1.0
        self._orig_w_mm = 1.5
        self._orig_h_mm = 1.5
        self._src_label = ""
        self._unit_no = None
        self._sel_rect = None
        self._alt_feat_rect = None
        self._alt_feat_search_rect = None
        self._on_alt_added_cb = None
        self._ctx_base_offset_mm = (0.0, 0.0)
        self._orange_dragged = False
        self._grip_drag_state = None
        self._preview_expanded = False
        self._saved_normal_layout = None
        self._preview_use_bound_light = True
        self._active_display_light_ch = ""

        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(6)

        hdr_row = QHBoxLayout()
        hdr_row.setSpacing(6)
        self.lb_header = QLabel("在下方畫布直接拖曳即可精準調整橘框（拖曳預覽框四角落藍點可放大視圖）")
        self.lb_header.setObjectName("SectionTitle")
        self.lb_header.setWordWrap(True)
        hdr_row.addWidget(self.lb_header, 1)

        self.btn_toggle_light_preview = QPushButton("")
        self.btn_toggle_light_preview.setCheckable(True)
        self.btn_toggle_light_preview.setChecked(True)
        self.btn_toggle_light_preview.setToolTip(
            "切換上方元件預覽畫布顯示「已綁定虛擬光源」或「原始 RGB 原圖」\n"
            "（僅改變視覺預覽方便精準框選，存檔仍保留原始 RGB 像素供比對引擎即時濾光）"
        )
        self.btn_toggle_light_preview.clicked.connect(self._toggle_light_preview)
        self.btn_toggle_light_preview.hide()
        hdr_row.addWidget(self.btn_toggle_light_preview)
        lay.addLayout(hdr_row)

        self.canvas = _CropCanvas()
        self.canvas.setMinimumHeight(170)
        self.canvas.rectSelected.connect(self._on_rect_selected)
        self.canvas.featRectSelected.connect(self._on_alt_feat_selected)
        self.canvas.featSearchRectSelected.connect(self._on_alt_feat_search_selected)

        # 上方元件預覽框（包覆 _CropCanvas，四角落可按住拖曳放大視圖、雙擊快速放大／還原）
        self.preview_frame = _ResizableCropPreviewFrame(self.canvas)
        for _c, _grip in self.preview_frame.grips.items():
            _grip.dragStarted.connect(self._on_preview_grip_start)
            _grip.dragMoved.connect(self._on_preview_grip_move)
            _grip.dragFinished.connect(self._on_preview_grip_end)
            _grip.doubleClicked.connect(lambda _corner: self.toggle_preview_expand())

        # 上下可調式分割容器：上方為四角可拖曳放大的元件預覽框，下方為即時狀態與編輯控制區
        self.v_splitter = QSplitter(Qt.Vertical)
        self.v_splitter.setChildrenCollapsible(False)
        self.v_splitter.setHandleWidth(7)
        self.v_splitter.setStyleSheet(
            "QSplitter::handle:vertical { background: #e8eaed; border-top: 1px solid #dadce0; "
            "border-bottom: 1px solid #dadce0; height: 6px; margin: 2px 0; }"
            "QSplitter::handle:vertical:hover { background: #d2e3fc; }"
        )
        self.v_splitter.addWidget(self.preview_frame)

        bottom_panel = QWidget()
        bottom_panel.setMinimumHeight(130)
        blay = QVBoxLayout(bottom_panel)
        blay.setContentsMargins(0, 2, 0, 0)
        blay.setSpacing(5)

        self.lb_sel = QLabel("直接拖曳畫布可調整橘框範圍與位置（不拖曳則直接沿用目前橘框加入代料）")
        self.lb_sel.setObjectName("MutedLabel")
        self.lb_sel.setWordWrap(True)
        blay.addWidget(self.lb_sel)

        # 下方編輯控制區放進無框捲動容器，拖大上方預覽視圖時仍可流暢捲動所有設定
        ctrl_scroll = QScrollArea()
        ctrl_scroll.setWidgetResizable(True)
        ctrl_scroll.setFrameShape(QFrame.NoFrame)
        ctrl_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        ctrl_box = QWidget()
        clay = QVBoxLayout(ctrl_box)
        clay.setContentsMargins(0, 0, 2, 0)
        clay.setSpacing(6)

        # 主料下方一排已登錄代料小圖（僅於編輯元件 UI 內檢視與移除代料）
        self.w_alt_strip = QFrame()
        self.w_alt_strip.setObjectName("SectionCard")
        vas = QVBoxLayout(self.w_alt_strip)
        vas.setContentsMargins(8, 5, 8, 5)
        vas.setSpacing(4)
        has_top = QHBoxLayout()
        has_top.setSpacing(6)
        self.lb_alt_strip_title = QLabel("已登錄代料（0 張）— 點選小圖可移除")
        self.lb_alt_strip_title.setStyleSheet("font-weight:700; font-size:12px; color:#3c4043;")
        has_top.addWidget(self.lb_alt_strip_title, 1)
        self.btn_remove_alt = QPushButton("移除選取代料")
        self.btn_remove_alt.setObjectName("DangerBtn")
        self.btn_remove_alt.setEnabled(False)
        self.btn_remove_alt.setToolTip("移除目前點選的代料參考圖（主料不可移除）")
        self.btn_remove_alt.clicked.connect(self._remove_selected_alt)
        has_top.addWidget(self.btn_remove_alt)
        vas.addLayout(has_top)

        self.lst_existing_alts = QListWidget()
        self.lst_existing_alts.setViewMode(QListWidget.IconMode)
        self.lst_existing_alts.setFlow(QListWidget.LeftToRight)
        self.lst_existing_alts.setWrapping(False)
        self.lst_existing_alts.setMovement(QListWidget.Static)
        self.lst_existing_alts.setResizeMode(QListWidget.Adjust)
        self.lst_existing_alts.setIconSize(QSize(48, 48))
        self.lst_existing_alts.setGridSize(QSize(138, 84))
        self.lst_existing_alts.setFixedHeight(90)
        self.lst_existing_alts.setWordWrap(True)
        self.lst_existing_alts.setTextElideMode(Qt.ElideNone)
        self.lst_existing_alts.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.lst_existing_alts.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.lst_existing_alts.currentItemChanged.connect(self._on_existing_alt_selected)
        vas.addWidget(self.lst_existing_alts)
        clay.addWidget(self.w_alt_strip)

        # 品名規格設定（綁定元件品名 Spec：偏移上限 px 與特徵分數規格 — 收斂藏於編輯元件／加影像視窗）
        self.gb_spec = QGroupBox("品名規格設定（綁定元件品名 Spec：偏移上限 ＆ 特徵分數規格）")
        vsp = QVBoxLayout(self.gb_spec)
        vsp.setContentsMargins(8, 5, 8, 5)
        vsp.setSpacing(4)
        self.lb_spec_rule_key = QLabel("品名：—")
        self.lb_spec_rule_key.setStyleSheet("font-weight:700; font-size:12px; color:#1a73e8;")
        self.lb_spec_rule_key.setWordWrap(True)
        vsp.addWidget(self.lb_spec_rule_key)
        hsr = QHBoxLayout()
        hsr.setSpacing(6)
        hsr.addWidget(QLabel("偏移上限(px)"))
        self.sp_spec_max_off = QDoubleSpinBox()
        self.sp_spec_max_off.setRange(0.0, 200.0)
        self.sp_spec_max_off.setDecimals(1)
        self.sp_spec_max_off.setSingleStep(0.5)
        self.sp_spec_max_off.setSpecialValueText("不限")
        self.sp_spec_max_off.setToolTip("設定該品名允許的最大偏移 px（0 = 不限制；超過即判偏移超標 NG）")
        hsr.addWidget(self.sp_spec_max_off)
        hsr.addWidget(QLabel("特徵分數規格"))
        self.sp_spec_feat_min = QDoubleSpinBox()
        self.sp_spec_feat_min.setRange(0.0, 0.99)
        self.sp_spec_feat_min.setDecimals(2)
        self.sp_spec_feat_min.setSingleStep(0.02)
        self.sp_spec_feat_min.setSpecialValueText("依預設")
        self.sp_spec_feat_min.setToolTip("設定該品名特徵點／PIN1 的統一允收分數規格（0 = 依各特徵預設）")
        hsr.addWidget(self.sp_spec_feat_min)
        self.btn_apply_spec_rule = QPushButton("套用品名規格")
        self.btn_apply_spec_rule.setObjectName("PrimaryBtn")
        self.btn_apply_spec_rule.clicked.connect(self._on_apply_spec_rule)
        hsr.addWidget(self.btn_apply_spec_rule)
        vsp.addLayout(hsr)
        clay.addWidget(self.gb_spec)

        # 橘框範圍調整列（僅代料模式顯示：保留拖曳中心不跑位、依規格／封裝安全同步群組、更新主料與元件搜尋框）
        self.gb_orange = QGroupBox("橘框範圍調整（元件／代料共用裁切範圍，保留拖曳位置並回溯基底、主料與元件搜尋框）")
        vo = QVBoxLayout(self.gb_orange)
        vo.setContentsMargins(8, 6, 8, 6)
        vo.setSpacing(5)

        ho1 = QHBoxLayout()
        ho1.setSpacing(5)
        ho1.addWidget(QLabel("橘框寬"))
        self.sp_ob_w = QDoubleSpinBox()
        self.sp_ob_w.setRange(0.20, 30.0)
        self.sp_ob_w.setSingleStep(0.10)
        self.sp_ob_w.setDecimals(2)
        self.sp_ob_w.setSuffix(" mm")
        self.sp_ob_w.valueChanged.connect(self._preview_orange_resize)
        ho1.addWidget(self.sp_ob_w)
        ho1.addWidget(QLabel("高"))
        self.sp_ob_h = QDoubleSpinBox()
        self.sp_ob_h.setRange(0.20, 30.0)
        self.sp_ob_h.setSingleStep(0.10)
        self.sp_ob_h.setDecimals(2)
        self.sp_ob_h.setSuffix(" mm")
        self.sp_ob_h.valueChanged.connect(self._preview_orange_resize)
        ho1.addWidget(self.sp_ob_h)
        ho1.addWidget(QLabel("元件搜尋框"))
        self.sp_ob_search = QDoubleSpinBox()
        self.sp_ob_search.setRange(0.05, 5.0)
        self.sp_ob_search.setSingleStep(0.05)
        self.sp_ob_search.setDecimals(2)
        self.sp_ob_search.setSuffix(" mm")
        self.sp_ob_search.valueChanged.connect(self._preview_orange_resize)
        ho1.addWidget(self.sp_ob_search)
        vo.addLayout(ho1)

        ho2 = QHBoxLayout()
        ho2.setSpacing(5)
        self.btn_role_orange = QPushButton("框選橘框")
        self.btn_role_orange.setCheckable(True)
        self.btn_role_orange.setChecked(True)
        self.btn_role_orange.setToolTip("在畫布上直接框選新的橘框位置與大小（保留精準中心，不跑位）")
        self.btn_role_orange.clicked.connect(lambda: self._set_drag_role("crop"))
        ho2.addWidget(self.btn_role_orange)
        self.shape_picker_win = ShapePicker16Window(self)
        self.btn_rainbow_shapes = QPushButton()
        self.btn_rainbow_shapes.setIcon(_make_rainbow_passive_icon(24))
        self.btn_rainbow_shapes.setIconSize(QSize(24, 24))
        self.btn_rainbow_shapes.setFixedSize(36, 28)
        self.btn_rainbow_shapes.setToolTip(
            "彩虹色差選形（16 宮格）：對目前藍搜尋框範圍以多光譜色差算圖，\n"
            "於浮動 16 宮格列出抓到的獨立形狀供點選，並可綁定色差通道至同品名群組"
        )
        self.btn_rainbow_shapes.setStyleSheet(
            "QPushButton { background:#ffffff; border:1.5px solid #dadce0; border-radius:6px; padding:1px; }"
            "QPushButton:hover { border:1.5px solid #1a73e8; background:#f0f6ff; }"
        )
        self.btn_rainbow_shapes.clicked.connect(lambda: self.open_rainbow_shape_picker("body"))
        ho2.addWidget(self.btn_rainbow_shapes)
        b_up = QPushButton("放大 +20%")
        b_up.clicked.connect(lambda: self._scale_orange_box(1.20))
        ho2.addWidget(b_up)
        b_dn = QPushButton("縮小 -20%")
        b_dn.clicked.connect(lambda: self._scale_orange_box(0.80))
        ho2.addWidget(b_dn)
        ho2.addWidget(QLabel("同步範圍"))
        self.cb_sync_scope = QComboBox()
        self.cb_sync_scope.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.cb_sync_scope.setMinimumContentsLength(12)
        self.cb_sync_scope.setToolTip("僅同步相同料件規格或同封裝（例：CAP_01005 不會蓋掉 CAP_0201）；預設只改此位號")
        self.cb_sync_scope.currentIndexChanged.connect(self._update_sync_center_checkbox)
        ho2.addWidget(self.cb_sync_scope, 1)
        vo.addLayout(ho2)

        self.ck_auto_snap_body = QCheckBox("群組自動追色差圖塊鎖中（依本顆外型＋座標附近色差自動拉正半截元件）")
        self.ck_auto_snap_body.setChecked(True)
        self.ck_auto_snap_body.setToolTip(
            "勾選後，群組套用時會對群組內每顆元件在其 CAD 座標附近自動搜尋色差圖塊與旋轉後本體外型，"
            "將偏位／裁到一半的元件自動拉回正中心並回寫座標偏移（位移限制於元件自身寬高 45% 內，不誤跳鄰件）"
        )
        vo.addWidget(self.ck_auto_snap_body)

        self.ck_sync_center_shift = QCheckBox("同步群組中心偏移（依各顆旋轉角 Δθ 自動換算，系統性 CAD 原點偏差時才勾選）")
        self.ck_sync_center_shift.setChecked(False)
        self.ck_sync_center_shift.setEnabled(False)
        self.ck_sync_center_shift.setToolTip(
            "勾選後，拖曳橘框所產生的中心位移會依 0°/90°/180°/270° 旋轉角自動換算並同步至上方群組所有元件；"
            "未勾選時僅調整本顆中心，避免單顆貼片微偏影響群組其他元件"
        )
        vo.addWidget(self.ck_sync_center_shift)

        b_apply_ob = QPushButton("套用新橘框（含已框 PIN1）並同步更新基底、主料與元件搜尋框")
        b_apply_ob.setObjectName("PrimaryBtn")
        b_apply_ob.setToolTip("同時將橘框大小與已框選的 PIN1／PIN1 搜尋框（依各顆旋轉角自動換算）同步套用至上方選擇的群組")
        b_apply_ob.clicked.connect(self._commit_orange_box)
        vo.addWidget(b_apply_ob)
        clay.addWidget(self.gb_orange)

        # PIN1 / 特徵點 ＆ PIN1 專屬搜尋框（代料模式＆主料特徵模式皆支援）
        self.gb_alt_feat = QGroupBox("PIN1 / 特徵點 ＆ PIN1 專屬搜尋框（可按上方藍色鈕群組套用，或下方確認加入）")
        vaf = QVBoxLayout(self.gb_alt_feat)
        vaf.setContentsMargins(8, 6, 8, 6)
        vaf.setSpacing(5)
        haf1 = QHBoxLayout()
        haf1.setSpacing(5)
        self.btn_role_feat = QPushButton("① 框選 PIN1 / 特徵點（紅框）")
        self.btn_role_feat.setCheckable(True)
        self.btn_role_feat.clicked.connect(lambda: self._set_drag_role("feature"))
        haf1.addWidget(self.btn_role_feat, 1)
        self.btn_rainbow_pin1 = QPushButton()
        self.btn_rainbow_pin1.setIcon(_make_rainbow_passive_icon(22))
        self.btn_rainbow_pin1.setIconSize(QSize(22, 22))
        self.btn_rainbow_pin1.setFixedSize(34, 28)
        self.btn_rainbow_pin1.setToolTip("彩虹色差抓 PIN1（16 宮格）：於橘框內以多光譜色差找出極性點／凹點形狀，並可綁定 PIN1 色差通道")
        self.btn_rainbow_pin1.setStyleSheet(
            "QPushButton { background:#ffffff; border:1.5px solid #dadce0; border-radius:6px; padding:1px; }"
            "QPushButton:hover { border:1.5px solid #e91e63; background:#fff5f7; }"
        )
        self.btn_rainbow_pin1.clicked.connect(lambda: self.open_rainbow_shape_picker("pin1"))
        haf1.addWidget(self.btn_rainbow_pin1)
        self.btn_role_feat_search = QPushButton("② 框選 PIN1 搜尋框（紫虛線）")
        self.btn_role_feat_search.setCheckable(True)
        self.btn_role_feat_search.setToolTip("框選 PIN1 自己的搜尋範圍（紫虛線），比對時只在這個範圍內搜尋 PIN1，未框則預設 ±6 px")
        self.btn_role_feat_search.clicked.connect(lambda: self._set_drag_role("feat_search"))
        haf1.addWidget(self.btn_role_feat_search, 1)
        b_clr_af = QPushButton("清除 PIN1")
        b_clr_af.clicked.connect(self._clear_alt_feat)
        haf1.addWidget(b_clr_af)
        vaf.addLayout(haf1)

        haf2 = QHBoxLayout()
        haf2.setSpacing(5)
        haf2.addWidget(QLabel("特徵名稱"))
        self.cb_alt_feat_name = QComboBox()
        self.cb_alt_feat_name.setEditable(True)
        self.cb_alt_feat_name.addItems(["PIN1", "極性點", "極性線", "文字特徵", "特徵點"])
        self.cb_alt_feat_name.currentTextChanged.connect(self._on_alt_feat_name_changed)
        haf2.addWidget(self.cb_alt_feat_name, 1)
        haf2.addWidget(QLabel("特徵點允收分數"))
        self.sp_alt_feat_thr = QDoubleSpinBox()
        self.sp_alt_feat_thr.setRange(0.20, 0.99)
        self.sp_alt_feat_thr.setSingleStep(0.05)
        self.sp_alt_feat_thr.setDecimals(2)
        self.sp_alt_feat_thr.setValue(0.70)
        self.sp_alt_feat_thr.valueChanged.connect(self._on_alt_feat_thr_changed)
        haf2.addWidget(self.sp_alt_feat_thr)
        vaf.addLayout(haf2)

        # 主料特徵點模式專用同步範圍列（代料模式共用上方橘框區的「同步範圍」，不重複顯示）
        self.row_feat_sync = QWidget()
        hfs = QHBoxLayout(self.row_feat_sync)
        hfs.setContentsMargins(0, 0, 0, 0)
        hfs.setSpacing(5)
        hfs.addWidget(QLabel("PIN1 同步範圍"))
        self.cb_feat_sync_scope = QComboBox()
        self.cb_feat_sync_scope.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.cb_feat_sync_scope.setMinimumContentsLength(14)
        self.cb_feat_sync_scope.setToolTip("將此 PIN1 紅框與紫虛線搜尋框依各顆旋轉角自動換算並批次套用至完全相同品名或同封裝元件")
        hfs.addWidget(self.cb_feat_sync_scope, 1)
        self.row_feat_sync.hide()
        vaf.addWidget(self.row_feat_sync)

        self.lb_alt_feat_info = QLabel("PIN1／特徵點：尚未框選（點「① 框選 PIN1」拖紅框，需要時再點「② 框選 PIN1 搜尋框」拖紫虛線）")
        self.lb_alt_feat_info.setObjectName("MutedLabel")
        self.lb_alt_feat_info.setWordWrap(True)
        vaf.addWidget(self.lb_alt_feat_info)
        clay.addWidget(self.gb_alt_feat)

        # 模式專用參數列（代料品名／料號；預設自動帶入該位號既有的品名，隱藏內部後綴或指紋）
        self.row_alt = QWidget()
        ha = QHBoxLayout(self.row_alt)
        ha.setContentsMargins(0, 0, 0, 0)
        ha.addWidget(QLabel("代料品名／料號"))
        self.ed_partno = QLineEdit()
        self.ed_partno.setPlaceholderText("預設自動帶入此位號品名，也可自行修改")
        ha.addWidget(self.ed_partno, 1)
        clay.addWidget(self.row_alt)

        self.row_feat = QWidget()
        hf = QHBoxLayout(self.row_feat)
        hf.setContentsMargins(0, 0, 0, 0)
        hf.addWidget(QLabel("特徵名稱"))
        self.cb_feat_name = QComboBox()
        self.cb_feat_name.setEditable(True)
        self.cb_feat_name.addItems(["PIN1", "極性點", "極性線", "文字特徵", "特徵點"])
        self.cb_feat_name.currentTextChanged.connect(self._on_feat_name_changed)
        hf.addWidget(self.cb_feat_name, 1)
        hf.addWidget(QLabel("合格門檻"))
        self.sp_feat_thr = QDoubleSpinBox()
        self.sp_feat_thr.setRange(0.20, 0.99)
        self.sp_feat_thr.setSingleStep(0.05)
        self.sp_feat_thr.setDecimals(2)
        self.sp_feat_thr.setValue(0.70)
        self.sp_feat_thr.valueChanged.connect(self._on_feat_thr_changed)
        hf.addWidget(self.sp_feat_thr)
        self.row_feat.hide()
        clay.addWidget(self.row_feat)

        ctrl_scroll.setWidget(ctrl_box)
        blay.addWidget(ctrl_scroll, 1)

        self.lb_err = QLabel("")
        self.lb_err.setWordWrap(True)
        self.lb_err.setStyleSheet(
            "background-color: #fce8e6; color: #c5221f; border: 1px solid #f6aea9; "
            "border-radius: 5px; padding: 5px 8px; font-weight: bold;"
        )
        self.lb_err.hide()
        blay.addWidget(self.lb_err)

        self.v_splitter.addWidget(bottom_panel)
        self.v_splitter.setStretchFactor(0, 1)
        self.v_splitter.setStretchFactor(1, 1)
        self.v_splitter.setSizes([270, 470])
        self.v_splitter.splitterMoved.connect(lambda *_: self.canvas.fit_full())
        lay.addWidget(self.v_splitter, 1)

        hb = QHBoxLayout()
        hb.addStretch(1)
        self.btn_confirm = QPushButton("確認加入")
        self.btn_confirm.setObjectName("SuccessBtn")
        self.btn_confirm.clicked.connect(self._on_confirm)
        hb.addWidget(self.btn_confirm)
        b_cancel = QPushButton("關閉")
        b_cancel.clicked.connect(self.close)
        hb.addWidget(b_cancel)
        lay.addLayout(hb)

    def _avail_screen_rect(self):
        scr = self.screen() or QApplication.primaryScreen()
        if scr is not None and QApplication.platformName() != "offscreen":
            av = scr.availableGeometry()
            if av.width() >= 640 and av.height() >= 480:
                return av
        return QRectF(0, 0, 1920, 1080).toRect()

    def _on_preview_grip_start(self, corner, _gpos):
        sizes = self.v_splitter.sizes()
        top_h = sizes[0] if len(sizes) >= 2 and sizes[0] > 0 else max(180, self.preview_frame.height())
        bot_h = sizes[1] if len(sizes) >= 2 and sizes[1] > 0 else max(140, self.height() - top_h - 90)
        self._grip_drag_state = {
            "corner": str(corner),
            "geom": self.geometry(),
            "top_h": int(top_h),
            "bot_h": int(bot_h),
        }
        self.preview_frame.set_dragging_visual(
            True, f"預覽視圖 {self.preview_frame.width()} × {int(top_h)} px"
        )

    def _on_preview_grip_move(self, corner, dx, dy):
        st = self._grip_drag_state
        if not st:
            return
        c = str(corner or st["corner"])
        og = st["geom"]
        ox, oy, ow, oh = og.x(), og.y(), og.width(), og.height()
        orig_top_h = st["top_h"]
        orig_bot_h = st["bot_h"]
        avail = self._avail_screen_rect()

        # 水平方向：右側兩角向外拉增加寬度；左側兩角向左拉增加寬度並錨定右邊界
        delta_h = int(dx) if c in ("tr", "br") else -int(dx)
        min_w = self.minimumWidth()
        max_w = max(min_w + 180, avail.width() - 24)
        new_w = max(min_w, min(max_w, ow + delta_h))
        new_x = ox + (ow - new_w) if c in ("tl", "bl") else ox
        new_x = max(avail.left(), min(new_x, max(avail.left(), avail.right() - new_w + 1)))

        # 垂直方向：下方兩角向下拉放大預覽高度；上方兩角向上拉放大預覽高度並錨定下邊界
        delta_v = int(dy) if c in ("bl", "br") else -int(dy)
        min_top_h = 180
        min_bot_h = 130
        non_split_h = max(64, oh - (orig_top_h + orig_bot_h))
        max_win_h = max(self.minimumHeight(), avail.height() - 32)
        want_top_h = max(min_top_h, orig_top_h + delta_v)
        want_win_h = non_split_h + want_top_h + orig_bot_h
        new_h = max(self.minimumHeight(), min(max_win_h, want_win_h))
        avail_split_h = max(min_top_h + min_bot_h, new_h - non_split_h)
        new_top_h = max(min_top_h, min(want_top_h, avail_split_h - min_bot_h))
        new_bot_h = max(min_bot_h, avail_split_h - new_top_h)

        new_y = oy + (oh - new_h) if c in ("tl", "tr") else oy
        new_y = max(avail.top(), min(new_y, max(avail.top(), avail.bottom() - new_h + 1)))

        self.setGeometry(int(new_x), int(new_y), int(new_w), int(new_h))
        self.v_splitter.setSizes([int(new_top_h), int(new_bot_h)])
        self.preview_frame.set_dragging_visual(
            True, f"預覽視圖 {max(1, int(new_w) - 24)} × {int(new_top_h)} px"
        )
        self.canvas.fit_full()

    def _on_preview_grip_end(self, _corner):
        self._grip_drag_state = None
        sizes = self.v_splitter.sizes()
        if len(sizes) >= 2 and sizes[0] >= 360:
            self._preview_expanded = True
        elif len(sizes) >= 2 and sizes[0] <= 290:
            self._preview_expanded = False
        self.preview_frame.set_expanded_hint(self._preview_expanded)
        self.preview_frame.set_dragging_visual(False)
        self.canvas.fit_full()
        QTimer.singleShot(0, self.canvas.fit_full)

    def toggle_preview_expand(self):
        """雙擊任一角點可一鍵切換超大元件框選視圖／還原預設大小。"""
        avail = self._avail_screen_rect()
        if not self._preview_expanded:
            self._saved_normal_layout = (self.geometry(), list(self.v_splitter.sizes() or [270, 470]))
            cur = self.geometry()
            exp_w = min(max(cur.width(), 920), max(self.minimumWidth(), avail.width() - 40))
            exp_h = min(max(cur.height(), 920), max(self.minimumHeight(), avail.height() - 48))
            cx, cy = cur.center().x(), cur.center().y()
            nx = max(avail.left(), min(cx - exp_w // 2, max(avail.left(), avail.right() - exp_w + 1)))
            ny = max(avail.top(), min(cy - exp_h // 2, max(avail.top(), avail.bottom() - exp_h + 1)))
            non_split = max(72, cur.height() - sum(self.v_splitter.sizes() or [270, 470]))
            avail_split = max(340, exp_h - non_split)
            exp_top = max(340, int(round(avail_split * 0.62)))
            exp_bot = max(130, avail_split - exp_top)
            self.setGeometry(int(nx), int(ny), int(exp_w), int(exp_h))
            self.v_splitter.setSizes([int(exp_top), int(exp_bot)])
            self._preview_expanded = True
        else:
            if self._saved_normal_layout is not None:
                og, osz = self._saved_normal_layout
                self.setGeometry(og)
                self.v_splitter.setSizes(osz)
            else:
                self.resize(700, 840)
                self.v_splitter.setSizes([270, 470])
            self._preview_expanded = False
        self.preview_frame.set_expanded_hint(self._preview_expanded)
        self.canvas.fit_full()
        QTimer.singleShot(0, self.canvas.fit_full)

    def _refresh_existing_alts(self):
        """於主料下方一排小圖顯示目前元件的主料與所有已登錄代料（隱藏技術後綴或指紋），並可選取移除代料。"""
        self.lst_existing_alts.clear()
        self.btn_remove_alt.setEnabled(False)
        ref = self._ref
        if not ref or not self.main_win.golden:
            self.lb_alt_strip_title.setText("已登錄代料（0 張）")
            return
        d = self.main_win.ref_dir(ref, create=False)
        if not d or not os.path.isdir(d):
            self.lb_alt_strip_title.setText("已登錄代料（0 張）")
            return
        meta = self.main_win.ref_meta(ref)
        alt_idx = 0
        for f in sorted(os.listdir(d), key=lambda fn: (0 if fn == "main.png" else 1, fn)):
            if not f.lower().endswith(".png") or f.startswith("feat_") or f.startswith("alt_feat_"):
                continue
            im = imread_any(os.path.join(d, f))
            if im is None:
                continue
            m = meta.get(f, {})
            if f == "main.png":
                lbl = "主料"
                tip = f"{ref} 主料（不可移除）"
            else:
                alt_idx += 1
                clean_name = self.main_win._format_alt_display_name(m, ref=ref)
                lbl = f"代料 #{alt_idx}\n{clean_name}"
                fp = m.get("fingerprint", "")
                fp_s = f"｜指紋 {fp}" if fp else ""
                tip = f"代料 #{alt_idx}｜品名：{clean_name}｜來源：{m.get('src', '')}｜時間：{m.get('t', '')}{fp_s}"
            it = QListWidgetItem(QIcon(np2pix(im).scaled(56, 56, Qt.KeepAspectRatio, Qt.SmoothTransformation)), lbl)
            it.setData(Qt.UserRole, f)
            it.setToolTip(tip)
            self.lst_existing_alts.addItem(it)
        self.lb_alt_strip_title.setText(f"已登錄代料（{alt_idx} 張）— 點選小圖可移除")

    def _on_existing_alt_selected(self, cur, _prev):
        if cur is None:
            self.btn_remove_alt.setEnabled(False)
            return
        fn = cur.data(Qt.UserRole) or ""
        self.btn_remove_alt.setEnabled(bool(fn and fn != "main.png"))

    def _remove_selected_alt(self):
        it = self.lst_existing_alts.currentItem()
        if not it or not self._ref:
            return
        fn = it.data(Qt.UserRole) or ""
        if not fn or fn == "main.png":
            self._show_err("主料不可移除")
            return
        if self.main_win.remove_ref_alt(self._ref, fn):
            self.lb_err.hide()
            self._refresh_existing_alts()

    def _sync_spec_rule_widgets(self, ref):
        spec_key, max_off_px, spec_feat_min = self.main_win._get_spec_rule(ref)
        _, body_ch, pin1_ch = self.main_win._get_spec_channels(ref)
        ch_parts = []
        if body_ch:
            ch_parts.append(f"本體色差:{rainbow_channel_label(body_ch)}")
        if pin1_ch:
            ch_parts.append(f"PIN1色差:{rainbow_channel_label(pin1_ch)}")
        ch_suffix = ("｜" + " / ".join(ch_parts)) if ch_parts else ""
        self.lb_spec_rule_key.setText(f"綁定品名：{spec_key}{ch_suffix}")
        for sp, val in ((self.sp_spec_max_off, max_off_px), (self.sp_spec_feat_min, spec_feat_min)):
            sp.blockSignals(True)
            sp.setValue(val)
            sp.blockSignals(False)

    def open_rainbow_shape_picker(self, target_mode="body"):
        """開啟 4×4 十六宮格彩虹色差選形／純光源濾鏡浮動視窗，針對目前範圍以多組虛擬 AOI 光源即時算圖。"""
        if self._patch_bgr is None or self._patch_bgr.size == 0:
            self._show_err("尚未載入元件影像，無法進行色差算圖")
            return []
        if self._mode == "feature" and target_mode != "lights":
            target_mode = "pin1"
        cands = self.shape_picker_win.scan_and_show(target_mode=target_mode)
        if not cands:
            self.main_win.notify("warn", "目前範圍未偵測到明顯色差候選形狀，可切換「純光源視圖」檢視或微調搜尋框")
        return cands

    def _active_preview_light_channel(self):
        """依目前模式／框選對象（橘框=本體光源；PIN1=PIN1光源）回傳已綁定的虛擬光源鍵值。"""
        if not self._ref:
            return ""
        _, body_ch, pin1_ch = self.main_win._get_spec_channels(self._ref)
        role = getattr(self.canvas, "_drag_role", "crop")
        if self._mode == "feature" or role in ("feature", "feat_search"):
            return pin1_ch or body_ch or ""
        return body_ch or ""

    def _get_display_patch_bgr(self):
        """回傳上方預覽畫布要顯示的影像（啟用綁定光源時即時套用虛擬光源濾鏡；存檔裁切仍永遠取用原始 _patch_bgr）。"""
        if self._patch_bgr is None or self._patch_bgr.size == 0:
            self._active_display_light_ch = ""
            return self._patch_bgr
        ch = self._active_preview_light_channel()
        if self._preview_use_bound_light and ch:
            vis, _ = render_rainbow_light_preview(self._patch_bgr, ch)
            if vis is not None and vis.size > 0:
                self._active_display_light_ch = ch
                return vis
        self._active_display_light_ch = ""
        return self._patch_bgr

    def _sync_light_preview_btn(self):
        ch = self._active_preview_light_channel()
        if not ch:
            self.btn_toggle_light_preview.hide()
            return
        lbl = rainbow_channel_label(ch) or ch
        self.btn_toggle_light_preview.blockSignals(True)
        self.btn_toggle_light_preview.setChecked(bool(self._preview_use_bound_light))
        self.btn_toggle_light_preview.blockSignals(False)
        if self._preview_use_bound_light:
            self.btn_toggle_light_preview.setText(f"光源預覽：{lbl}（切原圖）")
            self.btn_toggle_light_preview.setStyleSheet(
                "QPushButton { background:#e8f0fe; color:#1967d2; border:1.5px solid #1a73e8; "
                "border-radius:11px; padding:2px 9px; font-size:11px; font-weight:700; }"
                "QPushButton:hover { background:#d2e3fc; }"
            )
        else:
            self.btn_toggle_light_preview.setText(f"原圖預覽（切回 {lbl}）")
            self.btn_toggle_light_preview.setStyleSheet(
                "QPushButton { background:#f1f3f4; color:#3c4043; border:1px solid #dadce0; "
                "border-radius:11px; padding:2px 9px; font-size:11px; font-weight:600; }"
                "QPushButton:hover { background:#e8eaed; }"
            )
        self.btn_toggle_light_preview.show()

    def _toggle_light_preview(self):
        self._preview_use_bound_light = bool(self.btn_toggle_light_preview.isChecked())
        self._refresh_preview_light_canvas()

    def _refresh_preview_light_canvas(self):
        """依目前綁定光源與切換開關即時刷新上方預覽畫布影像（完整保留既有橘框／藍搜尋框／PIN1 紅紫框）。"""
        self._sync_light_preview_btn()
        if self._patch_bgr is None or self._patch_bgr.size == 0:
            return
        disp = self._get_display_patch_bgr()
        h, w = self._patch_bgr.shape[:2]
        if self._mode == "feature":
            self.canvas.load_patch(
                disp,
                orange_box=(1, 1, max(3, w - 1), max(3, h - 1)),
                feat_box=self._alt_feat_rect,
                feat_search_box=self._alt_feat_search_rect,
            )
        else:
            self.canvas.load_patch(
                disp,
                orange_box=self._orange_rect,
                search_box=self._calc_search_rect(),
                feat_box=self._alt_feat_rect,
                feat_search_box=self._alt_feat_search_rect,
            )

    def _bind_rainbow_light_only(self, channel_key, kind="body"):
        """於「純光源視圖」將所選虛擬 AOI 光源綁定至目前元件品名規格，並立即把上方框選預覽畫布切換為該光源視圖。"""
        if not self._ref or not channel_key:
            return False
        spec_k = self.main_win._set_spec_channel(self._ref, kind, channel_key)
        if not spec_k:
            return False
        self._sync_spec_rule_widgets(self._ref)
        self._preview_use_bound_light = True
        self._refresh_preview_light_canvas()
        lbl = rainbow_channel_label(channel_key)
        kind_lbl = "本體對位與群組追中" if kind == "body" else "PIN1／極性點優先驗證"
        self.lb_sel.setText(f"✓ 已將虛擬光源「{lbl}」綁定為品名「{spec_k}」之{kind_lbl}光源，並已套用至上方預覽畫面")
        self.main_win.notify("ok", f"[{self._ref}] 已將虛擬光源「{lbl}」綁定至品名 {spec_k}（{kind_lbl}）")
        return True

    def _apply_rainbow_shape_choice(self, cand, target_mode="body", bind_spec_rule=True):
        """套用使用者在 16 宮格點選的候選形狀至橘框或 PIN1 紅框，並選擇性將該彩虹色差通道綁定至品名規格。"""
        if not cand or self._patch_bgr is None or self._patch_bgr.size == 0:
            return False
        rect = cand.get("rect")
        if not rect or len(rect) != 4:
            return False
        h, w = self._patch_bgr.shape[:2]
        x0 = max(0, min(w - 3, int(round(rect[0]))))
        y0 = max(0, min(h - 3, int(round(rect[1]))))
        x1 = max(x0 + 3, min(w, int(round(rect[2]))))
        y1 = max(y0 + 3, min(h, int(round(rect[3]))))
        ch_key = str(cand.get("channel") or "").strip()
        ch_lbl = cand.get("channel_label") or rainbow_channel_label(ch_key) or "多光譜"
        shape_tag = cand.get("shape_tag") or ""

        kind = "body" if (target_mode == "body" and self._mode == "alt") else "pin1"
        bound_msg = ""
        if bind_spec_rule and ch_key and self._ref:
            spec_k = self.main_win._set_spec_channel(self._ref, kind, ch_key)
            if spec_k:
                self._sync_spec_rule_widgets(self._ref)
                self._preview_use_bound_light = True
                bound_msg = f"，並已綁定「{ch_lbl}」至品名 {spec_k}"

        if kind == "body":
            self._set_drag_role("crop")
            self._on_rect_selected(x0, y0, x1, y1)
            self.lb_sel.setText(
                f"✓ 已從 16 宮格套用「{ch_lbl}・{shape_tag}」橘框：({x0},{y0})→({x1},{y1}) [{x1 - x0}×{y1 - y0} px]（點藍色按鈕同步更新基底／群組）"
            )
            act_lbl = "橘框"
        else:
            self._set_drag_role("feature")
            self._on_alt_feat_selected(x0, y0, x1, y1)
            self._refresh_preview_light_canvas()
            self.lb_sel.setText(
                f"✓ 已從 16 宮格套用「{ch_lbl}・{shape_tag}」PIN1 紅框：({x0},{y0})→({x1},{y1}) [{x1 - x0}×{y1 - y0} px]"
            )
            act_lbl = "PIN1 紅框"

        self.main_win.notify("ok", f"[{self._ref}] 已套用彩虹 16 宮格候選{act_lbl}（{ch_lbl}・{shape_tag}，{x1 - x0}×{y1 - y0} px{bound_msg}）")
        return True

    def _on_apply_spec_rule(self):
        if not self._ref:
            return
        self.main_win._apply_spec_rule_for_ref(
            self._ref,
            float(self.sp_spec_max_off.value()),
            float(self.sp_spec_feat_min.value()),
        )
        self.lb_err.hide()

    def _update_sync_center_checkbox(self):
        refs = self.cb_sync_scope.currentData() or []
        multi = len(refs) > 1
        self.ck_sync_center_shift.setEnabled(multi)
        if not multi:
            self.ck_sync_center_shift.setChecked(False)

    def _populate_sync_scope_combo(self, ref):
        opts = self.main_win._ref_sync_groups(ref)
        for cb in (self.cb_sync_scope, self.cb_feat_sync_scope):
            cb.blockSignals(True)
            cb.clear()
            for idx, item in enumerate(opts):
                label, refs_list = item[0], item[1]
                tip = item[2] if len(item) >= 3 else label
                cb.addItem(label, list(refs_list))
                cb.setItemData(idx, tip, Qt.ToolTipRole)
            cb.setCurrentIndex(0)
            cb.blockSignals(False)
        self._update_sync_center_checkbox()

    def open_for_alt(
        self, ref, patch_bgr, part_no="", src_label="", unit_no=None,
        orange_rect=None, cur_w_mm=1.5, cur_h_mm=1.5, ppm_x=10.0, ppm_y=10.0, search_mm=0.30,
        on_alt_added=None, rot_deg=0.0, ctx_base_offset_mm=(0.0, 0.0),
    ):
        if getattr(self, "shape_picker_win", None) is not None and self.shape_picker_win.isVisible():
            self.shape_picker_win.close()
        self._mode = "alt"
        self._ref = ref
        self._rot_deg = float(rot_deg or 0.0)
        self._patch_bgr = patch_bgr.copy()
        self._ppm_x = max(float(ppm_x), 1e-3)
        self._ppm_y = max(float(ppm_y), 1e-3)
        self._orig_w_mm = max(0.1, float(cur_w_mm))
        self._orig_h_mm = max(0.1, float(cur_h_mm))
        self._src_label = src_label
        self._unit_no = unit_no
        self._sel_rect = None
        self._orange_dragged = False
        self._ctx_base_offset_mm = (
            float((ctx_base_offset_mm or (0.0, 0.0))[0]),
            float((ctx_base_offset_mm or (0.0, 0.0))[1]),
        )
        self._alt_feat_rect = None
        self._alt_feat_search_rect = None
        self._on_alt_added_cb = on_alt_added
        h, w = patch_bgr.shape[:2]
        if orange_rect is None:
            orange_rect = (1, 1, max(2, w - 2), max(2, h - 2))
        self._orange_rect = tuple(int(round(v)) for v in orange_rect)
        ox0, oy0, ox1, oy1 = self._orange_rect
        self._orange_center_offset_px = ((ox0 + ox1) / 2.0 - w / 2.0, (oy0 + oy1) / 2.0 - h / 2.0)

        for sp, val in ((self.sp_ob_w, self._orig_w_mm), (self.sp_ob_h, self._orig_h_mm), (self.sp_ob_search, float(search_mm))):
            sp.blockSignals(True)
            sp.setValue(val)
            sp.blockSignals(False)
        self.ck_sync_center_shift.setChecked(False)
        self._populate_sync_scope_combo(ref)
        self._sync_spec_rule_widgets(ref)
        self._refresh_existing_alts()

        rot_s = f"{self._rot_deg:g}°"
        self.setWindowTitle(f"元件編輯 ／ 加影像（規格・代料・橘框・PIN1）— {ref} ({rot_s})")
        self.lb_header.setText(
            f"[{ref} | 旋轉角 {rot_s}] 橘框(橘虛線) {ox1 - ox0}×{oy1 - oy0} px（{self._orig_w_mm:.2f}×{self._orig_h_mm:.2f} mm）｜元件搜尋框(藍點線) ±{float(search_mm):.2f} mm"
        )
        self.lb_sel.setText("直接在圖上拖曳即可微調橘框位置與大小（保留所框中心不跑位）；點彩虹元件鈕可開 16 宮格快速選形")
        self._refresh_alt_feat_info()
        default_part = (part_no or "").strip() or self.main_win._ref_spec_text(ref) or ref
        self.ed_partno.setText(default_part)
        self.gb_spec.show()
        self.gb_orange.show()
        self.gb_alt_feat.show()
        self.row_feat_sync.hide()
        self.cb_alt_feat_name.setVisible(True)
        self.sp_alt_feat_thr.setVisible(True)
        self.row_alt.show()
        self.row_feat.hide()
        self.btn_confirm.setText("確認裁切並加入代料")
        self.lb_err.hide()
        self._preview_use_bound_light = True
        self._set_drag_role("crop")
        self._refresh_preview_light_canvas()
        self.show()
        self.raise_()
        self.activateWindow()
        self._ensure_preview_fit()

    def _ensure_preview_fit(self):
        avail = self._avail_screen_rect()
        if self.height() > avail.height() - 32:
            self.resize(self.width(), max(self.minimumHeight(), avail.height() - 32))
        self.preview_frame._place_overlays()
        self.canvas.fit_full()
        QTimer.singleShot(0, self.preview_frame._place_overlays)
        QTimer.singleShot(0, self.canvas.fit_full)

    def _set_drag_role(self, role):
        is_feat = (role == "feature")
        is_fsearch = (role == "feat_search")
        is_orange = (not is_feat and not is_fsearch)
        self.btn_role_orange.setChecked(is_orange)
        self.btn_role_feat.setChecked(is_feat)
        self.btn_role_feat_search.setChecked(is_fsearch)
        self.btn_role_orange.setStyleSheet("background-color:#fff3e0; color:#e65100; border:1.5px solid #ff8f00; font-weight:bold;" if is_orange else "")
        self.btn_role_feat.setStyleSheet("background-color:#fce8e6; color:#c5221f; border:1.5px solid #e91e63; font-weight:bold;" if is_feat else "")
        self.btn_role_feat_search.setStyleSheet("background-color:#f3e5f5; color:#6a1b9a; border:1.5px solid #ab47bc; font-weight:bold;" if is_fsearch else "")
        self.canvas.set_drag_role(role)
        want_ch = self._active_preview_light_channel() if self._preview_use_bound_light else ""
        if self._patch_bgr is not None and want_ch != self._active_display_light_ch and self.isVisible():
            self._refresh_preview_light_canvas()
        else:
            self._sync_light_preview_btn()

    def _clear_alt_feat(self):
        self._alt_feat_rect = None
        self._alt_feat_search_rect = None
        if self._mode == "feature":
            self._sel_rect = None
        self.canvas.clear_feat_rect()
        self.canvas.clear_feat_search_rect()
        self._refresh_alt_feat_info()

    def _refresh_alt_feat_info(self):
        f_rect = self._alt_feat_rect if self._alt_feat_rect is not None else (self._sel_rect if self._mode == "feature" else None)
        if not f_rect:
            self.lb_alt_feat_info.setText("PIN1／特徵點：尚未框選（點「① 框選 PIN1」拖紅框，需要時再點「② 框選 PIN1 搜尋框」拖紫虛線）")
            return
        x0, y0, x1, y1 = f_rect
        fname = (self.cb_feat_name.currentText().strip() if self._mode == "feature" else self.cb_alt_feat_name.currentText().strip()) or "PIN1"
        fthr = self.sp_feat_thr.value() if self._mode == "feature" else self.sp_alt_feat_thr.value()
        if self._alt_feat_search_rect:
            sx0, sy0, sx1, sy1 = self._alt_feat_search_rect
            s_txt = f"｜PIN1 搜尋框 {sx1 - sx0}×{sy1 - sy0} px"
        else:
            s_txt = "｜PIN1 搜尋框：預設 ±6 px（可點②自訂紫虛線）"
        self.lb_alt_feat_info.setText(
            f"✓ 已框選「{fname}」：({x0},{y0})→({x1},{y1}) [{x1 - x0}×{y1 - y0} px]｜允收 ≥ {fthr:.2f}{s_txt}"
        )

    def _on_alt_feat_selected(self, x0, y0, x1, y1):
        self._alt_feat_rect = (x0, y0, x1, y1)
        if self._mode == "feature":
            self._sel_rect = (x0, y0, x1, y1)
        self.lb_err.hide()
        self._refresh_alt_feat_info()

    def _on_alt_feat_search_selected(self, x0, y0, x1, y1):
        self._alt_feat_search_rect = (x0, y0, x1, y1)
        self.lb_err.hide()
        self._refresh_alt_feat_info()

    def _show_err(self, msg):
        self.lb_err.setText(msg)
        self.lb_err.show()
        self.main_win.notify("warn", msg)

    def _calc_search_rect(self):
        if self._patch_bgr is None or self._orange_rect is None:
            return None
        h, w = self._patch_bgr.shape[:2]
        ox0, oy0, ox1, oy1 = self._orange_rect
        sx_pad = max(1.0, self.sp_ob_search.value() * self._ppm_x)
        sy_pad = max(1.0, self.sp_ob_search.value() * self._ppm_y)
        return (
            max(0, int(round(ox0 - sx_pad))),
            max(0, int(round(oy0 - sy_pad))),
            min(w, int(round(ox1 + sx_pad))),
            min(h, int(round(oy1 + sy_pad))),
        )

    def _scale_orange_box(self, factor):
        new_w = max(0.20, min(30.0, self.sp_ob_w.value() * factor))
        new_h = max(0.20, min(30.0, self.sp_ob_h.value() * factor))
        self.sp_ob_w.blockSignals(True)
        self.sp_ob_h.blockSignals(True)
        self.sp_ob_w.setValue(new_w)
        self.sp_ob_h.setValue(new_h)
        self.sp_ob_w.blockSignals(False)
        self.sp_ob_h.blockSignals(False)
        if factor < 1.0:
            self.sp_ob_search.blockSignals(True)
            self.sp_ob_search.setValue(max(0.05, round(self.sp_ob_search.value() * factor, 2)))
            self.sp_ob_search.blockSignals(False)
        self._preview_orange_resize()

    def _preview_orange_resize(self):
        if self._mode != "alt" or self._patch_bgr is None:
            return
        h, w = self._patch_bgr.shape[:2]
        ow_px = max(4.0, self.sp_ob_w.value() * self._ppm_x)
        oh_px = max(4.0, self.sp_ob_h.value() * self._ppm_y)
        dx_px, dy_px = self._orange_center_offset_px
        cx, cy = w / 2.0 + dx_px, h / 2.0 + dy_px
        ox0 = max(1, int(round(cx - ow_px / 2.0)))
        oy0 = max(1, int(round(cy - oh_px / 2.0)))
        ox1 = min(w - 1, int(round(cx + ow_px / 2.0)))
        oy1 = min(h - 1, int(round(cy + oh_px / 2.0)))
        self._orange_rect = (ox0, oy0, max(ox0 + 2, ox1), max(oy0 + 2, oy1))
        self.canvas.load_patch(
            self._get_display_patch_bgr(), orange_box=self._orange_rect,
            search_box=self._calc_search_rect(),
            feat_box=self._alt_feat_rect, feat_search_box=self._alt_feat_search_rect,
        )
        self.lb_header.setText(
            f"[{self._ref}] 預覽橘框 {ox1 - ox0}×{oy1 - oy0} px（{self.sp_ob_w.value():.2f}×{self.sp_ob_h.value():.2f} mm）｜元件搜尋框 ±{self.sp_ob_search.value():.2f} mm"
        )

    def _apply_sel_as_orange_box(self):
        if not self._sel_rect or self._patch_bgr is None:
            self._show_err("請先在圖上拖曳一個方框，再套用為新橘框")
            return
        self._commit_orange_box()

    def _commit_orange_box(self):
        if self._mode != "alt" or not self._ref:
            return
        try:
            new_w = round(self.sp_ob_w.value(), 3)
            new_h = round(self.sp_ob_h.value(), 3)
            new_search = round(self.sp_ob_search.value(), 2)
            sync_refs = self.cb_sync_scope.currentData() or [self._ref]
            if self._orange_dragged:
                dx_px, dy_px = self._orange_center_offset_px
                bx_mm, by_mm = self._ctx_base_offset_mm
                shift_mm = (bx_mm + dx_px / self._ppm_x, by_mm + dy_px / self._ppm_y)
            else:
                shift_mm = None

            # 若使用者在此頁面已框選 PIN1／特徵點（與可選的紫虛線搜尋框），按藍色鈕一併群組旋轉適配並寫入所有選定元件！
            pin1_feature = None
            if self._alt_feat_rect is not None and self._patch_bgr is not None:
                h_p, w_p = self._patch_bgr.shape[:2]
                cx0, cy0, cx1, cy1 = self._orange_rect if self._orange_rect else (0, 0, w_p, h_p)
                cx0, cy0 = max(0, int(cx0)), max(0, int(cy0))
                cx1, cy1 = min(w_p, int(cx1)), min(h_p, int(cy1))
                fx0, fy0, fx1, fy1 = self._alt_feat_rect
                ix0, iy0 = max(cx0, int(fx0)), max(cy0, int(fy0))
                ix1, iy1 = min(cx1, int(fx1)), min(cy1, int(fy1))
                if (ix1 - ix0) >= 3 and (iy1 - iy0) >= 3:
                    f_rel = [int(ix0 - cx0), int(iy0 - cy0), int(ix1 - cx0), int(iy1 - cy0)]
                    pin1_feature = {
                        "name": self.cb_alt_feat_name.currentText().strip() or "PIN1",
                        "min_score": float(self.sp_alt_feat_thr.value()),
                        "rect": f_rel,
                        "src_shape": (max(1, cy1 - cy0), max(1, cx1 - cx0)),
                        "img": self._patch_bgr[iy0:iy1, ix0:ix1].copy(),
                    }
                    if self._alt_feat_search_rect is not None:
                        sx0, sy0, sx1, sy1 = self._alt_feat_search_rect
                        rx0 = int(max(0, min(int(sx0) - cx0, f_rel[0])))
                        ry0 = int(max(0, min(int(sy0) - cy0, f_rel[1])))
                        rx1 = int(min(cx1 - cx0, max(int(sx1) - cx0, f_rel[2])))
                        ry1 = int(min(cy1 - cy0, max(int(sy1) - cy0, f_rel[3])))
                        if (rx1 - rx0) >= 3 and (ry1 - ry0) >= 3:
                            pin1_feature["search_rect"] = [rx0, ry0, rx1, ry1]

            ok = self.main_win.update_ref_orange_box(
                self._ref, new_w, new_h, new_search,
                sync_refs=sync_refs, center_shift_mm=shift_mm,
                unit_no=self._unit_no, reopen_win=False,
                pin1_feature=pin1_feature,
                sync_center_shift=bool(self.ck_sync_center_shift.isChecked()),
                auto_snap_body=bool(self.ck_auto_snap_body.isChecked()),
            )
            if ok:
                self.lb_err.hide()
                self.hide()
                self.close()
            else:
                self._show_err("套用新橘框失敗：請確認已載入標準件與程式名稱")
        except Exception as ex:
            self._show_err(f"套用新橘框發生錯誤：{ex}")

    def _on_alt_feat_name_changed(self, text):
        self.cb_feat_name.blockSignals(True)
        self.cb_feat_name.setCurrentText(text)
        self.cb_feat_name.blockSignals(False)
        self._refresh_alt_feat_info()

    def _on_alt_feat_thr_changed(self, val):
        self.sp_feat_thr.blockSignals(True)
        self.sp_feat_thr.setValue(val)
        self.sp_feat_thr.blockSignals(False)
        self._refresh_alt_feat_info()

    def _on_feat_name_changed(self, text):
        self.cb_alt_feat_name.blockSignals(True)
        self.cb_alt_feat_name.setCurrentText(text)
        self.cb_alt_feat_name.blockSignals(False)
        self._refresh_alt_feat_info()

    def _on_feat_thr_changed(self, val):
        self.sp_alt_feat_thr.blockSignals(True)
        self.sp_alt_feat_thr.setValue(val)
        self.sp_alt_feat_thr.blockSignals(False)
        self._refresh_alt_feat_info()

    def open_for_feature(self, ref, main_patch_bgr, rot_deg=0.0):
        if getattr(self, "shape_picker_win", None) is not None and self.shape_picker_win.isVisible():
            self.shape_picker_win.close()
        self._mode = "feature"
        self._ref = ref
        self._rot_deg = float(rot_deg or 0.0)
        self._patch_bgr = main_patch_bgr.copy()
        if self.main_win.golden:
            self._ppm_x = max(float(self.main_win.golden.get("ppm_x", self._ppm_x) or 10.0), 1e-3)
            self._ppm_y = max(float(self.main_win.golden.get("ppm_y", self._ppm_y) or 10.0), 1e-3)
        self._orange_rect = None
        self._orange_center_offset_px = (0.0, 0.0)
        self._sel_rect = None
        self._alt_feat_rect = None
        self._alt_feat_search_rect = None
        self._on_alt_added_cb = None
        h, w = main_patch_bgr.shape[:2]
        self._populate_sync_scope_combo(ref)
        self._sync_spec_rule_widgets(ref)
        self._refresh_existing_alts()
        rot_s = f"{self._rot_deg:g}°"
        self.setWindowTitle(f"元件編輯 ／ PIN1 與特徵點學習（規格・代料）— {ref} ({rot_s})")
        self.lb_header.setText(f"[{ref} | 旋轉角 {rot_s}] 主料範圍（{w}×{h} px）：請框選 ① PIN1／特徵點（紅框），需要時再框選 ② PIN1 搜尋框（紫虛線）")
        self.lb_sel.setText("拖曳紅框設定 PIN1 特徵，點「② 框選 PIN1 搜尋框」可自訂 PIN1 獨立搜尋範圍；點彩虹元件鈕可開 16 宮格快速選形")
        self.gb_spec.show()
        self.gb_orange.hide()
        self.gb_alt_feat.show()
        self.row_feat_sync.show()
        self.row_alt.hide()
        self.row_feat.hide()
        self.btn_confirm.setText("確認加入特徵點 / PIN1")
        self.lb_err.hide()
        self._refresh_alt_feat_info()
        self._preview_use_bound_light = True
        self._set_drag_role("feature")
        self._refresh_preview_light_canvas()
        self.show()
        self.raise_()
        self.activateWindow()
        self._ensure_preview_fit()

    def closeEvent(self, ev):
        if getattr(self, "shape_picker_win", None) is not None and self.shape_picker_win.isVisible():
            self.shape_picker_win.close()
        super().closeEvent(ev)

    def _on_rect_selected(self, x0, y0, x1, y1):
        self._sel_rect = (x0, y0, x1, y1)
        self.lb_err.hide()
        if self._mode == "alt" and self._patch_bgr is not None:
            # 拖曳完成立刻將橘框精準對齊至所框位置與尺寸（完全保留中心位置，不再跳回舊中心！）
            self._orange_dragged = True
            h, w = self._patch_bgr.shape[:2]
            nw_mm = max(0.20, min(30.0, (x1 - x0) / self._ppm_x))
            nh_mm = max(0.20, min(30.0, (y1 - y0) / self._ppm_y))
            self._orange_center_offset_px = ((x0 + x1) / 2.0 - w / 2.0, (y0 + y1) / 2.0 - h / 2.0)
            self._orange_rect = (int(x0), int(y0), int(x1), int(y1))
            for sp, val in ((self.sp_ob_w, nw_mm), (self.sp_ob_h, nh_mm)):
                sp.blockSignals(True)
                sp.setValue(val)
                sp.blockSignals(False)
            self.canvas.load_patch(
                self._get_display_patch_bgr(), orange_box=self._orange_rect,
                search_box=self._calc_search_rect(),
                feat_box=self._alt_feat_rect, feat_search_box=self._alt_feat_search_rect,
            )
            self.lb_header.setText(
                f"[{self._ref}] 新橘框(已鎖定所框位置) {x1 - x0}×{y1 - y0} px（{nw_mm:.2f}×{nh_mm:.2f} mm）｜元件搜尋框 ±{self.sp_ob_search.value():.2f} mm"
            )
            self.lb_sel.setText(f"✓ 橘框已精準鎖定於 ({x0}, {y0}) → ({x1}, {y1})｜{x1 - x0}×{y1 - y0} px（不會跑回原中心）")
        else:
            self._alt_feat_rect = (x0, y0, x1, y1)
            self.canvas.set_feat_rect(self._alt_feat_rect)
            self.lb_sel.setText(f"已框選特徵區域：({x0}, {y0}) → ({x1}, {y1})｜尺寸 {x1 - x0} × {y1 - y0} px")
            self._refresh_alt_feat_info()

    def _on_confirm(self):
        if self._patch_bgr is None:
            return
        try:
            if self._mode == "alt":
                h_p, w_p = self._patch_bgr.shape[:2]
                if self._orange_rect:
                    cx0, cy0, cx1, cy1 = self._orange_rect
                elif self._sel_rect:
                    cx0, cy0, cx1, cy1 = self._sel_rect
                else:
                    cx0, cy0, cx1, cy1 = 0, 0, w_p, h_p
                cx0, cy0 = max(0, int(cx0)), max(0, int(cy0))
                cx1, cy1 = min(w_p, int(cx1)), min(h_p, int(cy1))
                crop = self._patch_bgr[cy0:cy1, cx0:cx1].copy()
                part_no = self.ed_partno.text().strip()
                if not part_no:
                    self.ed_partno.setFocus()
                    hint = "（若只想替主料或群組設定 PIN1，請直接按上方藍色「套用新橘框（含已框 PIN1）」按鈕）" if self._alt_feat_rect else ""
                    self._show_err(f"加入代料必須填寫「代料料號」{hint}")
                    if not hasattr(self, "_callout_tip") or self._callout_tip is None:
                        self._callout_tip = AnchoredCalloutTip(self)
                    self._callout_tip.show_pointing_to(self.ed_partno, "請先在此輸入代料料號！")
                    return

                alt_feature = None
                if self._alt_feat_rect is not None:
                    fx0, fy0, fx1, fy1 = self._alt_feat_rect
                    ix0, iy0 = max(cx0, fx0), max(cy0, fy0)
                    ix1, iy1 = min(cx1, fx1), min(cy1, fy1)
                    if (ix1 - ix0) >= 3 and (iy1 - iy0) >= 3:
                        f_rel = [int(ix0 - cx0), int(iy0 - cy0), int(ix1 - cx0), int(iy1 - cy0)]
                        alt_feature = {
                            "name": self.cb_alt_feat_name.currentText().strip() or "PIN1",
                            "min_score": float(self.sp_alt_feat_thr.value()),
                            "rect": f_rel,
                            "img": self._patch_bgr[iy0:iy1, ix0:ix1].copy(),
                        }
                        if self._alt_feat_search_rect is not None:
                            sx0, sy0, sx1, sy1 = self._alt_feat_search_rect
                            rx0 = int(max(0, min(sx0 - cx0, f_rel[0])))
                            ry0 = int(max(0, min(sy0 - cy0, f_rel[1])))
                            rx1 = int(min(cx1 - cx0, max(sx1 - cx0, f_rel[2])))
                            ry1 = int(min(cy1 - cy0, max(sy1 - cy0, f_rel[3])))
                            if (rx1 - rx0) >= 3 and (ry1 - ry0) >= 3:
                                alt_feature["search_rect"] = [rx0, ry0, rx1, ry1]

                self.main_win.ed_partno.setText(part_no)
                if self.main_win.add_alt(
                    self._ref, crop, part_no, self._src_label,
                    unit_no=self._unit_no, alt_feature=alt_feature,
                ):
                    cb = self._on_alt_added_cb
                    self._on_alt_added_cb = None
                    self.lb_err.hide()
                    self.hide()
                    self.close()
                    if callable(cb):
                        cb(part_no)
                else:
                    self._show_err("加入代料失敗：請確認公用槽根目錄與程式名稱皆已設定")
            else:
                f_rect = self._alt_feat_rect or self._sel_rect
                if not f_rect:
                    self._show_err("請先在浮動視窗中拖曳框選 ① PIN1／特徵區域（紅框）")
                    return
                h_m, w_m = self._patch_bgr.shape[:2]
                x0, y0, x1, y1 = f_rect
                x0, y0 = max(0, int(x0)), max(0, int(y0))
                x1, y1 = min(w_m, int(x1)), min(h_m, int(y1))
                if (x1 - x0) < 3 or (y1 - y0) < 3:
                    self._show_err("框選的 PIN1／特徵區域過小（至少 3×3 px），請重新拖曳紅框")
                    return
                crop = self._patch_bgr[y0:y1, x0:x1].copy()
                name = self.cb_alt_feat_name.currentText().strip() or "PIN1"
                thr = self.sp_alt_feat_thr.value()
                s_rect = None
                if self._alt_feat_search_rect is not None:
                    sx0, sy0, sx1, sy1 = self._alt_feat_search_rect
                    rx0 = int(max(0, min(sx0, x0)))
                    ry0 = int(max(0, min(sy0, y0)))
                    rx1 = int(min(w_m, max(sx1, x1)))
                    ry1 = int(min(h_m, max(sy1, y1)))
                    if (rx1 - rx0) >= 3 and (ry1 - ry0) >= 3:
                        s_rect = (rx0, ry0, rx1, ry1)
                sync_refs = self.cb_feat_sync_scope.currentData() or [self._ref]
                if len(sync_refs) > 1:
                    ok = self.main_win.add_ref_feature_group(
                        self._ref, name, (x0, y0, x1, y1), crop, thr,
                        search_rect=s_rect, sync_refs=sync_refs,
                        src_shape=(h_m, w_m), replace_same_name=True,
                    )
                else:
                    ok = self.main_win.add_ref_feature(
                        self._ref, name, (x0, y0, x1, y1), crop, thr,
                        search_rect=s_rect,
                    )
                if ok:
                    self.lb_err.hide()
                    self.hide()
                    self.close()
                else:
                    self._show_err("加入特徵點失敗：請確認公用槽根目錄與程式名稱皆已設定")
        except Exception as ex:
            self._show_err(f"儲存失敗：{ex}")


class UnitSkipSelectorWindow(QWidget):
    """比對前視覺化選擇「哪些 Board (Unit) 不比 (X-out)」的浮動視窗。"""

    def __init__(self, main_win):
        super().__init__(main_win, Qt.Window)
        self.main_win = main_win
        self.setWindowTitle("選擇不比對的 Board (Unit / X-out)")
        self.setAttribute(Qt.WA_QuitOnClose, False)
        self.resize(560, 420)
        self.setMinimumSize(420, 320)
        self.setStyleSheet(GOOGLE_LIGHT_QSS)

        self._btns = {}
        self._skip_set = set()

        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(8)

        self.lb_title = QLabel("點擊下方片號切換「比對（綠）」與「不比／X-out（紅）」")
        self.lb_title.setObjectName("SectionTitle")
        self.lb_title.setWordWrap(True)
        lay.addWidget(self.lb_title)

        self.sc = QScrollArea()
        self.sc.setWidgetResizable(True)
        self.grid_host = QWidget()
        self.grid_lay = QGridLayout(self.grid_host)
        self.grid_lay.setSpacing(6)
        self.sc.setWidget(self.grid_host)
        lay.addWidget(self.sc, 1)

        self.lb_summary = QLabel("目前不比片號：無（全部比對）")
        self.lb_summary.setObjectName("MutedLabel")
        self.lb_summary.setWordWrap(True)
        lay.addWidget(self.lb_summary)

        hb = QHBoxLayout()
        b_all = QPushButton("全部比對（清空不比）")
        b_all.clicked.connect(self._clear_all)
        hb.addWidget(b_all)
        b_inv = QPushButton("反選")
        b_inv.clicked.connect(self._invert_all)
        hb.addWidget(b_inv)
        hb.addStretch(1)
        b_ok = QPushButton("確認套用並關閉")
        b_ok.setObjectName("PrimaryBtn")
        b_ok.clicked.connect(self._apply_and_close)
        hb.addWidget(b_ok)
        b_c = QPushButton("取消")
        b_c.clicked.connect(self.close)
        hb.addWidget(b_c)
        lay.addLayout(hb)

    def _style_btn(self, btn, skipped):
        if skipped:
            btn.setStyleSheet(
                "background-color: #fce8e6; color: #c5221f; border: 1.5px solid #d93025; "
                "border-radius: 6px; font-weight: bold; padding: 6px;"
            )
            btn.setText(f"#{btn.property('unit_no')}\n不比")
        else:
            btn.setStyleSheet(
                "background-color: #e6f4ea; color: #137333; border: 1.5px solid #34a853; "
                "border-radius: 6px; font-weight: bold; padding: 6px;"
            )
            btn.setText(f"#{btn.property('unit_no')}\n比對")

    def _refresh_summary(self):
        if not self._skip_set:
            self.lb_summary.setText(f"目前不比片號：無（全部 {len(self._btns)} 片皆比對）")
        else:
            s_list = ", ".join(str(x) for x in sorted(self._skip_set))
            self.lb_summary.setText(
                f"本次比對 {len(self._btns) - len(self._skip_set)}/{len(self._btns)} 片｜不比片號 ({len(self._skip_set)} 片)：{s_list}"
            )

    def _toggle_unit(self, unit_no):
        if unit_no in self._skip_set:
            self._skip_set.remove(unit_no)
        else:
            self._skip_set.add(unit_no)
        if unit_no in self._btns:
            self._style_btn(self._btns[unit_no], unit_no in self._skip_set)
        self._refresh_summary()

    def _clear_all(self):
        self._skip_set.clear()
        for u, b in self._btns.items():
            self._style_btn(b, False)
        self._refresh_summary()

    def _invert_all(self):
        all_u = set(self._btns.keys())
        self._skip_set = all_u - self._skip_set
        for u, b in self._btns.items():
            self._style_btn(b, u in self._skip_set)
        self._refresh_summary()

    def _apply_and_close(self):
        self.main_win.set_skip_units(sorted(self._skip_set))
        self.hide()
        self.close()

    def open_selector(self, rows, cols, numbering, current_skip, block_cols=None):
        while self.grid_lay.count():
            item = self.grid_lay.takeAt(0)
            if item.widget() is not None:
                item.widget().deleteLater()
        self._btns = {}
        self._skip_set = set(int(x) for x in (current_skip or []))
        bcols = normalize_block_cols(cols, len(block_cols) if block_cols else 1, block_cols)
        cols = sum(bcols)
        if not numbering:
            numbering = {(r, c): r * cols + c + 1 for r in range(rows) for c in range(cols)}

        use_block_hdr = len(bcols) > 1
        col_to_block = [b for b, cnt in enumerate(bcols) for _ in range(cnt)]
        if use_block_hdr:
            col_cursor = 0
            for b, cnt in enumerate(bcols):
                g_start = col_cursor + b
                hdr = QLabel(f"Block {b + 1}（{cnt} 欄）")
                hdr.setAlignment(Qt.AlignCenter)
                hdr.setFixedHeight(28)
                hdr.setStyleSheet(
                    "background-color: #e8f0fe; color: #174ea6; border: 1px solid #aecbfa; "
                    "border-radius: 4px; padding: 2px 6px; font-weight: bold;"
                )
                self.grid_lay.addWidget(hdr, 0, g_start, 1, cnt)
                if b < len(bcols) - 1:
                    sep = QFrame()
                    sep.setFixedWidth(10)
                    self.grid_lay.addWidget(sep, 0, g_start + cnt, rows + 1, 1)
                col_cursor += cnt
            self.grid_lay.setRowStretch(rows + 1, 1)

        for (r, c), u_no in sorted(numbering.items()):
            b = QPushButton()
            b.setProperty("unit_no", u_no)
            b.setMinimumSize(62, 46)
            self._style_btn(b, u_no in self._skip_set)
            b.clicked.connect(lambda _=False, u=u_no: self._toggle_unit(u))
            gr = (r + 1) if use_block_hdr else r
            gc = (c + col_to_block[c]) if (use_block_hdr and c < len(col_to_block)) else c
            self.grid_lay.addWidget(b, gr, gc)
            self._btns[u_no] = b
        b_desc = ("｜各 Block：" + "+".join(str(x) for x in bcols) + " 欄") if use_block_hdr else ""
        self.lb_title.setText(f"拼板 {rows} × {cols}{b_desc}（共 {len(self._btns)} 片）：點擊片號切換「比對（綠）」與「不比／X-out（紅）」")
        self._refresh_summary()
        self.show()
        self.raise_()
        self.activateWindow()


class ComponentLibraryFloatingWindow(QWidget):
    """非模態浮動視窗：跨程式元件庫（掃描公用槽內其他程式的相同品名影像／橘框／PIN1，自動旋轉縮放匯入）。"""

    def __init__(self, main_win):
        super().__init__(main_win, Qt.Window)
        self.main_win = main_win
        self.setWindowTitle("元件庫（跨程式抓取相同品名影像）")
        self.resize(840, 640)
        self.setMinimumSize(720, 520)
        self.setStyleSheet(GOOGLE_LIGHT_QSS)

        self._target_ref = ""
        self._target_spec = ""
        self._target_rot = 0.0
        self._all_entries = []
        self._filtered_entries = []
        self._cur_entry = None
        self._cur_assets = None

        v = QVBoxLayout(self)
        v.setContentsMargins(14, 14, 14, 14)
        v.setSpacing(8)

        self.lb_title = QLabel("跨程式元件庫：從公用槽其他程式抓取完全相同品名的主料／代料與 PIN1")
        self.lb_title.setStyleSheet("font-weight:700;font-size:14px;color:#1a73e8;")
        v.addWidget(self.lb_title)

        self.lb_target = QLabel("目標位號：—")
        self.lb_target.setStyleSheet(
            "background:#f8f9fa;border:1px solid #dadce0;border-radius:6px;"
            "padding:6px 10px;color:#202124;font-weight:600;"
        )
        self.lb_target.setWordWrap(True)
        v.addWidget(self.lb_target)

        hf = QHBoxLayout()
        self.chk_exact_spec = QCheckBox("只顯示完全相同品名")
        self.chk_exact_spec.setChecked(True)
        self.chk_exact_spec.toggled.connect(self._apply_filter)
        hf.addWidget(self.chk_exact_spec)

        self.ed_kw = QLineEdit()
        self.ed_kw.setPlaceholderText("關鍵字篩選（程式名稱 / 品名 Spec / 位號）...")
        self.ed_kw.textChanged.connect(self._apply_filter)
        hf.addWidget(self.ed_kw, 1)

        self.btn_rescan = QPushButton("重新掃描元件庫")
        self.btn_rescan.clicked.connect(lambda: self.rescan_library())
        hf.addWidget(self.btn_rescan)
        v.addLayout(hf)

        self.tb_lib = QTableWidget(0, 6)
        self.tb_lib.setHorizontalHeaderLabels(["來源程式", "來源位號(角度)", "品名 (Spec)", "處理狀態", "橘框 (mm)", "同品名數"])
        self.tb_lib.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.tb_lib.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        self.tb_lib.setColumnWidth(1, 118)
        self.tb_lib.setColumnWidth(3, 76)
        self.tb_lib.setColumnWidth(4, 92)
        self.tb_lib.setColumnWidth(5, 68)
        self.tb_lib.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.tb_lib.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.tb_lib.setSelectionMode(QAbstractItemView.SingleSelection)
        self.tb_lib.cellClicked.connect(self._on_row_selected)
        v.addWidget(self.tb_lib, 1)

        gb_prev = QGroupBox("來源影像預覽（可單選或多選要抓取的影像；未點選則預設抓取全部顯示影像）")
        vp = QVBoxLayout(gb_prev)
        vp.setSpacing(6)
        self.lb_asset_info = QLabel("請點選上方元件庫列以預覽來源程式的主料／代料與 PIN1 特徵")
        self.lb_asset_info.setObjectName("MutedLabel")
        self.lb_asset_info.setWordWrap(True)
        vp.addWidget(self.lb_asset_info)

        self.lst_preview = QListWidget()
        self.lst_preview.setViewMode(QListWidget.IconMode)
        self.lst_preview.setIconSize(QSize(88, 72))
        self.lst_preview.setGridSize(QSize(112, 118))
        self.lst_preview.setFixedHeight(136)
        self.lst_preview.setResizeMode(QListWidget.Adjust)
        self.lst_preview.setSelectionMode(QAbstractItemView.ExtendedSelection)
        vp.addWidget(self.lst_preview)
        v.addWidget(gb_prev)

        hs = QHBoxLayout()
        hs.addWidget(QLabel("套用範圍（含自動旋轉角換算）"))
        self.cb_sync_scope = QComboBox()
        self.cb_sync_scope.setMinimumWidth(260)
        hs.addWidget(self.cb_sync_scope, 1)
        v.addLayout(hs)

        hb = QHBoxLayout()
        self.btn_import_alt = QPushButton("抓取影像加入代料（自動旋轉縮放）")
        self.btn_import_alt.setObjectName("PrimaryBtn")
        self.btn_import_alt.clicked.connect(lambda: self._do_import("alt"))
        hb.addWidget(self.btn_import_alt)

        self.btn_import_main = QPushButton("抓取影像覆蓋主料＋套用橘框與 PIN1")
        self.btn_import_main.setObjectName("SuccessBtn")
        self.btn_import_main.clicked.connect(lambda: self._do_import("main_and_pin1"))
        hb.addWidget(self.btn_import_main)
        v.addLayout(hb)

        hb2 = QHBoxLayout()
        self.btn_batch_all = QPushButton("一鍵套用他程式同品名至「全部未處理元件」")
        self.btn_batch_all.clicked.connect(self._do_batch_all)
        hb2.addWidget(self.btn_batch_all, 1)

        b_close = QPushButton("關閉視窗")
        b_close.clicked.connect(self.hide)
        hb2.addWidget(b_close)
        v.addLayout(hb2)

        self.lb_status = QLabel("")
        self.lb_status.setObjectName("MutedLabel")
        self.lb_status.setWordWrap(True)
        v.addWidget(self.lb_status)

    def _populate_sync_scope(self, ref):
        self.cb_sync_scope.clear()
        opts = self.main_win._ref_sync_groups(ref) if ref else []
        best_idx = 0
        for idx, (label, refs, tip) in enumerate(opts):
            self.cb_sync_scope.addItem(label, refs)
            self.cb_sync_scope.setItemData(idx, tip, Qt.ToolTipRole)
            if idx == 1 and "完全相同品名" in label:
                best_idx = idx
        if self.cb_sync_scope.count() > 0:
            self.cb_sync_scope.setCurrentIndex(best_idx)

    def open_for_ref(self, ref=""):
        self._target_ref = str(ref or "").strip()
        self._target_spec = self.main_win._ref_spec_text(self._target_ref) if self._target_ref else ""
        row_map = {r.get("ref", ""): r for r in (self.main_win.recipe.get("coords", {}).get("rows") or [])}
        self._target_rot = float(row_map.get(self._target_ref, {}).get("rot", 0.0) or 0.0)
        if self._target_ref:
            sp_txt = self._target_spec or "（無 SMD 品名，建議取消「只顯示完全相同品名」後以關鍵字搜尋）"
            self.lb_target.setText(f"目標位號：{self._target_ref}（CAD 旋轉角 {self._target_rot:g}°）｜品名：{sp_txt}")
        else:
            self.lb_target.setText("目前未選取單一位號（可直接點擊下方「一鍵套用全部未處理元件」，或先於標準件表選取位號）")
        self.chk_exact_spec.blockSignals(True)
        self.chk_exact_spec.setChecked(bool(self._target_spec))
        self.chk_exact_spec.blockSignals(False)
        self.ed_kw.clear()
        self._populate_sync_scope(self._target_ref)
        self.rescan_library()
        self.show()
        self.raise_()
        self.activateWindow()

    def rescan_library(self):
        root_dir = self.main_win.ed_root.text().strip()
        cur_prog = self.main_win.bd()
        self._cur_entry = None
        self._cur_assets = None
        self.lst_preview.clear()
        self._all_entries = scan_component_library_index(root_dir, exclude_program=cur_prog)
        self._apply_filter()

    def _apply_filter(self):
        exact_only = self.chk_exact_spec.isChecked() and bool(self._target_spec)
        kw = self.ed_kw.text().strip().lower()
        rows = []
        for ent in self._all_entries:
            if exact_only and ent["spec"] != self._target_spec:
                continue
            if kw:
                hay = f"{ent['program']} {ent['ref']} {ent['spec']} {ent.get('pkg', '')}".lower()
                if kw not in hay:
                    continue
            rows.append(ent)
        self._filtered_entries = rows
        self._cur_entry = None
        self._cur_assets = None
        self.lst_preview.clear()

        self.tb_lib.setUpdatesEnabled(False)
        try:
            self.tb_lib.setRowCount(len(rows))
            for r, ent in enumerate(rows):
                self.tb_lib.setItem(r, 0, QTableWidgetItem(ent["program"]))
                self.tb_lib.setItem(r, 1, QTableWidgetItem(f"{ent['ref']} ({ent['rot']:g}°)"))
                self.tb_lib.setItem(r, 2, QTableWidgetItem(ent["spec"]))
                it_st = QTableWidgetItem("✓ 已處理" if ent["processed"] else "未標記")
                if ent["processed"]:
                    it_st.setForeground(QBrush(QColor("#137333")))
                else:
                    it_st.setForeground(QBrush(QColor("#5f6368")))
                self.tb_lib.setItem(r, 3, it_st)
                self.tb_lib.setItem(r, 4, QTableWidgetItem(f"{ent['crop_w_mm']:.2f}×{ent['crop_h_mm']:.2f}"))
                self.tb_lib.setItem(r, 5, QTableWidgetItem(str(ent.get("same_spec_count", 1))))
        finally:
            self.tb_lib.setUpdatesEnabled(True)

        if rows:
            self.lb_status.setText(f"共找到 {len(rows)} 筆跨程式元件庫紀錄（已排除本程式）；點選任一列即可預覽影像。")
            self.tb_lib.selectRow(0)
            self._on_row_selected(0, 0)
        else:
            if exact_only:
                self.lb_status.setText(f"其他程式中尚無完全相同品名「{self._target_spec}」（可取消勾選「只顯示完全相同品名」搜尋相近品名）。")
            else:
                self.lb_status.setText("目前公用槽的其他程式中尚無可抓取的標準件元件。")
            self.lb_asset_info.setText("尚無符合條件的元件庫紀錄")

    def _on_row_selected(self, row, _col):
        if row < 0 or row >= len(self._filtered_entries):
            return
        ent = self._filtered_entries[row]
        self._cur_entry = ent
        assets = load_component_library_ref_assets(ent["gdir"], ent["ref"])
        self._cur_assets = assets
        self.lst_preview.clear()
        imgs = assets.get("imgs") or []
        labels = assets.get("labels") or []
        for idx, im in enumerate(imgs):
            lbl = labels[idx] if idx < len(labels) else f"圖#{idx + 1}"
            h, w = im.shape[:2]
            it = QListWidgetItem(QIcon(np2pix(im).scaled(88, 88, Qt.KeepAspectRatio)), f"{lbl}\n{w}×{h}px")
            it.setData(Qt.UserRole, idx)
            self.lst_preview.addItem(it)
        fc = len(assets.get("features") or [])
        delta_deg = (self._target_rot - float(ent["rot"])) % 360.0
        rot_note = f"｜將自動旋轉適配 Δθ={delta_deg:g}°" if (self._target_ref and abs(delta_deg) > 0.5) else ""
        self.lb_asset_info.setText(
            f"來源：{ent['program']} / {ent['ref']}（{ent['rot']:g}°）｜影像 {len(imgs)} 張｜PIN1 特徵 {fc} 個"
            f"｜橘框 {ent['crop_w_mm']:.2f}×{ent['crop_h_mm']:.2f} mm{rot_note}"
        )

    def _selected_img_indices(self):
        sel = [it.data(Qt.UserRole) for it in self.lst_preview.selectedItems()]
        if sel:
            return sorted(int(i) for i in sel)
        return None

    def _do_import(self, mode):
        if not self._target_ref:
            self.lb_status.setText("⚠ 請先在標準件表格中選取目標位號，或使用下方「一鍵套用全部未處理元件」。")
            return
        if not self._cur_entry:
            self.lb_status.setText("⚠ 請先點選上方要抓取的元件庫紀錄。")
            return
        sync_refs = self.cb_sync_scope.currentData() or [self._target_ref]
        cnt = self.main_win.import_from_component_library(
            self._target_ref,
            self._cur_entry,
            mode=mode,
            img_indices=self._selected_img_indices(),
            sync_refs=sync_refs,
            assets=self._cur_assets,
        )
        if cnt > 0:
            act = "加入代料" if mode == "alt" else "覆蓋主料＋套用橘框與 PIN1"
            self.lb_status.setText(f"✓ 已從 {self._cur_entry['program']} / {self._cur_entry['ref']} {act}至 {cnt} 顆元件並標記已處理。")
        else:
            self.lb_status.setText("⚠ 匯入未完成（來源可能無有效影像或目標標準件尚未建立）。")

    def _do_batch_all(self):
        applied, skipped = self.main_win.batch_apply_component_library_to_unprocessed()
        if applied > 0:
            self.lb_status.setText(f"✓ 一鍵套用完成：已從元件庫自動處理 {applied} 顆未處理元件（另有 {skipped} 顆他程式無同品名紀錄）。")
        else:
            self.lb_status.setText(f"目前沒有可從他程式自動配對同品名的未處理元件（剩餘未配對 {skipped} 顆）。")


# ======================================================================
#  主視窗 v4.0：極簡雙大按鈕（「比對」／「程式建立」）
# ======================================================================

class Main(QMainWindow):
    def __init__(self, builder_mode=False, host_compare=None):
        super().__init__(None)
        self.builder_mode = bool(builder_mode)
        self.host_compare = host_compare
        self.builder_win = None
        if self.builder_mode:
            self.setWindowTitle("程式維護（獨立浮動視窗・可邊掃邊建）  " + APP_BUILD)
            self.setWindowFlag(Qt.Window, True)
        else:
            self.setWindowTitle("首顆自動比對系統  " + APP_BUILD)
            self.setWindowFlag(Qt.WindowMaximizeButtonHint, False)

        app = QApplication.instance()
        if app is not None:
            apply_google_light_theme(app)

        self.options = load_program_options()
        self.machine_models = list(self.options["machine_models"])
        self.processes = list(self.options["processes"])
        self.process_types = list(self.options["process_types"])
        self.all_programs = []
        self.loaded_program_name = ""

        self.recipe = default_recipe()
        self.img = None
        self.img_path = ""
        self._img_loaded_from = ""
        self.geo = None
        self.numbering = {}
        self.grid = None
        self.box = None
        self._block_cols = normalize_block_cols(self.recipe["panel"]["cols"], self.recipe["panel"]["blocks"], self.recipe["panel"].get("block_cols"))
        self._syncing_block_cols = False
        self._block_col_spins = []
        self._fb_block_col_spins = []

        self.measures = []
        self._active_measure_row = -1
        self.ppm_x = None
        self.ppm_y = None
        self.ppm_is_preview = False

        self.teach_unit_rect = None
        self._teach_preview_rect = None
        self.teach_anchors = []
        self.teach_fit_result = None

        self.align_tpls = {"panel": [None], "unit": [None]}
        self.align_cur_idx = {"panel": 0, "unit": 0}
        self.unit_align_offsets = {}
        self._syncing_geo_unit = False
        self._picking_blocks = False

        self.smd_bom = None
        self.fb_rows = []
        self.fb_corners = []
        self.fb_transform = None
        self.fb_target_names = set()
        self.fb_target_items = []
        self._active_fb_corner_idx = -1

        self.golden = None
        self.sec_light_images = []
        self.onnx_model_path = OFFLINE_ONNX_ENGINE.discover_default_onnx()
        self.results = []
        self.audit_events = []
        self.ng_headers = []
        self.ng_rows = []
        self.machine = socket.gethostname()

        # 建立浮動選項維護視窗 & 浮動代料／特徵點框選視窗 & 元件庫視窗
        self.options_win = OptionsFloatingWindow(self)
        self.lb_opt_path = self.options_win.lb_opt_path
        self.lst_opt_model = self.options_win.lst_opt_model
        self.ed_opt_model = self.options_win.ed_opt_model
        self.lst_opt_proc = self.options_win.lst_opt_proc
        self.ed_opt_proc = self.options_win.ed_opt_proc
        self.lst_opt_type = self.options_win.lst_opt_type
        self.ed_opt_type = self.options_win.ed_opt_type
        self.crop_win = PatchCropFloatingWindow(self)
        self.sp_spec_max_off = self.crop_win.sp_spec_max_off
        self.sp_spec_feat_min = self.crop_win.sp_spec_feat_min
        self.lb_spec_rule_key = self.crop_win.lb_spec_rule_key
        self.btn_apply_spec_rule = self.crop_win.btn_apply_spec_rule
        self.skip_win = UnitSkipSelectorWindow(self)
        self.comp_lib_win = ComponentLibraryFloatingWindow(self)
        self.callout_tip = AnchoredCalloutTip(self)
        self._map_located_idx = -1
        self._map_adj_mode = False
        self._unit_comp_overrides = {}
        self._refilter_pending = False
        self._refilter_reason = ""

        self._build_ui()
        self.setStyleSheet(GOOGLE_LIGHT_QSS)
        self._lock_window_size()
        self.setAcceptDrops(True)

        init_root = (self.host_compare.root() if (self.builder_mode and self.host_compare is not None) else "") or self.options.get("last_root", "")
        if init_root and os.path.isdir(init_root):
            self.ed_root.set_path_silently(init_root)
            self.refresh_bd(silent=True)
            # 啟動 .exe 時只記住公用槽根目錄，不自動帶入／載入任何程式（維持空白，由操作員搜尋後手動點開啟程式）
            self._populate_program_combo(list(self.all_programs), keep_text=None)
        else:
            self._sync_option_widgets()
        self._rebuild_align_mark_table("panel")
        self._rebuild_align_mark_table("unit")
        if self.builder_mode:
            self.stack.setCurrentIndex(1)
            self._sync_compare_lock_ui()
        else:
            self.switch_mode("compare")
        self._update_review_action_buttons()

    def _lock_window_size(self):
        w, h = (1400, 840) if self.builder_mode else (1480, 870)
        screen = QApplication.primaryScreen()
        if screen is not None:
            avail = screen.availableGeometry()
            if avail.width() >= 1200 and avail.height() >= 700:
                w = min(w, avail.width() - 24)
                h = min(h, avail.height() - 40)
        if self.builder_mode:
            self.setMinimumSize(min(1120, w), min(680, h))
            self.resize(w, h)
        else:
            self.setFixedSize(w, h)

    # ---------- 主介面建置（主視窗全比對介面；「程式建立」移至開啟程式右側以獨立浮動視窗開啟） ----------
    def _build_ui(self):
        root_widget = QWidget()
        self.setCentralWidget(root_widget)
        main_lay = QVBoxLayout(root_widget)
        main_lay.setContentsMargins(0, 0, 0, 0)
        main_lay.setSpacing(0)

        main_lay.addWidget(self._build_header_bar())
        self.banner = InlineBanner()
        main_lay.addWidget(self.banner)

        # 相容保留（不再於畫面呈現兩顆大切換鈕，主畫面直接全區顯示比對 UI）
        self.btn_mode_compare = QPushButton("比對")
        self.btn_mode_create = QPushButton("程式維護")
        self.btn_mode_compare.hide()
        self.btn_mode_create.hide()

        self.stack = QStackedWidget()
        self.stack.addWidget(self._build_compare_page())     # index 0: 比對主畫面
        self.stack.addWidget(self._build_program_page())     # index 1: 程式維護（於獨立浮動視窗開啟）
        main_lay.addWidget(self.stack, 1)

    def _build_header_bar(self):
        hdr = QFrame()
        hdr.setObjectName("HeaderBar")
        hdr.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        vl = QVBoxLayout(hdr)
        vl.setContentsMargins(12, 6, 12, 6)
        vl.setSpacing(5)

        # 第一列：公用槽根目錄 + 機台 + 全部程式 / 開啟程式 / 程式維護 / 維護選項（程式維護模式顯示鎖定狀態）
        r1 = QHBoxLayout()
        r1.setSpacing(6)
        title = QLabel("程式維護（浮動）" if self.builder_mode else "首顆自動比對系統")
        title.setObjectName("TitleBadge")
        r1.addWidget(title)
        r1.addSpacing(4)
        r1.addWidget(QLabel("公用槽根目錄"))
        self.ed_root = DropLine(r"拖入或貼上 \\NAS\AOI_Golden 或本機資料夾（自動載入）", expect="dir")
        self.ed_root.setMinimumWidth(200)
        self.ed_root.dropped.connect(lambda _p: self.refresh_bd())
        self.ed_root.returnPressed.connect(self.refresh_bd)
        r1.addWidget(self.ed_root, 1)
        b_pick = QPushButton("瀏覽")
        b_pick.clicked.connect(self.pick_root)
        r1.addWidget(b_pick)
        b_ref = QPushButton("重新整理")
        b_ref.clicked.connect(self.refresh_bd)
        r1.addWidget(b_ref)
        r1.addSpacing(4)
        r1.addWidget(QLabel("機台"))
        self.ed_machine = QLineEdit(self.machine)
        self.ed_machine.setFixedWidth(112)
        self.ed_machine.editingFinished.connect(self._on_machine_changed)
        r1.addWidget(self.ed_machine)
        r1.addSpacing(6)

        b_plist = QPushButton("▾ 全部程式")
        b_plist.setToolTip("重新整理並展開目前符合條件的程式下拉清單")
        b_plist.clicked.connect(self.open_program_dropdown)
        r1.addWidget(b_plist)

        b_open = QPushButton("開啟程式")
        b_open.setObjectName("PrimaryBtn")
        b_open.clicked.connect(self.load_recipe)
        r1.addWidget(b_open)

        if not self.builder_mode:
            self.btn_open_builder = QPushButton("程式維護")
            self.btn_open_builder.setToolTip("開啟獨立浮動「程式維護」視窗（可邊掃檢邊建立／編輯其他程式；主視窗掃檢中之程式將自動鎖定禁止叫出）")
            self.btn_open_builder.clicked.connect(self.open_program_builder_floating)
            r1.addWidget(self.btn_open_builder)
            self.lb_builder_lock = None
        else:
            self.btn_open_builder = None
            self.lb_builder_lock = QLabel("✓ 可建立／編輯任意程式")
            self.lb_builder_lock.setStyleSheet(
                "background:#e6f4ea; color:#137333; border:1px solid #a8dab5; "
                "border-radius:6px; padding:3px 8px; font-weight:700; font-size:12px;"
            )
            r1.addWidget(self.lb_builder_lock)

        b_opt = QPushButton("維護選項")
        b_opt.setToolTip("開啟浮動視窗維護製程與製程種類清單")
        b_opt.clicked.connect(self.open_options_floating)
        r1.addWidget(b_opt)
        vl.addLayout(r1)

        # 第二列：依 Device / BD / 機型 / 製程 / 製程種類 五段搜尋 + 清除篩選 + 程式名稱下拉（移至清除篩選右側）
        r_find = QHBoxLayout()
        r_find.setSpacing(5)
        r_find.addWidget(QLabel("Device"))
        self.ed_find_device = QLineEdit()
        self.ed_find_device.setFixedWidth(122)
        self.ed_find_device.setPlaceholderText("Device（例：6-33）")
        self.ed_find_device.textChanged.connect(lambda _t: self._apply_program_segment_filter(auto_select=True))
        self.ed_find_device.returnPressed.connect(self.load_recipe)
        r_find.addWidget(self.ed_find_device)

        r_find.addWidget(QLabel("- BD"))
        self.ed_find_bd = QLineEdit()
        self.ed_find_bd.setFixedWidth(78)
        self.ed_find_bd.setPlaceholderText("BD（選填）")
        self.ed_find_bd.textChanged.connect(lambda _t: self._apply_program_segment_filter(auto_select=True))
        self.ed_find_bd.returnPressed.connect(self.load_recipe)
        r_find.addWidget(self.ed_find_bd)

        r_find.addWidget(QLabel("- 機型"))
        self.cb_find_model = QComboBox()
        self.cb_find_model.setFixedWidth(76)
        self.cb_find_model.addItem("全部", "")
        for m in self.machine_models:
            self.cb_find_model.addItem(m, m)
        self.cb_find_model.currentIndexChanged.connect(lambda _i: self._apply_program_segment_filter(auto_select=True))
        r_find.addWidget(self.cb_find_model)

        r_find.addWidget(QLabel("- 製程"))
        self.cb_find_proc = QComboBox()
        self.cb_find_proc.setFixedWidth(76)
        self.cb_find_proc.addItem("全部", "")
        for p in self.processes:
            self.cb_find_proc.addItem(p, p)
        self.cb_find_proc.currentIndexChanged.connect(lambda _i: self._apply_program_segment_filter(auto_select=True))
        r_find.addWidget(self.cb_find_proc)

        r_find.addWidget(QLabel("- 製程種類"))
        self.cb_find_type = QComboBox()
        self.cb_find_type.setFixedWidth(86)
        self.cb_find_type.addItem("全部", "")
        for t in self.process_types:
            self.cb_find_type.addItem(t, t)
        self.cb_find_type.currentIndexChanged.connect(lambda _i: self._apply_program_segment_filter(auto_select=True))
        r_find.addWidget(self.cb_find_type)

        self.btn_clear_prog_filter = QPushButton("清除篩選")
        self.btn_clear_prog_filter.setToolTip("重設 Device / BD / 機型 / 製程 / 製程種類 搜尋條件並顯示全部程式")
        self.btn_clear_prog_filter.clicked.connect(self._clear_program_segment_filter)
        r_find.addWidget(self.btn_clear_prog_filter)

        r_find.addSpacing(8)
        self.lb_prog_cnt = QLabel("程式名稱（0 支）")
        r_find.addWidget(self.lb_prog_cnt)
        self.cb_program = QComboBox()
        self.cb_program.setEditable(True)
        self.cb_program.setInsertPolicy(QComboBox.NoInsert)
        self.cb_program.setCompleter(None)  # 停用 Qt 預設前綴補全，改由五段條件＋模糊搜尋上提排序
        self.cb_program.setMaxVisibleItems(18)
        self.cb_program.setMinimumWidth(260)
        self.cb_program.lineEdit().setPlaceholderText("由左側五段條件篩選，或直接輸入關鍵字搜尋")
        self.cb_program.lineEdit().textEdited.connect(self._on_program_fuzzy_edited)
        self.cb_program.lineEdit().returnPressed.connect(self.load_recipe)
        r_find.addWidget(self.cb_program, 1)
        vl.addLayout(r_find)
        return hdr

    # ---------- 獨立浮動「程式建立」視窗 ＆ 當下掃檢程式鎖定機制 ----------
    @staticmethod
    def _clean_program_label(raw_text):
        s = str(raw_text or "").strip()
        if s.startswith("🔒"):
            s = s.lstrip("🔒").strip()
        if s.endswith("（掃檢中鎖定）"):
            s = s[:-len("（掃檢中鎖定）")].strip()
        return s

    def active_compare_program(self):
        """回傳主比對視窗目前載入／掃檢中之程式名稱（供獨立浮動「程式建立」視窗鎖定防誤開與防覆寫）。"""
        if self.builder_mode:
            return ""
        if self.loaded_program_name:
            return self.loaded_program_name
        if self.golden is not None or getattr(self, "_compare_running", False) or bool(self.results):
            return self.bd()
        return ""

    def _locked_compare_program(self):
        if self.builder_mode and self.host_compare is not None:
            return self.host_compare.active_compare_program()
        return ""

    def _is_program_locked(self, prog_name):
        locked = self._locked_compare_program()
        clean = self._clean_program_label(prog_name)
        return bool(locked and clean and clean == locked)

    def _populate_program_combo(self, items, keep_text=None):
        """填入程式名稱下拉選單；在浮動「程式建立」視窗內，將主視窗掃檢中的程式標示為 🔒 並停用選取。"""
        locked = self._locked_compare_program()
        self.cb_program.blockSignals(True)
        self.cb_program.clear()
        model = self.cb_program.model()
        for idx, p in enumerate(items):
            if locked and p == locked:
                self.cb_program.addItem(f"🔒 {p}（掃檢中鎖定）", p)
                if model is not None and hasattr(model, "item"):
                    mit = model.item(idx)
                    if mit is not None:
                        mit.setFlags(mit.flags() & ~Qt.ItemIsEnabled & ~Qt.ItemIsSelectable)
                        mit.setForeground(QBrush(QColor("#c5221f")))
            else:
                self.cb_program.addItem(p, p)
        if keep_text is not None:
            self.cb_program.setEditText(keep_text)
        else:
            self.cb_program.setCurrentIndex(-1)
            self.cb_program.setEditText("")
        self.cb_program.blockSignals(False)

    def _sync_compare_lock_ui(self):
        if not self.builder_mode:
            if self.builder_win is not None:
                self.builder_win._sync_compare_lock_ui()
            return
        locked = self._locked_compare_program()
        if self.lb_builder_lock is not None:
            if locked:
                self.lb_builder_lock.setText(f"🔒 主視窗掃檢鎖定：{locked}（禁止叫出／覆寫）")
                self.lb_builder_lock.setStyleSheet(
                    "background:#fce8e6; color:#c5221f; border:1px solid #f28b82; "
                    "border-radius:6px; padding:3px 9px; font-weight:700; font-size:12px;"
                )
            else:
                self.lb_builder_lock.setText("✓ 可建立／編輯任意程式")
                self.lb_builder_lock.setStyleSheet(
                    "background:#e6f4ea; color:#137333; border:1px solid #a8dab5; "
                    "border-radius:6px; padding:3px 9px; font-weight:700; font-size:12px;"
                )
        cur_txt = self.cb_program.currentText().strip()
        self._apply_program_segment_filter(auto_select=False, keep_text=cur_txt if cur_txt else None)
        if locked and (self.loaded_program_name == locked or self.bd() == locked):
            self.notify("warn", f"🔒 主比對視窗現正掃檢「{locked}」，該程式已鎖定禁止覆寫，請改存其他名稱或切換其他程式！")

    def open_program_builder_floating(self):
        """開啟獨立非模態浮動「程式建立」視窗（可邊掃檢邊建新程式，並自動鎖定當下掃檢中之程式）。"""
        if self.builder_mode:
            self.raise_()
            self.activateWindow()
            return self
        if self.builder_win is None:
            self.builder_win = Main(builder_mode=True, host_compare=self)
        host_root = self.root()
        if host_root and os.path.isdir(host_root) and (not self.builder_win.root() or not self.builder_win.loaded_program_name):
            self.builder_win.ed_root.set_path_silently(host_root)
        if self.ed_machine.text().strip():
            self.builder_win.ed_machine.setText(self.ed_machine.text().strip())
        self.builder_win.refresh_bd(silent=True)
        self.builder_win._sync_compare_lock_ui()
        self.builder_win.show()
        self.builder_win.raise_()
        self.builder_win.activateWindow()
        return self.builder_win

    def closeEvent(self, ev):
        if (not self.builder_mode) and self.builder_win is not None:
            try:
                self.builder_win.close()
            except Exception:
                pass
        for sub in (getattr(self, "options_win", None), getattr(self, "crop_win", None),
                    getattr(self, "skip_win", None), getattr(self, "comp_lib_win", None)):
            if sub is not None:
                try:
                    sub.close()
                except Exception:
                    pass
        super().closeEvent(ev)

    def switch_mode(self, mode):
        is_compare = (mode == "compare")
        self.stack.setCurrentIndex(0 if is_compare else 1)
        if is_compare:
            self.refresh_audit_log_view()
        elif self.img is None and self.loaded_program_name and self.root():
            bdir = os.path.join(self.root(), self.loaded_program_name)
            bundled = self._find_program_fov_image(bdir, self.recipe)
            if bundled:
                self.load_image(bundled, source="bundled")

    def open_options_floating(self):
        self.options_win.show()
        self.options_win.raise_()
        self.options_win.activateWindow()

    # ======================================================================
    #  模式 A：「比對」頁面
    #  上方：比對控制列（含選擇不比 Board/Unit）
    #  下方三頁籤：① 大板異常總覽（紅點地圖）｜② 異常復判（左清單／右小圖＋直接加代料）｜③ 覆判／異常 Log
    # ======================================================================

    def _build_compare_page(self):
        page = QWidget()
        root_lay = QVBoxLayout(page)
        root_lay.setContentsMargins(10, 8, 10, 8)
        root_lay.setSpacing(8)

        # 頂部比對操作列卡片
        ctrl = QFrame()
        ctrl.setObjectName("SectionCard")
        vc = QVBoxLayout(ctrl)
        vc.setContentsMargins(10, 7, 10, 7)
        vc.setSpacing(5)

        # Row 1: 待測大圖 + 本機辨識引擎 + 副光源圖
        h1 = QHBoxLayout()
        h1.setSpacing(6)
        h1.addWidget(QLabel("待測大圖"))
        self.ed_cmp_img = DropLine("拖入或貼上主光源待測 AOI 大圖路徑（支援網路槽自動讀取）", expect="file")
        self.ed_cmp_img.dropped.connect(lambda p: self.load_image(p, source="compare"))
        self.ed_cmp_img.returnPressed.connect(lambda: self.load_image(self.ed_cmp_img.text(), source="compare"))
        h1.addWidget(self.ed_cmp_img, 2)
        b_pick_img = QPushButton("選主光源圖")
        b_pick_img.setObjectName("PrimaryBtn")
        b_pick_img.clicked.connect(lambda: self.pick_image(source="compare"))
        h1.addWidget(b_pick_img)
        h1.addWidget(QLabel("引擎"))
        self.cb_vision_model = QComboBox()
        for k, label in VISION_MODELS:
            self.cb_vision_model.addItem(label, k)
        h1.addWidget(self.cb_vision_model, 1)
        b_add_sec = QPushButton("＋副光源圖")
        b_add_sec.setToolTip("加入同軸光／低角光／側藍光等多張異光源 AOI 實拍大圖供二次檢使用")
        b_add_sec.clicked.connect(self.pick_secondary_light_images)
        h1.addWidget(b_add_sec)
        b_clr_sec = QPushButton("清空副光")
        b_clr_sec.clicked.connect(self.clear_secondary_light_images)
        h1.addWidget(b_clr_sec)
        vc.addLayout(h1)

        # Row 2: 門檻 / 搜尋 / 多光源 / 不比片號(Board/Unit) / 開始比對 / 二次檢 / 匯出
        h2 = QHBoxLayout()
        h2.setSpacing(5)
        h2.addWidget(QLabel("門檻"))
        self.sp_thr = QDoubleSpinBox()
        self.sp_thr.setRange(0, 1)
        self.sp_thr.setSingleStep(0.05)
        self.sp_thr.setValue(0.65)
        self.sp_thr.setFixedWidth(68)
        h2.addWidget(self.sp_thr)
        h2.addWidget(QLabel("搜尋"))
        self.sp_search = QDoubleSpinBox()
        self.sp_search.setRange(0, 5)
        self.sp_search.setDecimals(2)
        self.sp_search.setValue(0.3)
        self.sp_search.setSuffix(" mm")
        self.sp_search.setFixedWidth(82)
        h2.addWidget(self.sp_search)

        self.ck_multi_light = QCheckBox("自動二次檢")
        self.ck_multi_light.setChecked(True)
        h2.addWidget(self.ck_multi_light)
        self.ck_spectral_recheck = QCheckBox("多光譜")
        self.ck_spectral_recheck.setChecked(True)
        h2.addWidget(self.ck_spectral_recheck)
        h2.addWidget(QLabel("二次門檻"))
        self.sp_sec_thr = QDoubleSpinBox()
        self.sp_sec_thr.setRange(0.10, 0.99)
        self.sp_sec_thr.setSingleStep(0.05)
        self.sp_sec_thr.setDecimals(2)
        self.sp_sec_thr.setValue(0.62)
        self.sp_sec_thr.setFixedWidth(68)
        h2.addWidget(self.sp_sec_thr)

        h2.addWidget(QLabel("｜不比 Board"))
        self.ed_cmp_skip = QLineEdit()
        self.ed_cmp_skip.setPlaceholderText("例：2,5（空=全比）")
        self.ed_cmp_skip.setFixedWidth(120)
        self.ed_cmp_skip.textChanged.connect(self._on_cmp_skip_edited)
        h2.addWidget(self.ed_cmp_skip)
        b_pick_skip = QPushButton("選擇不比片號")
        b_pick_skip.setToolTip("開啟視覺化拼板格子點選哪些 Board (Unit / X-out) 不比對")
        b_pick_skip.clicked.connect(self.open_skip_unit_selector)
        h2.addWidget(b_pick_skip)

        self.btn_run_compare = QPushButton("▶")
        self.btn_run_compare.setObjectName("PlayCompareBtn")
        self.btn_run_compare.setFixedSize(46, 30)
        self.btn_run_compare.setToolTip("開始整板比對")
        self.btn_run_compare.setStyleSheet(
            "QPushButton#PlayCompareBtn { background-color:#1e8e3e; color:#ffffff; border:none; "
            "border-radius:6px; font-size:16px; font-weight:800; padding:0 0 1px 2px; }"
            "QPushButton#PlayCompareBtn:hover { background-color:#188038; }"
            "QPushButton#PlayCompareBtn:pressed { background-color:#137333; }"
            "QPushButton#PlayCompareBtn:disabled { background-color:#a8dab5; color:#ffffff; }"
        )
        self.btn_run_compare.clicked.connect(self.run_compare)
        h2.addWidget(self.btn_run_compare)
        self.btn_run_recheck = QPushButton("多光源二次檢")
        self.btn_run_recheck.setObjectName("PrimaryBtn")
        self.btn_run_recheck.clicked.connect(lambda: self.run_secondary_recheck(manual=True))
        h2.addWidget(self.btn_run_recheck)
        self.btn_export_results = QPushButton("匯出 NAS")
        self.btn_export_results.setToolTip("須將所有異常元件復判完成後方可匯出結果")
        self.btn_export_results.clicked.connect(self.export_results)
        h2.addWidget(self.btn_export_results)
        vc.addLayout(h2)

        # Row 3: 進度條 + 副光源/跳過摘要 + 比對結果摘要
        h3 = QHBoxLayout()
        h3.setSpacing(8)
        self.pb = QProgressBar()
        self.pb.setRange(0, 1000)
        self.pb.setValue(0)
        self.pb.setFixedHeight(16)
        self.pb.setFixedWidth(190)
        h3.addWidget(self.pb)
        self.lb_cmpsum = QLabel("尚未執行比對（請先於上方開啟程式並載入待測大圖）")
        self.lb_cmpsum.setObjectName("SectionTitle")
        h3.addWidget(self.lb_cmpsum, 1)
        self.lb_sec_lights = QLabel(f"副光源實拍圖：0 張（已啟用 {len(MULTI_LIGHT_CHANNELS)} 光源多光譜二次檢）")
        self.lb_sec_lights.setObjectName("MutedLabel")
        h3.addWidget(self.lb_sec_lights)
        vc.addLayout(h3)

        root_lay.addWidget(ctrl)

        # 下方三大介面分頁：① 大板異常總覽（紅點地圖）｜② 異常復判（左清單／右小圖）｜③ 覆判＆異常 Log
        self.cmp_tabs = QTabWidget()

        # ---------- 比對分頁 1: 大板異常總覽（整板大圖 + 超小紅叉標記所有錯誤元件 + 單顆定位微調） ----------
        tab_map = QWidget()
        tab_map.setObjectName("TabPage")
        vm = QVBoxLayout(tab_map)
        vm.setContentsMargins(8, 8, 8, 8)
        vm.setSpacing(6)

        hm = QHBoxLayout()
        self.lb_map_legend = QLabel("✕ 超小紅叉＝異常元件（點擊紅叉直接跳轉復判與加代料）｜✕ 綠叉＝已覆判 OK｜⬜ 灰虛線＝不比對片號 (X-out)")
        self.lb_map_legend.setObjectName("SectionTitle")
        hm.addWidget(self.lb_map_legend, 1)
        b_map_fit = QPushButton("適配整板")
        b_map_fit.clicked.connect(lambda: self.cmp_board_view.fitInView(self.cmp_board_view.scene_.sceneRect(), Qt.KeepAspectRatio) if self.cmp_board_view.pix_item else None)
        hm.addWidget(b_map_fit)
        b_go_rev = QPushButton("前往異常復判 →")
        b_go_rev.setObjectName("PrimaryBtn")
        b_go_rev.clicked.connect(lambda: self.cmp_tabs.setCurrentIndex(1))
        hm.addWidget(b_go_rev)
        vm.addLayout(hm)

        # 大板定位確認時的「單顆調整工具列」（雙排緊湊版，確保右側按鈕絕不被文字擠出畫面）
        self.w_map_single_adj = QWidget()
        self.w_map_single_adj.setObjectName("MapSingleAdjBar")
        self.w_map_single_adj.setStyleSheet(
            "QWidget#MapSingleAdjBar { background:#f1f5fe; border:1px solid #c6dafc; border-radius:6px; }"
        )
        vm_adj = QVBoxLayout(self.w_map_single_adj)
        vm_adj.setContentsMargins(8, 5, 8, 5)
        vm_adj.setSpacing(4)
        self.lb_map_target = QLabel("單顆調整：請先於「異常復判」點「在大板地圖定位」，或直接點擊紅叉後使用微調")
        self.lb_map_target.setStyleSheet("border:none;background:transparent;font-weight:700;color:#1a73e8;")
        self.lb_map_target.setWordWrap(True)
        vm_adj.addWidget(self.lb_map_target)

        hm_adj = QHBoxLayout()
        hm_adj.setSpacing(5)
        self.cb_map_adj_scope = QComboBox()
        self.cb_map_adj_scope.addItem("僅調此顆", "single")
        self.cb_map_adj_scope.addItem("套用同位號全板", "ref_all")
        self.cb_map_adj_scope.setFixedWidth(122)
        hm_adj.addWidget(self.cb_map_adj_scope)

        hm_adj.addWidget(QLabel("步進px"))
        self.sp_map_step_px = QDoubleSpinBox()
        self.sp_map_step_px.setRange(0.5, 50.0)
        self.sp_map_step_px.setDecimals(1)
        self.sp_map_step_px.setSingleStep(1.0)
        self.sp_map_step_px.setValue(2.0)
        self.sp_map_step_px.setFixedWidth(62)
        hm_adj.addWidget(self.sp_map_step_px)

        for sym, ddx, ddy in (("←", -1, 0), ("→", 1, 0), ("↑", 0, -1), ("↓", 0, 1)):
            bn = QPushButton(sym)
            bn.setFixedWidth(28)
            bn.setToolTip(f"將目前定位的單顆藍框微調 {sym}")
            bn.clicked.connect(lambda _=False, sx_i=ddx, sy_i=ddy: self.nudge_map_located_comp(sx_i, sy_i))
            hm_adj.addWidget(bn)

        self.btn_map_drag_adj = QPushButton("地圖拖曳重框此顆")
        self.btn_map_drag_adj.setObjectName("PrimaryBtn")
        self.btn_map_drag_adj.setCheckable(True)
        self.btn_map_drag_adj.clicked.connect(self.toggle_map_single_adjust)
        hm_adj.addWidget(self.btn_map_drag_adj)

        self.btn_map_open_alt = QPushButton("開窗調框/加代料")
        self.btn_map_open_alt.clicked.connect(self.map_located_open_alt_win)
        hm_adj.addWidget(self.btn_map_open_alt)

        self.btn_map_ov_ok = QPushButton("✓ 覆判OK")
        self.btn_map_ov_ok.setObjectName("SuccessBtn")
        self.btn_map_ov_ok.clicked.connect(self.map_located_override_ok)
        hm_adj.addWidget(self.btn_map_ov_ok)

        self.btn_map_refilter = QPushButton("差品重算過篩")
        self.btn_map_refilter.clicked.connect(self.refilter_ng_results)
        hm_adj.addWidget(self.btn_map_refilter)
        hm_adj.addStretch(1)
        vm_adj.addLayout(hm_adj)
        self.w_map_single_adj.setVisible(False)
        vm.addWidget(self.w_map_single_adj)

        self.cmp_board_view = ImageView()
        self.cmp_board_view.clicked.connect(self.on_compare_map_clicked)
        self.cmp_board_view.boxPicked.connect(self.on_compare_map_box_picked)
        self.cmp_board_view.pickCancelled.connect(lambda: self._cancel_map_single_adjust())
        vm.addWidget(self.cmp_board_view, 1)
        self.cmp_tabs.addTab(tab_map, "① 大板異常總覽（紅叉地圖）")

        # ---------- 比對分頁 2: 異常復判介面（左：異常清單｜右：放大對照小圖＋品名規格＋直接加入代料＋重算過篩） ----------
        tab_rev = QWidget()
        tab_rev.setObjectName("TabPage")
        hr = QHBoxLayout(tab_rev)
        hr.setContentsMargins(8, 8, 8, 8)
        hr.setSpacing(10)

        # 左欄：異常清單（含異常來源欄）
        rev_left = QFrame()
        rev_left.setObjectName("SectionCard")
        vrl = QVBoxLayout(rev_left)
        vrl.setContentsMargins(8, 8, 8, 8)
        vrl.setSpacing(6)

        hrl_top = QHBoxLayout()
        self.lb_ng_cnt = QLabel("異常元件清單（0 顆）")
        self.lb_ng_cnt.setObjectName("SectionTitle")
        hrl_top.addWidget(self.lb_ng_cnt, 1)
        self.ck_only_ng = QCheckBox("只列差品 (NG)")
        self.ck_only_ng.setToolTip("勾選後只列真正待復判之差品 (NG) 與人工已覆判紀錄，自動隱藏 OK 及二次檢已救回項")
        self.ck_only_ng.setChecked(True)
        self.ck_only_ng.stateChanged.connect(self.fill_results)
        hrl_top.addWidget(self.ck_only_ng)
        b_refilter_top = QPushButton("差品重算過篩")
        b_refilter_top.setToolTip("以最新代料／橘框／品名偏移與特徵分數規格，重新對剩餘未覆判差品算圖過篩")
        b_refilter_top.clicked.connect(self.refilter_ng_results)
        hrl_top.addWidget(b_refilter_top)
        b_prev_ng = QPushButton("◀")
        b_prev_ng.setFixedWidth(30)
        b_prev_ng.setToolTip("跳至上一筆未復判差品 (NG)")
        b_prev_ng.clicked.connect(lambda: self._step_result(-1))
        hrl_top.addWidget(b_prev_ng)
        b_next_ng = QPushButton("▶")
        b_next_ng.setFixedWidth(30)
        b_next_ng.setToolTip("跳至下一筆未復判差品 (NG)")
        b_next_ng.clicked.connect(lambda: self._step_result(1))
        hrl_top.addWidget(b_next_ng)
        vrl.addLayout(hrl_top)

        self.tb_res = QTableWidget(0, 7)
        self.tb_res.setHorizontalHeaderLabels(["片", "位號", "相似度", "偏移(px)", "狀態", "異常來源", "覆判/光源"])
        self.tb_res.horizontalHeader().setSectionResizeMode(5, QHeaderView.Stretch)
        self.tb_res.setColumnWidth(0, 42)
        self.tb_res.setColumnWidth(1, 68)
        self.tb_res.setColumnWidth(2, 56)
        self.tb_res.setColumnWidth(3, 62)
        self.tb_res.setColumnWidth(4, 62)
        self.tb_res.setColumnWidth(6, 78)
        self.tb_res.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.tb_res.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.tb_res.cellClicked.connect(self.show_result)
        self.tb_res.currentCellChanged.connect(lambda r, c, _pr, _pc: self.show_result(r, c) if r >= 0 else None)
        vrl.addWidget(self.tb_res, 1)
        hr.addWidget(rev_left, 11)

        # 右欄：大尺寸小圖對照 + 異常來源/明細（唯讀規格結果） + 大 PASS ＆ 右側等高多列操作鈕
        rev_right = QFrame()
        rev_right.setObjectName("SectionCard")
        vrr = QVBoxLayout(rev_right)
        vrr.setContentsMargins(10, 8, 10, 8)
        vrr.setSpacing(6)

        lb_rt = QLabel("異常小圖對照 ＆ 現場復判")
        lb_rt.setObjectName("SectionTitle")
        vrr.addWidget(lb_rt)

        w_cmp_imgs = QWidget()
        w_cmp_imgs.setFixedHeight(192)
        w_cmp_imgs.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        cmp_imgs = QHBoxLayout(w_cmp_imgs)
        cmp_imgs.setContentsMargins(0, 0, 0, 0)
        cmp_imgs.setSpacing(12)

        box_g = QVBoxLayout()
        box_g.setContentsMargins(0, 0, 0, 0)
        box_g.setSpacing(4)
        lb_gt = QLabel("標準件（主料／已配對模板｜1:1）")
        lb_gt.setAlignment(Qt.AlignCenter)
        lb_gt.setObjectName("MutedLabel")
        box_g.addWidget(lb_gt)
        self.lb_gold = QLabel("標準件小圖")
        self.lb_gold.setObjectName("ThumbBox")
        self.lb_gold.setFixedSize(166, 166)
        self.lb_gold.setAlignment(Qt.AlignCenter)
        box_g.addWidget(self.lb_gold, 0, Qt.AlignCenter)
        cmp_imgs.addLayout(box_g, 1)

        box_t = QVBoxLayout()
        box_t.setContentsMargins(0, 0, 0, 0)
        box_t.setSpacing(4)
        lb_tt = QLabel("實測待測小圖（現場拍攝｜1:1）")
        lb_tt.setAlignment(Qt.AlignCenter)
        lb_tt.setObjectName("MutedLabel")
        box_t.addWidget(lb_tt)
        self.lb_tgt = QLabel("待測小圖")
        self.lb_tgt.setObjectName("ThumbBox")
        self.lb_tgt.setFixedSize(166, 166)
        self.lb_tgt.setAlignment(Qt.AlignCenter)
        box_t.addWidget(self.lb_tgt, 0, Qt.AlignCenter)
        cmp_imgs.addLayout(box_t, 1)
        vrr.addWidget(w_cmp_imgs)

        # 醒目顯示「來自於哪個異常」（影像分數 / 偏移超標 / 特徵PIN1異常）
        self.lb_ng_reason = QLabel("異常來源：—")
        self.lb_ng_reason.setWordWrap(True)
        self.lb_ng_reason.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Minimum)
        self.lb_ng_reason.setStyleSheet(
            "background:#f8f9fa; border:1px solid #dadce0; border-radius:6px;"
            "padding:6px 10px; font-weight:700; font-size:13px; color:#5f6368;"
        )
        vrr.addWidget(self.lb_ng_reason)

        # 唯讀檢視區：直接檢視比對分數、偏移與現行品名規格結果（調整規格請點右側「編輯元件／加影像」）
        self.lb_cmpinfo = QLabel("請點選左側異常清單任一元件（或於「大板異常總覽」點擊紅叉），於此檢視標準件與實測小圖並執行復判。")
        self.lb_cmpinfo.setWordWrap(True)
        self.lb_cmpinfo.setMinimumHeight(68)
        self.lb_cmpinfo.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self.lb_cmpinfo.setStyleSheet(
            "background-color: #f8f9fa; border: 1px solid #e8eaed; border-radius: 6px; padding: 7px 10px; color: #202124; line-height: 1.4;"
        )
        vrr.addWidget(self.lb_cmpinfo, 1)

        # 隱藏相容輸入框（介面不再呈現，保留給既有程式呼叫相容性）
        self.ed_ov_partno = QLineEdit()
        self.ed_ov_partno.hide()

        # 復判按鈕區：左側一顆大 PASS（自動跳下一顆；全部復判完再按直接輸出結果），右側多列小按鈕與大 PASS 等高
        self.w_rev_actions = QWidget()
        self.w_rev_actions.setFixedHeight(114)
        h_act = QHBoxLayout(self.w_rev_actions)
        h_act.setContentsMargins(0, 0, 0, 0)
        h_act.setSpacing(8)

        self.btn_rev_pass = QPushButton("PASS")
        self.btn_rev_pass.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.btn_rev_pass.setToolTip("每按一下將目前異常覆判 OK 並自動跳至下一顆；全部復判完成後再按即直接輸出結果")
        self.btn_rev_pass.clicked.connect(self.on_review_pass_clicked)
        h_act.addWidget(self.btn_rev_pass, 5)

        v_side = QVBoxLayout()
        v_side.setContentsMargins(0, 0, 0, 0)
        v_side.setSpacing(6)

        # 上列（反應差品之上）：大地圖定位 ｜ 加替代料
        h_side1 = QHBoxLayout()
        h_side1.setContentsMargins(0, 0, 0, 0)
        h_side1.setSpacing(6)
        self.btn_rev_locate = QPushButton("大地圖定位")
        self.btn_rev_locate.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.btn_rev_locate.setToolTip("前往「大板異常總覽」放大定位此顆元件，並支援單顆框選／微調")
        self.btn_rev_locate.clicked.connect(self.locate_current_ng_on_map)
        h_side1.addWidget(self.btn_rev_locate, 1)

        self.btn_rev_add_alt = QPushButton("加替代料")
        self.btn_rev_add_alt.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.btn_rev_add_alt.setObjectName("PrimaryBtn")
        self.btn_rev_add_alt.setToolTip("直接將目前元件加入替代料（自動帶入位號品名並隱藏內部指紋），覆判 OK 並跳下一顆")
        self.btn_rev_add_alt.clicked.connect(self.review_add_alt_auto)
        h_side1.addWidget(self.btn_rev_add_alt, 1)
        v_side.addLayout(h_side1, 1)

        # 中列（反應差品之上）：編輯元件 ／ 加影像（收斂品名規格設定、橘框微調、PIN1、檢視與移除代料小圖列）
        self.btn_rev_edit_comp = QPushButton("編輯元件 ／ 加影像（規格・代料）")
        self.btn_rev_edit_comp.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.btn_rev_edit_comp.setToolTip("開啟元件編輯視窗：檢視／移除已登錄代料小圖、設定品名偏移上限與特徵分數規格、微調橘框或 PIN1")
        self.btn_rev_edit_comp.clicked.connect(self.review_open_alt_window)
        v_side.addWidget(self.btn_rev_edit_comp, 1)

        # 下列（緊鄰 PASS 右側）：反應差品（取代原底部藍色橫條，點擊立即對剩餘差品重算過篩）
        self.btn_rev_refilter = QPushButton("反應差品")
        self.btn_rev_refilter.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.btn_rev_refilter.setToolTip("將剛才加入的替代料、橘框或品名規格立即反應到目前剩餘差品，重新算圖過篩")
        self.btn_rev_refilter.clicked.connect(self.refilter_ng_results)
        v_side.addWidget(self.btn_rev_refilter, 1)

        h_act.addLayout(v_side, 7)
        vrr.addWidget(self.w_rev_actions)

        hr.addWidget(rev_right, 12)
        self.cmp_tabs.addTab(tab_rev, "② 異常復判（左清單／右小圖）")

        # ---------- 比對分頁 3: 覆判 ＆ 異常／二次檢／代料 Log 紀錄 ----------
        tab_log = QWidget()
        tab_log.setObjectName("TabPage")
        vr = QVBoxLayout(tab_log)
        vr.setContentsMargins(8, 8, 8, 8)
        vr.setSpacing(6)

        hl = QHBoxLayout()
        lb_r = QLabel("比對覆判 ＆ 異常／二次檢／代料 Log 紀錄")
        lb_r.setObjectName("SectionTitle")
        hl.addWidget(lb_r)
        hl.addStretch(1)
        self.ed_log_filter = QLineEdit()
        self.ed_log_filter.setPlaceholderText("篩選程式／圖檔／位號／事件...")
        self.ed_log_filter.setFixedWidth(210)
        self.ed_log_filter.textChanged.connect(self._render_audit_table)
        hl.addWidget(self.ed_log_filter)
        self.cb_log_type = QComboBox()
        self.cb_log_type.addItems(["全部事件", "比對異常", "多光源二次檢", "覆判OK", "覆判NG", "加入代料", "刪除代料", "加入特徵點"])
        self.cb_log_type.currentTextChanged.connect(self._render_audit_table)
        hl.addWidget(self.cb_log_type)
        b_rl = QPushButton("重整紀錄")
        b_rl.clicked.connect(self.refresh_audit_log_view)
        hl.addWidget(b_rl)
        vr.addLayout(hl)

        self.tb_audit = QTableWidget(0, 7)
        self.tb_audit.setHorizontalHeaderLabels(["時間", "程式名稱", "圖片檔名", "事件", "片/位號", "料號／摘要", "機台"])
        self.tb_audit.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.tb_audit.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.tb_audit.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        self.tb_audit.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeToContents)
        self.tb_audit.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeToContents)
        self.tb_audit.horizontalHeader().setSectionResizeMode(5, QHeaderView.Stretch)
        self.tb_audit.horizontalHeader().setSectionResizeMode(6, QHeaderView.ResizeToContents)
        self.tb_audit.setAlternatingRowColors(True)
        self.tb_audit.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.tb_audit.setSelectionBehavior(QAbstractItemView.SelectRows)
        vr.addWidget(self.tb_audit, 3)

        lb_sys = QLabel("即時系統訊息")
        lb_sys.setObjectName("MutedLabel")
        vr.addWidget(lb_sys)
        self.log = QTextEdit()
        self.log.setReadOnly(True)
        self.log.setFixedHeight(100)
        vr.addWidget(self.log)

        self.cmp_tabs.addTab(tab_log, "③ 覆判 ＆ 異常 Log 紀錄")
        root_lay.addWidget(self.cmp_tabs, 1)
        return page

    # ======================================================================
    #  模式 B：「程式建立」頁面（左側：程式命名 + Recipe/標準件/全板對位/NG切圖｜右側：唯一大圖預覽）
    # ======================================================================

    def _build_program_page(self):
        page = QWidget()
        lay = QHBoxLayout(page)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(10)

        # 左側：程式命名儲存列 + 子功能分頁
        left = QFrame()
        left.setObjectName("SectionCard")
        vl = QVBoxLayout(left)
        vl.setContentsMargins(10, 8, 10, 8)
        vl.setSpacing(6)

        # 程式建立頂部：Device - 製程 - 製程種類 + 儲存 Recipe + 另存程式 + 新建空白
        r1 = QHBoxLayout()
        r1.setSpacing(6)
        self.lb_prog_preview = QLabel("程式名稱：尚未填寫 Device")
        self.lb_prog_preview.setObjectName("ProgramPreview")
        r1.addWidget(self.lb_prog_preview, 1)
        b_save = QPushButton("儲存 Recipe")
        b_save.setObjectName("SuccessBtn")
        b_save.clicked.connect(lambda: self.save_recipe(save_as=False))
        r1.addWidget(b_save)
        b_save_as = QPushButton("另存程式")
        b_save_as.setObjectName("PrimaryBtn")
        b_save_as.clicked.connect(lambda: self.save_recipe(save_as=True))
        r1.addWidget(b_save_as)
        b_new = QPushButton("新建空白")
        b_new.clicked.connect(self.new_recipe)
        r1.addWidget(b_new)
        vl.addLayout(r1)

        r2 = QHBoxLayout()
        r2.setSpacing(4)
        r2.addWidget(QLabel("Device"))
        self.ed_device = QLineEdit()
        self.ed_device.setPlaceholderText("Device（例：6-33UG79）")
        self.ed_device.textChanged.connect(self._update_program_preview)
        r2.addWidget(self.ed_device, 2)
        r2.addWidget(QLabel("-"))
        r2.addWidget(QLabel("BD"))
        self.ed_bd = QLineEdit()
        self.ed_bd.setPlaceholderText("BD（例：BD1）")
        self.ed_bd.setMinimumWidth(68)
        self.ed_bd.textChanged.connect(self._update_program_preview)
        r2.addWidget(self.ed_bd, 1)
        r2.addWidget(QLabel("-"))
        r2.addWidget(QLabel("機型"))
        self.cb_machine_model = QComboBox()
        self.cb_machine_model.currentTextChanged.connect(self._update_program_preview)
        r2.addWidget(self.cb_machine_model, 1)
        r2.addWidget(QLabel("-"))
        r2.addWidget(QLabel("製程"))
        self.cb_process = QComboBox()
        self.cb_process.currentTextChanged.connect(self._update_program_preview)
        r2.addWidget(self.cb_process, 1)
        r2.addWidget(QLabel("-"))
        r2.addWidget(QLabel("製程種類"))
        self.cb_process_type = QComboBox()
        self.cb_process_type.currentTextChanged.connect(self._update_program_preview)
        r2.addWidget(self.cb_process_type, 1)
        vl.addLayout(r2)

        self.prog_tabs = QTabWidget()
        self.prog_tabs.addTab(self._wrap_scroll(self._build_program_create_tab()), "程式建立")
        self.prog_tabs.addTab(self._wrap_scroll(self._tab_golden()), "標準件（程式內）")
        self.prog_tabs.addTab(self._wrap_scroll(self._tab_fullboard_crop()), "全板切圖")
        self.prog_tabs.addTab(self._tab_ng(), "NG 切圖")
        self.prog_tabs.currentChanged.connect(self._on_prog_tab_changed)
        vl.addWidget(self.prog_tabs, 1)
        lay.addWidget(left, 11)

        # 右側：AOI 預覽大圖區（只出現於程式建立／維護介面）
        right = QFrame()
        right.setObjectName("SectionCard")
        rl = QVBoxLayout(right)
        rl.setContentsMargins(10, 8, 10, 8)
        rl.setSpacing(6)

        self.view = ImageView()
        self.view.boxPicked.connect(self.on_box_picked)
        self.view.clicked.connect(self.on_view_clicked)
        self.view.pickCancelled.connect(self._on_pick_cancelled)
        self.view.pickTargetChanged.connect(self._on_pick_target_changed)
        self.view.fileDropped.connect(self._handle_dropped_file)
        self.view.teachDropped.connect(self.on_teach_dropped)

        h1 = QHBoxLayout()
        h1.setSpacing(5)
        self.ed_img = DropLine("拖入或貼上 AOI 大圖路徑（儲存 Recipe 時會自動複製進程式資料夾）", expect="file")
        self.ed_img.dropped.connect(lambda p: self.load_image(p, source="program"))
        self.ed_img.returnPressed.connect(lambda: self.load_image(self.ed_img.text(), source="program"))
        h1.addWidget(self.ed_img, 1)
        b_img = QPushButton("開圖")
        b_img.setObjectName("PrimaryBtn")
        b_img.clicked.connect(lambda: self.pick_image(source="program"))
        h1.addWidget(b_img)
        b_prog_img = QPushButton("程式原圖")
        b_prog_img.setToolTip("重新載入儲存在此程式資料夾內的內建 FOV 大圖（不依賴原始本機路徑）")
        b_prog_img.clicked.connect(self.load_program_fov_image)
        h1.addWidget(b_prog_img)
        b_fit = QPushButton("適配視窗")
        b_fit.clicked.connect(self.view.fit_view)
        h1.addWidget(b_fit)
        b_clr_ov = QPushButton("清除標註")
        b_clr_ov.clicked.connect(lambda: self.view.clear_overlay(keep_measure=False))
        h1.addWidget(b_clr_ov)
        rl.addLayout(h1)

        rl.addWidget(self.view, 1)

        self.lb_status = QLabel("等待載入 AOI 大圖（僅於程式建立介面預覽大圖）…")
        self.lb_status.setObjectName("StatusBarPill")
        self.lb_status.setWordWrap(True)
        rl.addWidget(self.lb_status)

        lay.addWidget(right, 12)
        return page

    def _wrap_scroll(self, inner):
        sc = QScrollArea()
        sc.setWidgetResizable(True)
        sc.setWidget(inner)
        return sc

    # ---------- 程式建立子頁 1: 程式建立（整合全板 SMD、座標檔、小板金點座標、先單顆後 Pitch 陣列展開、大板金點） ----------
    def _build_program_create_tab(self):
        w = QWidget()
        w.setObjectName("TabPage")
        v = QVBoxLayout(w)
        v.setContentsMargins(8, 8, 8, 8)
        v.setSpacing(8)
        p = self.recipe["panel"]

        # ==================================================================
        # 步驟 1｜原始檔匯入（SMD 檔 ＋ 座標檔）→ 首顆呼吸定位 ＆ 框選首顆大小 → 小板金點座標
        # ==================================================================
        gb_src = QGroupBox("步驟 1｜原始檔匯入（SMD 檔 ＋ 座標檔）→ 首顆呼吸定位 ＆ 小板金點")
        vs1 = QVBoxLayout(gb_src)
        vs1.setSpacing(6)

        # 1A. SMD 檔（BOM／打件位號／規格／Pin1 標記清單，例：SMD_Import.xlsx；亦相容直接匯入全板座標）
        h_smd = QHBoxLayout()
        h_smd.setSpacing(5)
        h_smd.addWidget(QLabel("SMD 檔"))
        self.ed_smd_bom = DropLine("拖入或貼上 SMD 檔路徑（如 *_SMD_Import*.xlsx / .csv，自動讀取）", expect="file")
        self.ed_smd_bom.dropped.connect(self.load_smd_bom)
        self.ed_smd_bom.returnPressed.connect(lambda: self.load_smd_bom(self.ed_smd_bom.text()))
        h_smd.addWidget(self.ed_smd_bom, 1)
        b_smd = QPushButton("匯入 SMD 檔")
        b_smd.setObjectName("PrimaryBtn")
        b_smd.clicked.connect(self.pick_smd_bom)
        h_smd.addWidget(b_smd)
        vs1.addLayout(h_smd)

        h_sopt = QHBoxLayout()
        h_sopt.setSpacing(6)
        h_sopt.addWidget(QLabel("SMD 面別"))
        self.cb_smd_type = QComboBox()
        self.cb_smd_type.setMinimumWidth(110)
        self.cb_smd_type.addItem("全部", "")
        self.cb_smd_type.currentIndexChanged.connect(self._on_smd_type_or_filter_changed)
        h_sopt.addWidget(self.cb_smd_type)
        self.ck_smd_filter_nc = QCheckBox("只保留 SMD 打件位號（過濾 NC／不打件）")
        self.ck_smd_filter_nc.setChecked(True)
        self.ck_smd_filter_nc.toggled.connect(self._on_smd_type_or_filter_changed)
        h_sopt.addWidget(self.ck_smd_filter_nc, 1)
        vs1.addLayout(h_sopt)

        self.lb_smd_info = QLabel("SMD 檔：尚未匯入（匯入後自動區分 SMD_SUB1/SUB2、過濾不打件 NC 並標記 Pin1 必檢元件）")
        self.lb_smd_info.setObjectName("MutedLabel")
        self.lb_smd_info.setWordWrap(True)
        vs1.addWidget(self.lb_smd_info)

        # 1B. 座標檔（單顆元件位號座標檔，例：SMD_SUB1_*.txt）
        h_crd = QHBoxLayout()
        h_crd.setSpacing(5)
        h_crd.addWidget(QLabel("座標檔"))
        self.ed_coord = DropLine("拖入或貼上單顆元件座標檔路徑（如 SMD_SUB1_*.txt / .csv / .xlsx）", expect="file")
        self.ed_coord.dropped.connect(self.load_coords)
        self.ed_coord.returnPressed.connect(lambda: self.load_coords(self.ed_coord.text()))
        h_crd.addWidget(self.ed_coord, 1)
        b_cp = QPushButton("匯入座標檔")
        b_cp.setObjectName("PrimaryBtn")
        b_cp.clicked.connect(self.pick_coords)
        h_crd.addWidget(b_cp)
        vs1.addLayout(h_crd)

        self.lb_coordinfo = QLabel("座標檔：尚未匯入")
        self.lb_coordinfo.setObjectName("MutedLabel")
        self.lb_coordinfo.setWordWrap(True)
        vs1.addWidget(self.lb_coordinfo)

        # 1C. 首顆呼吸浮動定位（緊接在匯入座標檔下層：匯入即自動跳出呼吸框，拖曳 2～3 顆自動解算 Pixel，接著框選首顆大小）
        gb_breath = QGroupBox("首顆呼吸浮動定位（自動解算方向與 Pixel）＆ 框選首顆大小")
        vb_br = QVBoxLayout(gb_breath)
        vb_br.setSpacing(5)

        ht = QHBoxLayout()
        b_bind = QPushButton("啟動首顆呼吸框定位（拖曳 2～3 顆自動解算 Pixel）")
        b_bind.setObjectName("PrimaryBtn")
        b_bind.clicked.connect(self.start_teach_interactive)
        ht.addWidget(b_bind, 1)
        b_recalc = QPushButton("重算擬合")
        b_recalc.clicked.connect(lambda: self.recompute_teach_in(redraw=True, announce=True))
        ht.addWidget(b_recalc)
        vb_br.addLayout(ht)

        self.tb_teach = QTableWidget(0, 5)
        self.tb_teach.setHorizontalHeaderLabels(["綁定位號", "座標 (mm)", "FOV 中心 (px)", "殘差 (px)", "操作"])
        self.tb_teach.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.tb_teach.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self.tb_teach.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        self.tb_teach.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeToContents)
        self.tb_teach.horizontalHeader().setSectionResizeMode(4, QHeaderView.Fixed)
        self.tb_teach.setColumnWidth(4, 70)
        self.tb_teach.setFixedHeight(92)
        self.tb_teach.setEditTriggers(QAbstractItemView.NoEditTriggers)
        vb_br.addWidget(self.tb_teach)

        self.lb_teach_fit = QLabel("首顆定位：匯入 SMD＋座標檔並載入大圖後會自動跳出呼吸框；拖曳對角 2 顆即自動校正方向與 Pixel")
        self.lb_teach_fit.setObjectName("MutedLabel")
        self.lb_teach_fit.setWordWrap(True)
        vb_br.addWidget(self.lb_teach_fit)

        self.sp_uw = QDoubleSpinBox()
        self.sp_uw.setRange(0.1, 1000)
        self.sp_uw.setDecimals(3)
        self.sp_uw.setValue(p["unit_w"])
        self.sp_uw.setSuffix(" mm")
        self.sp_uh = QDoubleSpinBox()
        self.sp_uh.setRange(0.1, 1000)
        self.sp_uh.setDecimals(3)
        self.sp_uh.setValue(p["unit_h"])
        self.sp_uh.setSuffix(" mm")
        hw = QHBoxLayout()
        hw.addWidget(QLabel("單片寬 W"))
        hw.addWidget(self.sp_uw)
        hw.addWidget(QLabel("單片高 H"))
        hw.addWidget(self.sp_uh)
        b_fov_wh = QPushButton("框選首顆大小 (FOV)")
        b_fov_wh.setObjectName("SuccessBtn")
        b_fov_wh.setToolTip("完成首顆呼吸定位後，直接在大圖框選首顆外框以計算單片寬高，已定位元件會自動鎖定不跑位")
        b_fov_wh.clicked.connect(self.start_fb_define_first_unit)
        hw.addWidget(b_fov_wh)
        vb_br.addLayout(hw)

        gc_c = QGridLayout()
        gc_c.setSpacing(5)
        self.cb_unit = QComboBox()
        self.cb_unit.addItems(["um", "mil", "mm"])
        self.cb_unit.currentIndexChanged.connect(lambda _=0: self.draw_comps(quiet=True, fit_unit=False))
        self.cb_origin = QComboBox()
        self.cb_origin.addItems(["中心 center", "左下 lb", "左上 lt"])
        self.cb_origin.currentIndexChanged.connect(lambda _=0: self.draw_comps(quiet=True, fit_unit=False))
        gc_c.addWidget(QLabel("座標單位"), 0, 0)
        gc_c.addWidget(self.cb_unit, 0, 1)
        gc_c.addWidget(QLabel("原點"), 0, 2)
        gc_c.addWidget(self.cb_origin, 0, 3)

        self.ck_fx = QCheckBox("翻轉 X")
        self.ck_fy = QCheckBox("翻轉 Y")
        self.ck_r90 = QCheckBox("旋轉 90°")
        h_tr = QHBoxLayout()
        for ck in (self.ck_fx, self.ck_fy, self.ck_r90):
            ck.stateChanged.connect(lambda _=0: self.draw_comps(quiet=True, fit_unit=False))
            h_tr.addWidget(ck)
        b_ao = QPushButton("自動置中平移")
        b_ao.clicked.connect(self.auto_offset)
        h_tr.addWidget(b_ao)
        gc_c.addLayout(h_tr, 1, 0, 1, 4)

        self.sp_ox = QDoubleSpinBox()
        self.sp_ox.setRange(-1000, 1000)
        self.sp_ox.setDecimals(3)
        self.sp_ox.setSingleStep(0.1)
        self.sp_ox.setSuffix(" mm")
        self.sp_ox.valueChanged.connect(lambda _=0: self.draw_comps(quiet=True, fit_unit=False))
        self.sp_oy = QDoubleSpinBox()
        self.sp_oy.setRange(-1000, 1000)
        self.sp_oy.setDecimals(3)
        self.sp_oy.setSingleStep(0.1)
        self.sp_oy.setSuffix(" mm")
        self.sp_oy.valueChanged.connect(lambda _=0: self.draw_comps(quiet=True, fit_unit=False))
        gc_c.addWidget(QLabel("平移 X（右+）"), 2, 0)
        gc_c.addWidget(self.sp_ox, 2, 1)
        gc_c.addWidget(QLabel("平移 Y（上+）"), 2, 2)
        gc_c.addWidget(self.sp_oy, 2, 3)
        vb_br.addLayout(gc_c)

        h_crop = QHBoxLayout()
        h_crop.addWidget(QLabel("單顆元件切圖尺寸(mm)"))
        self.ed_crop = QLineEdit("C=1.0, R=1.0, L=1.6, U=3.0, Y=2.5, RT=1.0, *=1.5")
        h_crop.addWidget(self.ed_crop, 1)
        vb_br.addLayout(h_crop)
        vs1.addWidget(gb_breath)

        # 1D. 小板金點座標（並可指定在哪一個 Unit 的下層；陣列展開時依單顆 Pitch 同步展開）
        vs1.addWidget(
            self._build_align_layer_box(
                "unit",
                "小板金點座標 ＆ 所屬 Unit（下層）設定（陣列展開時依單顆 Pitch 自動展開至全板）",
                include_mode_selector=False,
                include_unit_selector=True,
            )
        )
        v.addWidget(gb_src)

        # ==================================================================
        # 步驟 2｜進階／選用：手動比例尺微調 ＆ 全板 CAD 座標對位
        # ==================================================================
        gb_unit = QGroupBox("步驟 2｜進階／選用：手動比例尺微調 ＆ 全板 CAD 座標對位")
        vu = QVBoxLayout(gb_unit)
        vu.setSpacing(6)

        # 2A. 進階／選用：手動比例尺微調（一般已由上方首顆呼吸定位自動解算，無需手動拉線）
        hc = QHBoxLayout()
        hc.addWidget(QLabel("比例尺（選用微調）"))
        b_def = QPushButton("＋ 定義")
        b_def.clicked.connect(self.cal_add_row)
        hc.addWidget(b_def)
        b_cdel = QPushButton("刪除選取列")
        b_cdel.clicked.connect(self.cal_delete)
        hc.addWidget(b_cdel)
        b_cclr = QPushButton("清空")
        b_cclr.clicked.connect(self.cal_clear)
        hc.addWidget(b_cclr)
        hc.addStretch(1)
        vu.addLayout(hc)

        self.tb_cal = QTableWidget(0, 5)
        self.tb_cal.setHorizontalHeaderLabels(["軸向", "量測操作", "像素距離", "實際值 (mm)", "um/px"])
        self.tb_cal.horizontalHeader().setSectionResizeMode(0, QHeaderView.Fixed)
        self.tb_cal.setColumnWidth(0, 62)
        self.tb_cal.horizontalHeader().setSectionResizeMode(1, QHeaderView.Fixed)
        self.tb_cal.setColumnWidth(1, 70)
        for c in (2, 3, 4):
            self.tb_cal.horizontalHeader().setSectionResizeMode(c, QHeaderView.Stretch)
        self.tb_cal.setFixedHeight(78)
        self.tb_cal.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.tb_cal.setSelectionBehavior(QAbstractItemView.SelectRows)
        vu.addWidget(self.tb_cal)
        self.lb_cal = QLabel("比例尺：待首顆呼吸定位自動解算（拖曳對角 2 顆即可自動算出 Pixel，亦可手動按「＋ 定義」）")
        self.lb_cal.setObjectName("MutedLabel")
        self.lb_cal.setWordWrap(True)
        vu.addWidget(self.lb_cal)

        # 2D. 全板 CAD 座標（Global_X/Y）浮動呼吸遮罩對位（選用：僅含 Global_X/Y 之全板檔需要）
        gb_fit = QGroupBox("全板 CAD 座標浮動呼吸遮罩對位（選用：含 Global_X/Y 之全板檔，支援形變拉伸）")
        vf = QVBoxLayout(gb_fit)
        vf.setSpacing(5)
        h_fb = QHBoxLayout()
        h_fb.setSpacing(5)
        self.ed_fb_coord = DropLine("選用：拖入含 Global_X/Global_Y 的全板 CAD 檔（.txt/.csv/.xlsx）", expect="file")
        self.ed_fb_coord.dropped.connect(self.load_fullboard_coords)
        self.ed_fb_coord.returnPressed.connect(lambda: self.load_fullboard_coords(self.ed_fb_coord.text()))
        h_fb.addWidget(self.ed_fb_coord, 1)
        b_fb_imp = QPushButton("匯入全板座標")
        b_fb_imp.clicked.connect(self.pick_fullboard_coords)
        h_fb.addWidget(b_fb_imp)
        vf.addLayout(h_fb)

        hf = QHBoxLayout()
        self.ck_fb_dedup = QCheckBox("去重 LINE")
        self.ck_fb_dedup.setChecked(True)
        hf.addWidget(self.ck_fb_dedup)
        self.ck_fb_fx = QCheckBox("X 鏡射")
        self.ck_fb_fy = QCheckBox("Y 反轉(CAD向上)")
        self.ck_fb_fy.setChecked(True)
        self.ck_fb_r90 = QCheckBox("旋轉 90°")
        for ck in (self.ck_fb_fx, self.ck_fb_fy, self.ck_fb_r90):
            ck.toggled.connect(self._on_fb_orient_changed)
            hf.addWidget(ck)
        hf.addStretch(1)
        vf.addLayout(hf)

        self.lb_fb_info = QLabel("全板 CAD：未匯入（使用步驟 1 的 SMD＋座標檔與上方首顆呼吸定位時，此區可略過）")
        self.lb_fb_info.setObjectName("MutedLabel")
        self.lb_fb_info.setWordWrap(True)
        vf.addWidget(self.lb_fb_info)

        hb_top = QHBoxLayout()
        b_breath = QPushButton("啟動整板浮動呼吸點位（點呼吸點 → 拖曳對位）")
        b_breath.setObjectName("PrimaryBtn")
        b_breath.clicked.connect(self.start_fullboard_teach_interactive)
        hb_top.addWidget(b_breath, 1)
        b_reset = QPushButton("重設點位")
        b_reset.clicked.connect(self.reset_fb_bindings)
        hb_top.addWidget(b_reset)
        vf.addLayout(hb_top)

        self.tb_fb_corners = QTableWidget(0, 6)
        self.tb_fb_corners.setHorizontalHeaderLabels(["角點", "座標點位", "Global 座標", "FOV 位置", "殘差(px)", "操作"])
        self.tb_fb_corners.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.tb_fb_corners.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self.tb_fb_corners.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        self.tb_fb_corners.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeToContents)
        self.tb_fb_corners.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeToContents)
        self.tb_fb_corners.horizontalHeader().setSectionResizeMode(5, QHeaderView.Fixed)
        self.tb_fb_corners.setColumnWidth(5, 86)
        self.tb_fb_corners.setFixedHeight(124)
        self.tb_fb_corners.setEditTriggers(QAbstractItemView.NoEditTriggers)
        vf.addWidget(self.tb_fb_corners)

        hbtn = QHBoxLayout()
        b_calc = QPushButton("執行整板遮罩擬合（含形變拉伸）")
        b_calc.setObjectName("SuccessBtn")
        b_calc.clicked.connect(lambda: self.solve_fullboard_fit(draw=True))
        hbtn.addWidget(b_calc)
        b_prev = QPushButton("遮罩疊圖預覽")
        b_prev.clicked.connect(lambda: self.draw_fullboard_overlay(start_breathing=False))
        hbtn.addWidget(b_prev)
        b_sync = QPushButton("同步 Pixel")
        b_sync.clicked.connect(self.sync_fullboard_ppm)
        hbtn.addWidget(b_sync)
        vf.addLayout(hbtn)

        self.lb_fb_fit = QLabel("匯入全板座標檔後，點選右側閃爍呼吸點拉至實測元件，滿 3～4 點即完成形變擬合並同步 Pixel")
        self.lb_fb_fit.setObjectName("MutedLabel")
        self.lb_fb_fit.setWordWrap(True)
        vf.addWidget(self.lb_fb_fit)
        vu.addWidget(gb_fit)
        v.addWidget(gb_unit)

        # ==================================================================
        # 步驟 3｜由單顆 Pitch 展開陣列（同步展開小板金點）＋ Block 定位 ＆ 大板金點
        # ==================================================================
        gb_panel = QGroupBox("步驟 3｜陣列展開（用單顆 Pitch 展開整板 Unit ＆ 小板金點）、Block 與板序")
        g = QGridLayout(gb_panel)
        g.setSpacing(6)
        r = 0

        # 單顆 Pitch 展開列
        self.sp_pitch_x = QDoubleSpinBox()
        self.sp_pitch_x.setRange(0.0, 1000.0)
        self.sp_pitch_x.setDecimals(3)
        self.sp_pitch_x.setValue(float(p.get("pitch_x", 0.0) or 0.0))
        self.sp_pitch_x.setSuffix(" mm")
        self.sp_pitch_x.setSpecialValueText("自動(同單片寬)")
        self.sp_pitch_x.setToolTip("單顆往 X 方向展開的中心距 Pitch X（mm）；0 表示沿用單片寬 W")
        self.sp_pitch_y = QDoubleSpinBox()
        self.sp_pitch_y.setRange(0.0, 1000.0)
        self.sp_pitch_y.setDecimals(3)
        self.sp_pitch_y.setValue(float(p.get("pitch_y", 0.0) or 0.0))
        self.sp_pitch_y.setSuffix(" mm")
        self.sp_pitch_y.setSpecialValueText("自動(同單片高)")
        self.sp_pitch_y.setToolTip("單顆往 Y 方向展開的中心距 Pitch Y（mm）；0 表示沿用單片高 H")
        g.addWidget(QLabel("展開 Pitch X"), r, 0)
        g.addWidget(self.sp_pitch_x, r, 1)
        g.addWidget(QLabel("展開 Pitch Y"), r, 2)
        g.addWidget(self.sp_pitch_y, r, 3)
        r += 1

        self.sp_ref_unit = QSpinBox()
        self.sp_ref_unit.setRange(1, 9999)
        self.sp_ref_unit.setPrefix("Unit #")
        self.sp_ref_unit.setValue(max(1, int(p.get("ref_unit", 1) or 1)))
        self.sp_ref_unit.setToolTip("步驟 2 所框選的「首顆單片 FOV」對應的板序片號（展開陣列與小板金點以此片為基準點）")
        self.sp_block_gap = QDoubleSpinBox()
        self.sp_block_gap.setRange(0.0, 500.0)
        self.sp_block_gap.setDecimals(3)
        self.sp_block_gap.setValue(float(p.get("block_gap_mm", 0.0) or 0.0))
        self.sp_block_gap.setSuffix(" mm")
        self.sp_block_gap.setToolTip("多 Block 且未框選 Block 固定元件時，各 Block 間額外跨距（已框選 Block 固定元件則優先依錨點精確定位）")
        g.addWidget(QLabel("基準單顆片號"), r, 0)
        g.addWidget(self.sp_ref_unit, r, 1)
        g.addWidget(QLabel("Block 額外間距"), r, 2)
        g.addWidget(self.sp_block_gap, r, 3)
        r += 1

        self.sp_rows = QSpinBox()
        self.sp_rows.setRange(1, 200)
        self.sp_rows.setValue(p["rows"])
        self.sp_cols = QSpinBox()
        self.sp_cols.setRange(1, 400)
        self.sp_cols.setValue(p["cols"])
        self.sp_cols.setToolTip("單 Block 時直接輸入 X 欄數；多 Block 時自動加總下方各 Block 的 X 排數（亦可輸入總數均分）")
        self.sp_cols.valueChanged.connect(self._on_total_cols_changed)
        g.addWidget(QLabel("列數 (Y)"), r, 0)
        g.addWidget(self.sp_rows, r, 1)
        g.addWidget(QLabel("欄數 (X 合計)"), r, 2)
        g.addWidget(self.sp_cols, r, 3)
        r += 1

        self.sp_blocks = QSpinBox()
        self.sp_blocks.setRange(1, 20)
        self.sp_blocks.setValue(p["blocks"])
        self.sp_blocks.valueChanged.connect(self._on_blocks_changed)
        g.addWidget(QLabel("Block 數"), r, 0)
        g.addWidget(self.sp_blocks, r, 1)
        hb_blk = QHBoxLayout()
        self.btn_pick_block = QPushButton("框選每個 Block 右下固定元件")
        self.btn_pick_block.setObjectName("PrimaryBtn")
        self.btn_pick_block.clicked.connect(self.start_pick_block_anchor)
        hb_blk.addWidget(self.btn_pick_block, 1)
        b_ba_clr = QPushButton("清除")
        b_ba_clr.clicked.connect(self.clear_block_anchors)
        hb_blk.addWidget(b_ba_clr)
        g.addLayout(hb_blk, r, 2, 1, 2)
        r += 1

        self.w_block_cols = QFrame()
        self.w_block_cols.setStyleSheet(
            "QFrame { background-color: #f8f9fa; border: 1px solid #d2e3fc; border-radius: 6px; }"
        )
        v_bc = QVBoxLayout(self.w_block_cols)
        v_bc.setContentsMargins(8, 5, 8, 6)
        v_bc.setSpacing(4)
        h_bch = QHBoxLayout()
        h_bch.setSpacing(6)
        self.lb_block_cols_hdr = QLabel("各 Block X 排數（由左至右，可設不同排數）：")
        self.lb_block_cols_hdr.setStyleSheet("color: #174ea6; font-weight: bold; border: none; background: transparent;")
        self.lb_block_cols_hdr.setWordWrap(True)
        h_bch.addWidget(self.lb_block_cols_hdr, 1)
        b_bc_eq = QPushButton("均分")
        b_bc_eq.setFixedHeight(22)
        b_bc_eq.setToolTip("將目前 X 合計欄數平均分配到每個 Block")
        b_bc_eq.clicked.connect(self._equalize_block_cols)
        h_bch.addWidget(b_bc_eq)
        v_bc.addLayout(h_bch)
        self.lay_block_cols = QGridLayout()
        self.lay_block_cols.setContentsMargins(0, 0, 0, 0)
        self.lay_block_cols.setSpacing(4)
        v_bc.addLayout(self.lay_block_cols)
        self.w_block_cols.setVisible(int(p["blocks"]) > 1)
        g.addWidget(self.w_block_cols, r, 0, 1, 4)
        r += 1

        self.lb_block_progress = QLabel("Block 進度：Block=1（可直接略過或框選固定元件）")
        self.lb_block_progress.setWordWrap(True)
        self.lb_block_progress.setStyleSheet(
            "background-color: #f1f3f4; color: #5f6368; border: 1px solid #dadce0; "
            "border-radius: 5px; padding: 4px 8px; font-weight: bold;"
        )
        g.addWidget(self.lb_block_progress, r, 0, 1, 4)
        r += 1

        self.lb_block_anchors = QLabel("Block 右下固定元件：尚未框選（若 Block=1 可略過）")
        self.lb_block_anchors.setObjectName("MutedLabel")
        self.lb_block_anchors.setWordWrap(True)
        g.addWidget(self.lb_block_anchors, r, 0, 1, 4)
        r += 1

        self.lb_pitch = QLabel("間距（由單顆 Pitch 展開或對角定位計算）：—")
        self.lb_pitch.setObjectName("MutedLabel")
        g.addWidget(self.lb_pitch, r, 0, 1, 4)
        r += 1

        self.cb_corner = QComboBox()
        self.cb_corner.addItems(["右下 RB", "左下 LB", "右上 RT", "左上 LT"])
        self.cb_dir = QComboBox()
        self.cb_dir.addItems(["先直排（欄）", "先橫排（列）"])
        g.addWidget(QLabel("起點角落"), r, 0)
        g.addWidget(self.cb_corner, r, 1)
        g.addWidget(QLabel("走向"), r, 2)
        g.addWidget(self.cb_dir, r, 3)
        r += 1

        self.ck_serp = QCheckBox("蛇行")
        self.ck_mirror = QCheckBox("鏡像（背面）")
        self.ck_blockc = QCheckBox("Block 連續編號")
        self.ck_blockc.setChecked(True)
        h_ck = QHBoxLayout()
        for ck in (self.ck_serp, self.ck_mirror, self.ck_blockc):
            h_ck.addWidget(ck)
        g.addLayout(h_ck, r, 0, 1, 4)
        r += 1

        self.ck_show_expanded_comps = QCheckBox("陣列同步展開單顆元件疊圖（依全板陣列／Pitch 與小板金點自動對齊全板）")
        self.ck_show_expanded_comps.setChecked(True)
        self.ck_show_expanded_comps.toggled.connect(lambda _=False: self.draw_units() if self.geo is not None else None)
        g.addWidget(self.ck_show_expanded_comps, r, 0, 1, 4)
        r += 1

        self.ed_skip = QLineEdit()
        self.ed_skip.setPlaceholderText("略過片號，逗號分隔，例：1,2,20")
        self.ed_skip.textChanged.connect(self._on_recipe_skip_edited)
        g.addWidget(QLabel("略過 unit"), r, 0)
        g.addWidget(self.ed_skip, r, 1, 1, 3)
        r += 1

        # 核心陣列展開按鈕列：單顆 Pitch 展開（含小板金點）＋ 框相鄰顆自動算 Pitch ＋ 手動對角定位
        h_exp = QHBoxLayout()
        h_exp.setSpacing(5)
        b_expand = QPushButton("依單顆 Pitch 展開陣列（含小板金點）")
        b_expand.setObjectName("SuccessBtn")
        b_expand.clicked.connect(self.expand_array_from_single_unit)
        h_exp.addWidget(b_expand, 2)
        b_adj = QPushButton("框相鄰顆算 Pitch")
        b_adj.setObjectName("PrimaryBtn")
        b_adj.setToolTip("在畫布上框選與基準單顆相鄰的下一顆 Unit，自動計算 Pitch X / Y 並立即展開陣列與小板金點")
        b_adj.clicked.connect(self.start_pick_adjacent_pitch)
        h_exp.addWidget(b_adj, 1)
        g.addLayout(h_exp, r, 0, 1, 4)
        r += 1

        b_diag = QPushButton("手動對角定位（備用：點左上片左上角 → 右下片右下角，自動反推 Pitch）")
        b_diag.clicked.connect(self.start_fb_box_pick)
        g.addWidget(b_diag, r, 0, 1, 4)
        v.addWidget(gb_panel)

        # 大板對位點學習（大板優先／小板備援／雙重校正）
        v.addWidget(
            self._build_align_layer_box(
                "panel",
                "大板對位金點學習（大板優先，吃不到自動用展開後的小板金點／支援雙重校正）",
                include_mode_selector=True,
                include_unit_selector=False,
            )
        )
        v.addStretch(1)
        return w

    def _build_align_layer_box(self, kind, title, include_mode_selector=False, include_unit_selector=False):
        gb = QGroupBox(title)
        vl = QVBoxLayout(gb)
        vl.setSpacing(6)
        if include_mode_selector:
            hm = QHBoxLayout()
            hm.addWidget(QLabel("對位校正策略"))
            self.cb_align_mode = QComboBox()
            for code, label in ALIGN_MODES:
                self.cb_align_mode.addItem(label, code)
            hm.addWidget(self.cb_align_mode, 1)
            vl.addLayout(hm)

        sp_unit_no = None
        sp_cad_x = None
        sp_cad_y = None
        cb_smd_mark = None
        if include_unit_selector:
            # 小板金點：精簡 2 列排版（避免撐寬左側面板出現水平捲軸）
            gu = QGridLayout()
            gu.setSpacing(4)
            sp_unit_no = QSpinBox()
            sp_unit_no.setRange(1, 9999)
            sp_unit_no.setPrefix("Unit #")
            sp_unit_no.setValue(1)
            sp_unit_no.setFixedWidth(92)
            sp_unit_no.setToolTip("指定此小板金點位在哪一個 Unit 片號之下，框選與測試皆以該 Unit 為基準，陣列展開時依單顆 Pitch 展至全板")
            sp_unit_no.valueChanged.connect(lambda _=0, k=kind: self._on_unit_mark_meta_changed(k))

            cb_smd_mark = QComboBox()
            cb_smd_mark.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
            cb_smd_mark.setMinimumContentsLength(10)
            cb_smd_mark.addItem("（尚未匯入含 Mark 的 SMD 檔）", None)
            b_imp_m = QPushButton("帶入")
            b_imp_m.setFixedWidth(52)
            b_imp_m.setToolTip("從 SMD 檔帶入所選 Mark 座標至目前小板金點")
            b_imp_m.clicked.connect(self.import_selected_smd_mark_to_unit)

            gu.addWidget(QLabel("所屬 Unit"), 0, 0)
            gu.addWidget(sp_unit_no, 0, 1)
            gu.addWidget(QLabel("SMD Mark"), 0, 2)
            h_sm = QHBoxLayout()
            h_sm.setContentsMargins(0, 0, 0, 0)
            h_sm.setSpacing(4)
            h_sm.addWidget(cb_smd_mark, 1)
            h_sm.addWidget(b_imp_m)
            gu.addLayout(h_sm, 0, 3, 1, 2)

            sp_cad_x = QDoubleSpinBox()
            sp_cad_x.setRange(-10000.0, 10000.0)
            sp_cad_x.setDecimals(3)
            sp_cad_x.setSuffix(" mm")
            sp_cad_x.setValue(0.0)
            sp_cad_x.valueChanged.connect(lambda _=0, k=kind: self._on_unit_mark_meta_changed(k))

            sp_cad_y = QDoubleSpinBox()
            sp_cad_y.setRange(-10000.0, 10000.0)
            sp_cad_y.setDecimals(3)
            sp_cad_y.setSuffix(" mm")
            sp_cad_y.setValue(0.0)
            sp_cad_y.valueChanged.connect(lambda _=0, k=kind: self._on_unit_mark_meta_changed(k))

            b_apply_xy = QPushButton("依座標定位")
            b_apply_xy.setToolTip("依小板金點座標 (X, Y) 直接於所屬 Unit 下層定位金點與搜尋框")
            b_apply_xy.clicked.connect(self.apply_unit_mark_from_coord)

            gu.addWidget(QLabel("座標 X"), 1, 0)
            gu.addWidget(sp_cad_x, 1, 1)
            gu.addWidget(QLabel("座標 Y"), 1, 2)
            gu.addWidget(sp_cad_y, 1, 3)
            gu.addWidget(b_apply_xy, 1, 4)
            gu.setColumnStretch(1, 1)
            gu.setColumnStretch(3, 1)
            vl.addLayout(gu)

        hl = QHBoxLayout()
        b_add = QPushButton("＋ 新增對位點")
        b_add.setObjectName("SmallMarkBtn")
        b_add.clicked.connect(lambda: self.align_add_mark(kind))
        hl.addWidget(b_add)
        b_all = QPushButton("全部測定")
        b_all.setObjectName("SuccessBtn")
        b_all.clicked.connect(lambda: self.align_test_all(kind, draw=True))
        hl.addWidget(b_all)
        lb_cnt = QLabel("已新增 1 個｜金點 0/1｜搜尋框 0/1")
        lb_cnt.setWordWrap(True)
        lb_cnt.setStyleSheet(
            "background-color: #f1f3f4; color: #3c4043; border: 1px solid #dadce0; "
            "border-radius: 5px; padding: 2px 7px; font-weight: bold;"
        )
        hl.addWidget(lb_cnt, 1)
        vl.addLayout(hl)

        if include_unit_selector:
            tb = QTableWidget(0, 7)
            tb.setHorizontalHeaderLabels(["對位點", "所屬 Unit", "金點座標／狀態", "搜尋框", "框對位點", "分數", "刪"])
            tb.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
            tb.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
            tb.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
            tb.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeToContents)
            tb.horizontalHeader().setSectionResizeMode(4, QHeaderView.Fixed)
            tb.setColumnWidth(4, 62)
            tb.horizontalHeader().setSectionResizeMode(5, QHeaderView.ResizeToContents)
            tb.horizontalHeader().setSectionResizeMode(6, QHeaderView.Fixed)
            tb.setColumnWidth(6, 32)
        else:
            tb = QTableWidget(0, 6)
            tb.setHorizontalHeaderLabels(["對位點", "金點狀態", "搜尋框", "框對位點", "分數", "刪"])
            tb.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
            tb.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
            tb.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeToContents)
            tb.horizontalHeader().setSectionResizeMode(3, QHeaderView.Fixed)
            tb.setColumnWidth(3, 62)
            tb.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeToContents)
            tb.horizontalHeader().setSectionResizeMode(5, QHeaderView.Fixed)
            tb.setColumnWidth(5, 32)
        tb.setFixedHeight(96)
        tb.setEditTriggers(QAbstractItemView.NoEditTriggers)
        tb.setSelectionBehavior(QAbstractItemView.SelectRows)
        tb.cellClicked.connect(lambda r, _c, k=kind: self._select_align_mark(k, r))
        vl.addWidget(tb)

        hb = QHBoxLayout()
        for txt, obj, fn in (
            ("框選搜尋框", "", lambda: self.start_align_pick(kind, "search")),
            ("RGB 自動測定", "", lambda: self.align_auto_rgb(kind)),
            ("測定此點", "", lambda: self.align_test_now(kind)),
        ):
            b = QPushButton(txt)
            if obj:
                b.setObjectName(obj)
            b.clicked.connect(fn)
            hb.addWidget(b)
        vl.addLayout(hb)

        g = QGridLayout()
        cb_rgb = QComboBox()
        for code, label in RGB_CHANNELS:
            cb_rgb.addItem(label, code)
        cb_rgb.currentIndexChanged.connect(lambda _=0, k=kind: self._refresh_align_preview(k))
        ck_bin = QCheckBox("啟用二極化")
        ck_bin.stateChanged.connect(lambda _=0, k=kind: self._refresh_align_preview(k))
        cb_bmode = QComboBox()
        for code, label in BIN_MODES:
            cb_bmode.addItem(label, code)
        cb_bmode.currentIndexChanged.connect(lambda _=0, k=kind: self._refresh_align_preview(k))
        sp_bthr = QSpinBox()
        sp_bthr.setRange(0, 255)
        sp_bthr.setValue(128)
        sp_bthr.valueChanged.connect(lambda _=0, k=kind: self._refresh_align_preview(k))
        sp_minsc = QDoubleSpinBox()
        sp_minsc.setRange(0.10, 0.99)
        sp_minsc.setSingleStep(0.05)
        sp_minsc.setDecimals(2)
        sp_minsc.setValue(0.70)

        g.addWidget(QLabel("RGB 光源通道"), 0, 0)
        g.addWidget(cb_rgb, 0, 1)
        g.addWidget(ck_bin, 0, 2)
        g.addWidget(cb_bmode, 0, 3)
        g.addWidget(QLabel("二極化門檻"), 1, 0)
        g.addWidget(sp_bthr, 1, 1)
        g.addWidget(QLabel("合格分數門檻"), 1, 2)
        g.addWidget(sp_minsc, 1, 3)
        vl.addLayout(g)

        hp = QHBoxLayout()
        lb_thumb = QLabel("樣板")
        lb_thumb.setObjectName("ThumbBox")
        lb_thumb.setFixedSize(56, 56)
        lb_thumb.setAlignment(Qt.AlignCenter)
        lb_info = QLabel("尚未學習對位點（至少 1 個，建議 2 個以上）")
        lb_info.setObjectName("MutedLabel")
        lb_info.setWordWrap(True)
        hp.addWidget(lb_thumb)
        hp.addWidget(lb_info, 1)
        vl.addLayout(hp)

        if not hasattr(self, "align_ui"):
            self.align_ui = {}
        self.align_ui[kind] = {
            "tb": tb, "lb_cnt": lb_cnt, "cb_rgb": cb_rgb, "ck_bin": ck_bin,
            "cb_bmode": cb_bmode, "sp_bthr": sp_bthr, "sp_minsc": sp_minsc,
            "lb_thumb": lb_thumb, "lb_info": lb_info,
            "sp_unit_no": sp_unit_no, "sp_cad_x": sp_cad_x, "sp_cad_y": sp_cad_y,
            "cb_smd_mark": cb_smd_mark, "has_unit_col": bool(include_unit_selector),
        }
        return gb

    # ---------- 程式建立子頁 2: 標準件（架構在程式下面：<程式>/golden/） ----------
    def _tab_golden(self):
        w = QWidget()
        w.setObjectName("TabPage")
        v = QVBoxLayout(w)
        v.setContentsMargins(8, 8, 8, 8)
        v.setSpacing(6)

        # 最上方：標準件處理進度示警列 + 引導前往 + 元件庫入口
        self.w_gold_progress = QWidget()
        self.w_gold_progress.setObjectName("GoldProgressCard")
        self.w_gold_progress.setStyleSheet(
            "QWidget#GoldProgressCard { background:#f8f9fa; border:1px solid #dadce0; border-radius:6px; }"
        )
        vp = QVBoxLayout(self.w_gold_progress)
        vp.setContentsMargins(10, 7, 10, 7)
        vp.setSpacing(5)

        self.lb_gold_progress = QLabel("尚未建立或載入標準件（建立後請逐顆確認或透過元件庫套用）")
        self.lb_gold_progress.setWordWrap(True)
        self.lb_gold_progress.setStyleSheet("border:none;background:transparent;font-weight:700;font-size:13px;color:#5f6368;")
        vp.addWidget(self.lb_gold_progress)

        hp_btn = QHBoxLayout()
        hp_btn.setSpacing(6)
        self.btn_goto_unprocessed = QPushButton("前往第一顆未處理（從最上列）")
        self.btn_goto_unprocessed.setObjectName("PrimaryBtn")
        self.btn_goto_unprocessed.setEnabled(False)
        self.btn_goto_unprocessed.clicked.connect(self.goto_first_unprocessed_ref)
        hp_btn.addWidget(self.btn_goto_unprocessed)

        self.btn_mark_processed = QPushButton("✓ 標記此顆已處理")
        self.btn_mark_processed.clicked.connect(self.mark_current_ref_processed)
        hp_btn.addWidget(self.btn_mark_processed)

        self.btn_open_comp_lib = QPushButton("元件庫（抓他程式同品名）")
        self.btn_open_comp_lib.setObjectName("SuccessBtn")
        self.btn_open_comp_lib.clicked.connect(self.open_component_library)
        hp_btn.addWidget(self.btn_open_comp_lib)
        vp.addLayout(hp_btn)
        v.addWidget(self.w_gold_progress)

        h = QHBoxLayout()
        h.addWidget(QLabel("首顆片號"))
        self.sp_gold_unit = QSpinBox()
        self.sp_gold_unit.setRange(1, 9999)
        self.sp_gold_unit.setValue(1)
        h.addWidget(self.sp_gold_unit)
        b_bg = QPushButton("建立標準件（存於程式下 golden/）")
        b_bg.setObjectName("SuccessBtn")
        b_bg.clicked.connect(self.request_build_golden)
        h.addWidget(b_bg)
        b_lg = QPushButton("載入標準件")
        b_lg.setObjectName("PrimaryBtn")
        b_lg.clicked.connect(lambda: self.load_golden(force_rescan=True))
        h.addWidget(b_lg)
        v.addLayout(h)

        h_snap = QHBoxLayout()
        h_snap.setSpacing(6)
        self.ck_auto_blob_snap = QCheckBox("建立時自動追色差圖塊對中（修正半截元件）")
        self.ck_auto_blob_snap.setChecked(True)
        self.ck_auto_blob_snap.setToolTip(
            "建立標準件時，自動於各元件 CAD 座標附近偵測 CIE Lab 色差圖塊，將偏位／裁到一半的元件拉回正中心並記錄偏移"
        )
        h_snap.addWidget(self.ck_auto_blob_snap, 1)
        self.btn_auto_snap_blobs = QPushButton("一鍵色差圖塊對中")
        self.btn_auto_snap_blobs.setToolTip("對目前已載入標準件的所有元件掃描座標附近色差圖塊，將半截元件拉正並重建主料")
        self.btn_auto_snap_blobs.clicked.connect(self.auto_snap_all_golden_blobs)
        h_snap.addWidget(self.btn_auto_snap_blobs)
        v.addLayout(h_snap)

        self.lb_goldinfo = QLabel("尚無標準件（路徑：<公用槽>/<程式名稱>/golden/）")
        self.lb_goldinfo.setObjectName("MutedLabel")
        self.lb_goldinfo.setWordWrap(True)
        v.addWidget(self.lb_goldinfo)

        self.tb_refs = QTableWidget(0, 5)
        self.tb_refs.setHorizontalHeaderLabels(["位號", "參考圖數", "特徵/PIN1", "規格／位置", "處理狀態"])
        self.tb_refs.horizontalHeader().setSectionResizeMode(3, QHeaderView.Stretch)
        self.tb_refs.setColumnWidth(0, 82)
        self.tb_refs.setColumnWidth(1, 64)
        self.tb_refs.setColumnWidth(2, 94)
        self.tb_refs.setColumnWidth(4, 84)
        self.tb_refs.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.tb_refs.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.tb_refs.setMinimumHeight(180)
        self.tb_refs.cellClicked.connect(self.show_ref)
        self.tb_refs.cellDoubleClicked.connect(lambda _r, _c: self.alt_from_image())
        v.addWidget(self.tb_refs, 1)

        # 代料檢視與移除統一收斂於「編輯元件」視窗（主料下方一排小圖）；保留隱藏元件以維持相容性
        self.lst_alt = QListWidget()
        self.lst_alt.hide()
        self.ed_partno = QLineEdit()
        self.ed_partno.hide()

        gb_alt = QGroupBox("元件編輯 ＆ 代料管理（點選上方位號後開啟編輯視窗，可於主料下方檢視／移除代料與調整品名規格）")
        va = QVBoxLayout(gb_alt)
        va.setContentsMargins(8, 6, 8, 6)
        va.setSpacing(6)

        h1 = QHBoxLayout()
        h1.setSpacing(6)
        h1.addWidget(QLabel("取自第幾片"))
        self.sp_alt_unit = QSpinBox()
        self.sp_alt_unit.setRange(1, 9999)
        self.sp_alt_unit.setValue(1)
        self.sp_alt_unit.setFixedWidth(74)
        h1.addWidget(self.sp_alt_unit)

        b_edit_comp = QPushButton("編輯此元件（加影像／檢視與移除代料／橘框・品名規格）")
        b_edit_comp.setObjectName("PrimaryBtn")
        b_edit_comp.clicked.connect(self.alt_from_image)
        h1.addWidget(b_edit_comp, 1)

        b_alt_file = QPushButton("從圖檔加代料")
        b_alt_file.clicked.connect(self.alt_from_file)
        h1.addWidget(b_alt_file)
        va.addLayout(h1)
        v.addWidget(gb_alt)

        gb_feat = QGroupBox("特徵點 / PIN1 比對管理（選取上方位號後操作，比對時逐一驗證）")
        vf = QVBoxLayout(gb_feat)
        self.lst_feat = QListWidget()
        self.lst_feat.setViewMode(QListWidget.IconMode)
        self.lst_feat.setIconSize(QSize(64, 64))
        self.lst_feat.setFixedHeight(104)
        self.lst_feat.setResizeMode(QListWidget.Adjust)
        vf.addWidget(self.lst_feat)

        hf = QHBoxLayout()
        b_add_feat = QPushButton("框選特徵點 / PIN1（浮動視窗）")
        b_add_feat.setObjectName("PrimaryBtn")
        b_add_feat.clicked.connect(self.open_feature_editor)
        hf.addWidget(b_add_feat)
        b_del_feat = QPushButton("刪除選取特徵點")
        b_del_feat.setObjectName("DangerBtn")
        b_del_feat.clicked.connect(self.delete_ref_feature)
        hf.addWidget(b_del_feat)
        vf.addLayout(hf)
        v.addWidget(gb_feat)
        return w


    # ---------- 程式建立子頁 3: 全板切圖（獨立分頁：支援匯入來源檔自動開啟指定程式並切指定座標） ----------
    def _tab_fullboard_crop(self):
        w = QWidget()
        w.setObjectName("TabPage")
        v = QVBoxLayout(w)
        v.setContentsMargins(8, 8, 8, 8)
        v.setSpacing(8)

        gb_src = QGroupBox("① 指定程式 ＆ 來源座標／位號篩選檔（留空切全板；匯入來源檔可自動開程式並切指定點位）")
        vs = QVBoxLayout(gb_src)
        h_pr = QHBoxLayout()
        self.lb_fbcrop_prog = QLabel("目前程式：尚未開啟")
        self.lb_fbcrop_prog.setObjectName("MutedLabel")
        self.lb_fbcrop_prog.setWordWrap(True)
        h_pr.addWidget(self.lb_fbcrop_prog, 1)
        self.ck_fb_auto_open = QCheckBox("來源檔含程式欄時自動開啟")
        self.ck_fb_auto_open.setChecked(True)
        h_pr.addWidget(self.ck_fb_auto_open)
        vs.addLayout(h_pr)

        hs = QHBoxLayout()
        self.ed_fb_target_src = DropLine("拖入或貼上來源檔（支援 Program / Name / Global_X / Global_Y，留空切全板）", expect="file")
        self.ed_fb_target_src.dropped.connect(self.load_fb_target_source)
        self.ed_fb_target_src.returnPressed.connect(lambda: self.load_fb_target_source(self.ed_fb_target_src.text()))
        hs.addWidget(self.ed_fb_target_src, 1)
        b_tp = QPushButton("選來源檔")
        b_tp.setObjectName("PrimaryBtn")
        b_tp.clicked.connect(self.pick_fb_target_source)
        hs.addWidget(b_tp)
        b_tc = QPushButton("清空")
        b_tc.clicked.connect(self.clear_fb_target_source)
        hs.addWidget(b_tc)
        vs.addLayout(hs)

        self.lb_fb_target_info = QLabel("目前模式：全板所有座標點位皆切圖")
        self.lb_fb_target_info.setObjectName("MutedLabel")
        self.lb_fb_target_info.setWordWrap(True)
        vs.addWidget(self.lb_fb_target_info)

        self.tb_fb_targets = QTableWidget(0, 4)
        self.tb_fb_targets.setHorizontalHeaderLabels(["來源程式", "指定位號", "座標 (mm)", "命中狀態"])
        self.tb_fb_targets.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.tb_fb_targets.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.tb_fb_targets.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeToContents)
        self.tb_fb_targets.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeToContents)
        self.tb_fb_targets.setFixedHeight(160)
        self.tb_fb_targets.setEditTriggers(QAbstractItemView.NoEditTriggers)
        vs.addWidget(self.tb_fb_targets)
        v.addWidget(gb_src)

        gb_crop = QGroupBox("② 執行最終切圖（純影像輸出 + 總覽圖 + CSV）")
        vc = QVBoxLayout(gb_crop)
        hc = QHBoxLayout()
        hc.addWidget(QLabel("切圖擴邊"))
        self.sp_fb_pad = QDoubleSpinBox()
        self.sp_fb_pad.setRange(0.0, 5.0)
        self.sp_fb_pad.setDecimals(2)
        self.sp_fb_pad.setValue(0.30)
        self.sp_fb_pad.setSuffix(" mm")
        hc.addWidget(self.sp_fb_pad)
        hc.addStretch(1)
        vc.addLayout(hc)
        b_go = QPushButton("直接執行最終切圖（輸出影像小圖 + 總覽圖 + CSV）")
        b_go.setObjectName("SuccessBtn")
        b_go.clicked.connect(self.run_fullboard_crop)
        vc.addWidget(b_go)
        self.lb_fb_crop = QLabel("—")
        self.lb_fb_crop.setObjectName("MutedLabel")
        self.lb_fb_crop.setWordWrap(True)
        vc.addWidget(self.lb_fb_crop)
        v.addWidget(gb_crop)
        v.addStretch(1)
        return w

    # ---------- 程式建立子頁 4: NG 切圖 ----------
    def _tab_ng(self):
        w = QWidget()
        w.setObjectName("TabPage")
        v = QVBoxLayout(w)
        v.setContentsMargins(8, 8, 8, 8)
        v.setSpacing(6)
        h = QHBoxLayout()
        self.ed_ng = DropLine("拖入或貼上 NG 清單路徑（csv/txt/xlsx，自動讀取）", expect="file")
        self.ed_ng.dropped.connect(self.load_ng)
        self.ed_ng.returnPressed.connect(lambda: self.load_ng(self.ed_ng.text()))
        h.addWidget(self.ed_ng, 1)
        b = QPushButton("選檔")
        b.clicked.connect(self.pick_ng)
        h.addWidget(b)
        v.addLayout(h)
        self.lb_nginfo = QLabel("尚未載入 NG 清單")
        self.lb_nginfo.setObjectName("MutedLabel")
        v.addWidget(self.lb_nginfo)
        h = QHBoxLayout()
        self.cb_ng_unit, self.cb_ng_comp, self.cb_ng_bar = QComboBox(), QComboBox(), QComboBox()
        for lbl, cb in (("片號欄", self.cb_ng_unit), ("元件名欄", self.cb_ng_comp), ("條號欄", self.cb_ng_bar)):
            h.addWidget(QLabel(lbl))
            h.addWidget(cb, 1)
        v.addLayout(h)
        self.tb_map = QTableWidget(0, 2)
        self.tb_map.setHorizontalHeaderLabels(["Compname", "REFDES"])
        self.tb_map.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        v.addWidget(self.tb_map, 1)
        h = QHBoxLayout()
        for txt, fn in (("新增列", lambda: self.tb_map.insertRow(self.tb_map.rowCount())),
                        ("刪除列", self._map_delete_selected), ("自動建議", self.auto_map),
                        ("存入 recipe", self.map_to_recipe), ("另存 CSV", self.map_export), ("匯入 CSV", self.map_import)):
            b = QPushButton(txt)
            b.clicked.connect(fn)
            h.addWidget(b)
        v.addLayout(h)
        b_crop = QPushButton("依 NG 清單切圖（輸出總覽圖到 results）")
        b_crop.setObjectName("PrimaryBtn")
        b_crop.clicked.connect(self.ng_crop)
        v.addWidget(b_crop)
        return w

    # ======================================================================
    #  依 Device / BD / 機型 / 製程 / 製程種類 五段搜尋與模糊排序下拉
    # ======================================================================

    def _program_search_criteria(self):
        dq = self.ed_find_device.text().strip() if hasattr(self, "ed_find_device") else ""
        bq = self.ed_find_bd.text().strip() if hasattr(self, "ed_find_bd") else ""
        mq = (self.cb_find_model.currentData() or "") if hasattr(self, "cb_find_model") else ""
        pq = (self.cb_find_proc.currentData() or "") if hasattr(self, "cb_find_proc") else ""
        tq = (self.cb_find_type.currentData() or "") if hasattr(self, "cb_find_type") else ""
        return dq, bq, mq, pq, tq

    def _filtered_programs(self):
        dq, bq, mq, pq, tq = self._program_search_criteria()
        if not (dq or bq or mq or pq or tq):
            return list(self.all_programs)
        return filter_programs_by_segments(
            self.all_programs,
            device_q=dq, bd_q=bq, machine_model=mq, process=pq, process_type=tq,
            machine_models=self.machine_models, processes=self.processes, process_types=self.process_types,
        )

    def _apply_program_segment_filter(self, auto_select=False, keep_text=None, show_popup=False):
        dq, bq, mq, pq, tq = self._program_search_criteria()
        has_filter = bool(dq or bq or mq or pq or tq)
        matched = self._filtered_programs()
        if auto_select:
            locked = self._locked_compare_program()
            first_open = next((p for p in matched if not (locked and p == locked)), None)
            chosen_txt = first_open if first_open is not None else ("" if has_filter else keep_text)
            self._populate_program_combo(matched, keep_text=chosen_txt if chosen_txt else None)
        else:
            if not has_filter and keep_text:
                ranked = fuzzy_rank_programs(self._clean_program_label(keep_text), matched, keep_all=True)
                self._populate_program_combo(ranked, keep_text=keep_text)
            else:
                self._populate_program_combo(matched, keep_text=keep_text if keep_text else None)
        if hasattr(self, "lb_prog_cnt"):
            if has_filter:
                self.lb_prog_cnt.setText(f"符合程式（{len(matched)}/{len(self.all_programs)} 支）")
            else:
                self.lb_prog_cnt.setText(f"程式名稱（{len(self.all_programs)} 支）")
        if show_popup and matched:
            self.cb_program.setFocus()
            self.cb_program.showPopup()
        return matched

    def _clear_program_segment_filter(self):
        for w in (getattr(self, "ed_find_device", None), getattr(self, "ed_find_bd", None)):
            if w is not None:
                w.blockSignals(True)
                w.clear()
                w.blockSignals(False)
        for cb in (getattr(self, "cb_find_model", None), getattr(self, "cb_find_proc", None), getattr(self, "cb_find_type", None)):
            if cb is not None:
                cb.blockSignals(True)
                cb.setCurrentIndex(0)
                cb.blockSignals(False)
        self._apply_program_segment_filter(auto_select=False, keep_text=self.loaded_program_name or None)

    def _on_program_fuzzy_edited(self, text):
        base_pool = self._filtered_programs()
        ranked = fuzzy_rank_programs(self._clean_program_label(text), base_pool, keep_all=True)
        ed = self.cb_program.lineEdit()
        cursor_pos = ed.cursorPosition()
        self._populate_program_combo(ranked, keep_text=text)
        ed.setCursorPosition(cursor_pos)
        if text.strip() and ranked:
            self.cb_program.showPopup()

    def open_program_dropdown(self):
        self.refresh_bd(silent=True)
        cur_txt = self.cb_program.currentText().strip()
        items = self._apply_program_segment_filter(auto_select=False, keep_text=cur_txt if cur_txt else None)
        if not items:
            dq, bq, mq, pq, tq = self._program_search_criteria()
            if dq or bq or mq or pq or tq:
                self.notify("info", "查無符合目前篩選條件（Device / BD / 機型 / 製程 / 製程種類）的程式，可點「清除篩選」檢視全部")
            else:
                self.notify("info", "目前公用槽尚無已儲存程式（請確認上方公用槽根目錄）")
            return
        self.cb_program.setFocus()
        self.cb_program.showPopup()

    # ======================================================================
    #  審核／異常／代料 Log 紀錄面板
    # ======================================================================

    def record_audit(self, event_type, unit_ref, detail, image_name=None):
        rec = append_audit_event(self.root(), self.bd(), {
            "image": image_name if image_name is not None else os.path.basename(self.img_path),
            "event": event_type,
            "target": unit_ref,
            "detail": detail,
            "machine": self.ed_machine.text().strip(),
        })
        self.audit_events.insert(0, rec)
        self._render_audit_table()

    def refresh_audit_log_view(self):
        self.audit_events = load_audit_events(self.root(), limit=400)
        self._render_audit_table()

    def _render_audit_table(self):
        kw = self.ed_log_filter.text().strip().lower()
        ev_filter = self.cb_log_type.currentText()
        self.tb_audit.setRowCount(0)
        for ev in self.audit_events:
            if ev_filter != "全部事件" and ev.get("event") != ev_filter:
                continue
            blob = " ".join(str(ev.get(k, "")) for k in ("program", "image", "event", "target", "detail", "machine")).lower()
            if kw and kw not in blob:
                continue
            r = self.tb_audit.rowCount()
            self.tb_audit.insertRow(r)
            vals = [
                ev.get("t", ""), ev.get("program", ""), ev.get("image", ""),
                ev.get("event", ""), ev.get("target", ""), ev.get("detail", ""), ev.get("machine", "")
            ]
            for c, v in enumerate(vals):
                it = QTableWidgetItem(str(v))
                if c == 3:
                    col = {
                        "比對異常": "#c5221f", "覆判NG": "#c5221f", "覆判OK": "#137333",
                        "加入代料": "#1a73e8", "多光源二次檢": "#1a73e8", "加入特徵點": "#0b8043",
                    }.get(v, "#3c4043")
                    it.setForeground(QBrush(QColor(col)))
                self.tb_audit.setItem(r, c, it)

    # ======================================================================
    #  目錄架構（標準件、對位樣板、結果皆位於 <程式名稱>/ 之下）
    # ======================================================================

    def root(self):
        return normalize_file_path(self.ed_root.text())

    def program_parts(self):
        return (
            sanitize_segment(self.ed_device.text()),
            sanitize_segment(self.ed_bd.text()) if hasattr(self, "ed_bd") else "",
            sanitize_segment(self.cb_machine_model.currentText()),
            sanitize_segment(self.cb_process.currentText()),
            sanitize_segment(self.cb_process_type.currentText()),
        )

    def bd(self):
        d, b, m, p, t = self.program_parts()
        composed = compose_program_name(d, m, p, t, bd_code=b)
        if composed:
            return composed
        return sanitize_segment(self._clean_program_label(self.cb_program.currentText()))

    def bd_dir(self, create=True):
        r, name = self.root(), self.bd()
        if not r or not name:
            return ""
        d = os.path.join(r, name)
        if create:
            os.makedirs(d, exist_ok=True)
        return d

    def prog_sub_dir(self, sub, create=True):
        """標準件、對位樣板、比對結果皆直接放在 <公用槽>/<程式名稱>/<sub>/ 之下。"""
        bdir = self.bd_dir(create=create)
        if not bdir:
            return ""
        d = os.path.join(bdir, sub)
        if create:
            os.makedirs(d, exist_ok=True)
        return d

    def golden_dir(self, create=True):
        """標準件路徑：<程式名稱>/golden/（讀取時相容舊版 <程式名稱>/<機台>/golden/）。"""
        d = self.prog_sub_dir("golden", create=create)
        if not create and d and not os.path.isfile(os.path.join(d, "golden.json")):
            bdir = self.bd_dir(create=False)
            m = sanitize_segment(self.ed_machine.text()) or "machine"
            legacy = os.path.join(bdir, m, "golden") if bdir else ""
            if legacy and os.path.isfile(os.path.join(legacy, "golden.json")):
                return legacy
        return d

    def align_dir(self, create=True):
        d = self.prog_sub_dir("align", create=create)
        if not create and d and not os.path.isdir(d):
            bdir = self.bd_dir(create=False)
            m = sanitize_segment(self.ed_machine.text()) or "machine"
            legacy = os.path.join(bdir, m, "align") if bdir else ""
            if legacy and os.path.isdir(legacy):
                return legacy
        return d

    def results_dir(self, create=True):
        return self.prog_sub_dir("results", create=create)

    # ======================================================================
    #  拖曳、通知、選項維護
    # ======================================================================

    def _handle_dropped_file(self, path):
        p = normalize_file_path(path)
        if not p:
            return
        if os.path.isdir(p):
            self.ed_root.set_path_silently(p)
            self.refresh_bd()
            return
        ext = os.path.splitext(p)[1].lower()
        if ext in IMG_EXTS:
            self.load_image(p)
        elif ext in TABULAR_EXTS:
            if self.stack.currentIndex() == 1:
                idx = self.prog_tabs.currentIndex()
                if idx == 2:
                    self.ed_fb_target_src.set_path_silently(p)
                    self.load_fb_target_source(p)
                elif idx == 3:
                    self.ed_ng.set_path_silently(p)
                    self.load_ng(p)
                else:
                    # 程式建立分頁（Tab 0）：自動判別 ① SMD BOM 檔（如 SMD_Import.xlsx） ② 全板 CAD（Global_X/Y） ③ 單顆座標檔
                    if is_smd_bom_file(p):
                        self.ed_smd_bom.set_path_silently(p)
                        self.load_smd_bom(p)
                    else:
                        is_fb = (ext == ".smd")
                        if not is_fb:
                            try:
                                hdr_lines = read_tabular_lines(p)[:10]
                                flat = " ".join(" ".join(norm_header(c) for c in row) for row in hdr_lines)
                                if "GLOBALX" in flat or "GLOBALY" in flat or "OBBL" in flat:
                                    is_fb = True
                            except Exception:
                                pass
                        if is_fb:
                            self.ed_fb_coord.set_path_silently(p)
                            self.load_fullboard_coords(p)
                        else:
                            self.ed_coord.set_path_silently(p)
                            self.load_coords(p)
            else:
                self.ed_coord.set_path_silently(p)
                self.load_coords(p)

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls() or e.mimeData().hasText():
            e.acceptProposedAction()

    def dragMoveEvent(self, e):
        if e.mimeData().hasUrls() or e.mimeData().hasText():
            e.acceptProposedAction()

    def dropEvent(self, e):
        p = extract_path_from_mime(e.mimeData())
        if p:
            e.acceptProposedAction()
            self._handle_dropped_file(p)

    def notify(self, level, msg):
        self.banner.notify(level, msg)
        self.logmsg(msg)

    def logmsg(self, s):
        self.log.append(time.strftime("%H:%M:%S ") + str(s))

    def _update_program_preview(self):
        d, b, m, p, t = self.program_parts()
        full = compose_program_name(d, m, p, t, bd_code=b)
        self.lb_prog_preview.setText("程式名稱：" + full if full else "程式名稱：尚未填寫 Device")
        if hasattr(self, "lb_fbcrop_prog"):
            self.lb_fbcrop_prog.setText(
                f"目前程式：{full}（未來可由來源檔自動對應開啟指定程式）" if full
                else "目前程式：尚未開啟（未來可由來源檔自動對應開啟指定程式）"
            )

    def _on_machine_changed(self):
        mach = self.recipe.get("machines", {}).get(self.ed_machine.text().strip())
        if mach and self.img is not None:
            self.apply_machine(mach)

    def _sync_option_widgets(self):
        cur_m = self.cb_machine_model.currentText()
        cur_p, cur_t = self.cb_process.currentText(), self.cb_process_type.currentText()
        for w in (self.cb_machine_model, self.cb_process, self.cb_process_type):
            w.blockSignals(True)
        self.cb_machine_model.clear()
        self.cb_machine_model.addItems(self.machine_models)
        if cur_m in self.machine_models:
            self.cb_machine_model.setCurrentText(cur_m)
        self.cb_process.clear()
        self.cb_process.addItems(self.processes)
        if cur_p in self.processes:
            self.cb_process.setCurrentText(cur_p)
        self.cb_process_type.clear()
        self.cb_process_type.addItems(self.process_types)
        if cur_t in self.process_types:
            self.cb_process_type.setCurrentText(cur_t)
        for w in (self.cb_machine_model, self.cb_process, self.cb_process_type):
            w.blockSignals(False)
        self.lst_opt_model.clear()
        self.lst_opt_model.addItems(self.machine_models)
        self.lst_opt_proc.clear()
        self.lst_opt_proc.addItems(self.processes)
        self.lst_opt_type.clear()
        self.lst_opt_type.addItems(self.process_types)
        for cb_f, opts_f in (
            (getattr(self, "cb_find_model", None), self.machine_models),
            (getattr(self, "cb_find_proc", None), self.processes),
            (getattr(self, "cb_find_type", None), self.process_types),
        ):
            if cb_f is None:
                continue
            prev_val = cb_f.currentData() or ""
            cb_f.blockSignals(True)
            cb_f.clear()
            cb_f.addItem("全部", "")
            for opt_v in opts_f:
                cb_f.addItem(opt_v, opt_v)
            idx_v = cb_f.findData(prev_val) if prev_val else 0
            cb_f.setCurrentIndex(idx_v if idx_v >= 0 else 0)
            cb_f.blockSignals(False)
        self._update_program_preview()

    def _persist_options(self):
        paths = save_program_options(
            self.processes, self.process_types,
            machine_models=self.machine_models,
            root_dir=self.root(),
            updated_by=self.ed_machine.text().strip(),
        )
        self.lb_opt_path.setText("設定已存：" + " ｜ ".join(paths) if paths else "設定來源：記憶體")
        self._sync_option_widgets()

    def _opt_target(self, kind):
        if kind == "machine_model":
            return self.machine_models, self.lst_opt_model, self.ed_opt_model, DEFAULT_MACHINE_MODELS, "機型"
        if kind == "process":
            return self.processes, self.lst_opt_proc, self.ed_opt_proc, DEFAULT_PROCESSES, "製程"
        return self.process_types, self.lst_opt_type, self.ed_opt_type, DEFAULT_PROCESS_TYPES, "製程種類"

    def opt_add(self, kind):
        items, lst, ed, _, label = self._opt_target(kind)
        val = sanitize_segment(ed.text())
        if not val or val in items:
            self.notify("warn", f"{label}名稱空白或已存在")
            return
        items.append(val)
        ed.clear()
        self._persist_options()
        lst.setCurrentRow(len(items) - 1)
        self.notify("ok", f"已新增{label}：{val}")

    def opt_rename(self, kind):
        items, lst, ed, _, label = self._opt_target(kind)
        row = lst.currentRow()
        val = sanitize_segment(ed.text())
        if row < 0 or not val or (val in items and items[row] != val):
            self.notify("warn", f"請先選取{label}並輸入有效不重複名稱")
            return
        old = items[row]
        items[row] = val
        self._persist_options()
        lst.setCurrentRow(row)
        self.notify("ok", f"已修改{label}：{old} → {val}")

    def opt_move(self, kind, delta):
        items, lst, _, _, _ = self._opt_target(kind)
        row = lst.currentRow()
        t = row + delta
        if 0 <= row < len(items) and 0 <= t < len(items):
            items[row], items[t] = items[t], items[row]
            self._persist_options()
            lst.setCurrentRow(t)

    def opt_delete(self, kind):
        items, lst, _, _, label = self._opt_target(kind)
        row = lst.currentRow()
        if row < 0 or len(items) <= 1:
            self.notify("warn", f"{label}至少保留 1 個項目")
            return
        val = items[row]

        def do_del():
            if val in items and len(items) > 1:
                items.remove(val)
                self._persist_options()
                self.notify("ok", f"已刪除{label}：{val}")

        self.banner.ask_confirm(f"確定刪除{label}「{val}」？", do_del, "確認刪除")

    def opt_reset(self, kind):
        items, _, _, defaults, label = self._opt_target(kind)

        def do_reset():
            items[:] = list(defaults)
            self._persist_options()
            self.notify("ok", f"已將{label}重設為預設值")

        self.banner.ask_confirm(f"確定將{label}重設為預設清單？", do_reset, "確認重設")

    # ======================================================================
    #  第 1~4 層 Recipe、Teach-in、多點對位、全板對位（沿用 v3.0 精準核心）
    # ======================================================================

    def cal_add_row(self):
        next_axis = "X" if not any(m.get("axis") == "X" for m in self.measures) else ("Y" if not any(m.get("axis") == "Y" for m in self.measures) else "X")
        self.measures.append({"axis": next_axis, "dx": 0.0, "dy": 0.0, "px": 0.0, "mm": None, "x0": 0.0, "y0": 0.0, "x1": 0.0, "y1": 0.0})
        self._rebuild_cal_table()
        self.tb_cal.selectRow(len(self.measures) - 1)
        self.notify("info", f"已新增第 {len(self.measures)} 列比例尺定義（{next_axis} 軸）")

    def _rebuild_cal_table(self):
        self.tb_cal.setRowCount(0)
        for idx, m in enumerate(self.measures):
            r = self.tb_cal.rowCount()
            self.tb_cal.insertRow(r)
            self.tb_cal.setRowHeight(r, 30)
            cb_ax = QComboBox()
            cb_ax.addItems(["X", "Y"])
            cb_ax.setCurrentText(m.get("axis", "X"))
            cb_ax.currentTextChanged.connect(lambda val, i=idx: self._on_cal_axis_changed(i, val))
            self.tb_cal.setCellWidget(r, 0, cb_ax)

            btn = QPushButton("標註")
            btn.setObjectName("SmallMarkBtn")
            btn.clicked.connect(lambda _=False, i=idx: self.start_measure_row(i))
            self.tb_cal.setCellWidget(r, 1, btn)

            px = float(m.get("px", 0.0)) or math.hypot(float(m.get("dx", 0.0)), float(m.get("dy", 0.0)))
            m["px"] = px
            it_px = QTableWidgetItem(("%.1f px%s" % (px, " ⚠短" if px < 150 else "")) if px > 0 else "尚未標註")
            if 0 < px < 150:
                it_px.setForeground(QBrush(QColor("#c5221f")))
            self.tb_cal.setItem(r, 2, it_px)

            ed_mm = QLineEdit("" if m.get("mm") is None else f"{m['mm']:g}")
            ed_mm.setPlaceholderText("實際 mm")
            ed_mm.textChanged.connect(lambda text, i=idx: self._on_cal_mm_changed(i, text))
            self.tb_cal.setCellWidget(r, 3, ed_mm)

            um_txt = "%.2f" % (float(m["mm"]) * 1000.0 / px) if (px > 0 and m.get("mm") and float(m["mm"]) > 0) else "—"
            self.tb_cal.setItem(r, 4, QTableWidgetItem(um_txt))
        self.cal_recalc(redraw=False)

    def _on_cal_axis_changed(self, idx, val):
        if 0 <= idx < len(self.measures):
            self.measures[idx]["axis"] = val
            self.cal_recalc(redraw=True)

    def _on_cal_mm_changed(self, idx, text):
        if not (0 <= idx < len(self.measures)):
            return
        s = text.strip()
        try:
            self.measures[idx]["mm"] = float(s) if s and float(s) > 0 else None
        except Exception:
            self.measures[idx]["mm"] = None
        m = self.measures[idx]
        px = float(m.get("px", 0.0))
        it = self.tb_cal.item(idx, 4)
        if it is not None:
            it.setText("%.2f" % (m["mm"] * 1000.0 / px) if (px > 0 and m.get("mm")) else "—")
        self.cal_recalc(redraw=True)

    def start_measure_row(self, idx):
        if self.img is None:
            self.notify("warn", "請先載入 AOI 大圖")
            return
        if not (0 <= idx < len(self.measures)):
            return
        self._active_measure_row = idx
        self.tb_cal.selectRow(idx)
        self.view.start_pick("measure")
        self.notify("info", f"比例尺標註（第 {idx + 1} 列 {self.measures[idx].get('axis', 'X')} 軸）：請在右側大圖拉線（重拉自動清除舊線）")

    def cal_recalc(self, redraw=True):
        res = solve_scale(self.measures)
        if res is None:
            if not self.teach_anchors or len(self.teach_anchors) < 2:
                self.ppm_x = self.ppm_y = None
                self.ppm_is_preview = False
                self.lb_cal.setText("尚未手動定義比例尺（可略過，直接用上方首顆呼吸框拖曳 2～3 顆自動解算 Pixel）")
            return
        self.ppm_x, self.ppm_y, note = res
        self.ppm_is_preview = False
        txt = f"比例尺：X {1000/self.ppm_x:.3f} um/px、Y {1000/self.ppm_y:.3f} um/px" + (f"｜{note}" if note else "")
        self.lb_cal.setText(txt)
        if self.teach_unit_rect is not None:
            _, _, wpx, hpx = self.teach_unit_rect
            self.sp_uw.setValue(wpx / self.ppm_x)
            self.sp_uh.setValue(hpx / self.ppm_y)
            if self.teach_anchors:
                self.recompute_teach_in(redraw=False, announce=False)
        if redraw and self.geo is not None:
            self.rebuild_geo(quiet=True)
            if self.geo is not None:
                self.draw_units()

    def cal_delete(self):
        r = self.tb_cal.currentRow()
        if 0 <= r < len(self.measures):
            self.measures.pop(r)
            self.view.clear_measure_line()
            self._rebuild_cal_table()

    def cal_clear(self):
        self.measures.clear()
        self.view.clear_measure_line()
        self._rebuild_cal_table()

    def pick_smd_bom(self):
        p, _ = QFileDialog.getOpenFileName(self, "匯入 SMD 檔（BOM／打件與 Pin1 清單）", "", "SMD 檔 (*.xlsx *.xls *.xlsm *.csv *.txt *.tsv *.smd);;所有 (*)")
        if p:
            self.ed_smd_bom.set_path_silently(p)
            self.load_smd_bom(p)

    def _rebuild_smd_type_combo(self, smd_types, selected=""):
        if not hasattr(self, "cb_smd_type"):
            return
        self.cb_smd_type.blockSignals(True)
        self.cb_smd_type.clear()
        self.cb_smd_type.addItem("全部", "")
        for st in (smd_types or []):
            self.cb_smd_type.addItem(str(st), str(st))
        idx = self.cb_smd_type.findData(selected) if selected else -1
        if idx >= 0:
            self.cb_smd_type.setCurrentIndex(idx)
        elif len(smd_types or []) == 1:
            self.cb_smd_type.setCurrentIndex(1)
        else:
            self.cb_smd_type.setCurrentIndex(0)
        self.cb_smd_type.blockSignals(False)

    def _active_smd_ref_map(self):
        if not self.smd_bom:
            return {}
        sel = self.cb_smd_type.currentData() if hasattr(self, "cb_smd_type") else ""
        if sel and sel in self.smd_bom.get("by_type", {}):
            return self.smd_bom["by_type"][sel]
        return self.smd_bom.get("all_refs", {})

    def _apply_smd_bom_to_coords(self, announce=False):
        c = self.recipe["coords"]
        raw_rows = c.get("raw_rows")
        if raw_rows is None:
            raw_rows = [dict(r) for r in c.get("rows", [])]
            if raw_rows:
                c["raw_rows"] = raw_rows

        if not self.smd_bom:
            if raw_rows:
                c["rows"] = [dict(r) for r in raw_rows]
            if hasattr(self, "lb_smd_info"):
                self.lb_smd_info.setText("SMD 檔：尚未匯入（匯入後自動區分 SMD_SUB1/SUB2、過濾不打件 NC 並標記 Pin1 必檢元件）")
                self.lb_smd_info.setStyleSheet("")
            return

        ref_map = self._active_smd_ref_map()
        sel_type = self.cb_smd_type.currentData() if hasattr(self, "cb_smd_type") else ""
        sel_label = sel_type or "全部"
        filter_nc = self.ck_smd_filter_nc.isChecked() if hasattr(self, "ck_smd_filter_nc") else True
        bom_mounted = {rf: m for rf, m in ref_map.items() if m.get("required", True)}
        pin1_refs = [rf for rf, m in bom_mounted.items() if m.get("need_pin1")]

        nc_refs = []
        active_rows = []
        matched_cnt = 0
        for r in raw_rows:
            rf = r["ref"]
            m = bom_mounted.get(rf)
            item = dict(r)
            if m is not None:
                matched_cnt += 1
                item["spec"] = m.get("spec", "")
                item["smd_type"] = m.get("smd_type", "")
                item["pin1_pn"] = m.get("pin1_pn", "")
                item["need_pin1"] = bool(m.get("need_pin1", False))
                item["is_nc"] = False
                active_rows.append(item)
            else:
                nc_refs.append(rf)
                if not filter_nc:
                    item["spec"] = ""
                    item["smd_type"] = ""
                    item["pin1_pn"] = ""
                    item["need_pin1"] = False
                    item["is_nc"] = True
                    active_rows.append(item)

        if raw_rows:
            c["rows"] = active_rows
            nc_preview = ", ".join(nc_refs[:6]) + ("..." if len(nc_refs) > 6 else "")
            nc_txt = (
                f"｜{'已過濾' if filter_nc else '標記'} NC 不打件 {len(nc_refs)} 顆（{nc_preview}）"
                if nc_refs else "｜無 NC 不打件"
            )
            missing_in_coord = sorted(set(bom_mounted.keys()) - {r["ref"] for r in raw_rows})
            miss_txt = f"｜⚠ 座標缺漏 {len(missing_in_coord)} 顆" if missing_in_coord else ""
            info_txt = f"SMD（{sel_label}）：打件 {matched_cnt}/{len(bom_mounted)} 顆{nc_txt}｜Pin1 必檢 {len(pin1_refs)} 顆{miss_txt}"
            self.lb_smd_info.setText(info_txt)
            self.lb_smd_info.setStyleSheet("color: #137333; font-weight: bold;" if not missing_in_coord else "color: #b06000; font-weight: bold;")
            self.lb_coordinfo.setText(
                f"座標檔原始 {len(raw_rows)} 顆 → 目前啟用 {len(active_rows)} 顆（SMD 面別 {sel_label}，含 Pin1 必檢 {sum(1 for x in active_rows if x.get('need_pin1'))} 顆）"
            )
        else:
            info_txt = f"SMD（{sel_label}）：已讀入 BOM 打件 {len(bom_mounted)} 顆｜Pin1 必檢 {len(pin1_refs)} 顆（待匯入座標檔對照）"
            self.lb_smd_info.setText(info_txt)
            self.lb_smd_info.setStyleSheet("color: #174ea6; font-weight: bold;")

        if self.golden:
            self.fill_refs()
        if self.img is not None and raw_rows:
            was_breathing = (self.view.teach_mode == "select" and self.view.teach_scope == "unit")
            if self._active_teach_unit_rect(allow_preview=True) is not None and self.ppm_x is not None:
                comp_items = self.draw_comps(quiet=True, fit_unit=False)
                if was_breathing and comp_items:
                    self.view.start_teach_select(comp_items, scope="unit", hud_text=self._unit_teach_hud_text())
            elif self.geo is None and self.stack.currentIndex() == 1 and self.prog_tabs.currentIndex() == 0:
                self.start_teach_interactive(auto_from_import=True)
        if announce:
            self.notify("ok", info_txt)

    def _on_smd_type_or_filter_changed(self):
        if self.smd_bom:
            self._apply_smd_bom_to_coords(announce=False)
            self.ui_to_recipe()

    def load_smd_bom(self, path):
        path = normalize_file_path(path)
        if not path:
            return
        # 若使用者誤把含 Global_X/Y 的全板 CAD 檔拉入 SMD 檔欄，自動無縫轉交全板座標解析
        if not is_smd_bom_file(path):
            try:
                parse_fullboard_coords(path, dedup_lines=self.ck_fb_dedup.isChecked())
                self.ed_fb_coord.set_path_silently(path)
                self.load_fullboard_coords(path)
                return
            except Exception:
                pass
        try:
            bom = parse_smd_bom(path)
        except Exception as e:
            self.notify("error", f"SMD 檔讀取失敗：{e}")
            return
        self.smd_bom = bom
        self.ed_smd_bom.set_path_silently(path)
        auto_st = detect_smd_type_from_filename(self.ed_coord.text().strip(), bom["smd_types"])
        self._rebuild_smd_type_combo(bom["smd_types"], selected=auto_st)
        self._apply_smd_bom_to_coords(announce=True)
        self.ui_to_recipe()

    def pick_coords(self):
        p, _ = QFileDialog.getOpenFileName(self, "匯入座標檔", "", "座標 (*.txt *.csv *.xlsx *.xls);;所有 (*)")
        if p:
            self.ed_coord.set_path_silently(p)
            self.load_coords(p)

    def load_coords(self, path):
        path = normalize_file_path(path)
        if not path:
            return
        try:
            rows, info = parse_coords(path)
        except Exception as e:
            self.notify("error", f"座標檔讀取失敗：{e}")
            return
        self.recipe["coords"]["raw_rows"] = [dict(r) for r in rows]
        self.recipe["coords"]["rows"] = [dict(r) for r in rows]
        self.recipe["coords"]["file"] = path
        self.ed_coord.set_path_silently(path)
        self.cb_unit.blockSignals(True)
        self.cb_unit.setCurrentText(info["unit_guess"])
        self.cb_unit.blockSignals(False)
        self.lb_coordinfo.setText(f"讀到 {info['count']} 顆｜推測單位 {info['unit_guess']}｜X 跨 {info['span_x']:.1f}、Y 跨 {info['span_y']:.1f}")
        if (
            self.teach_unit_rect is not None
            and abs(self.sp_uw.value() - self.sp_uh.value()) > 0.2
            and (info["span_x"] > info["span_y"]) != (self.sp_uw.value() > self.sp_uh.value())
            and not self.ck_r90.isChecked()
            and not self.teach_anchors
        ):
            self.ck_r90.blockSignals(True)
            self.ck_r90.setChecked(True)
            self.ck_r90.blockSignals(False)
        if self.smd_bom:
            auto_st = detect_smd_type_from_filename(path, self.smd_bom.get("smd_types", []))
            if auto_st:
                self._rebuild_smd_type_combo(self.smd_bom["smd_types"], selected=auto_st)
            self._apply_smd_bom_to_coords(announce=False)
        if not self.teach_anchors and self.teach_unit_rect is None:
            self._teach_preview_rect = None
        self.ui_to_recipe()
        act_cnt = len(self.recipe["coords"]["rows"])
        extra = f"（依 SMD 過濾後啟用 {act_cnt} 顆）" if (self.smd_bom and act_cnt != info["count"]) else ""
        if self.teach_anchors:
            self.recompute_teach_in(redraw=True, announce=False)
            self.notify("ok", f"座標檔已匯入：{os.path.basename(path)}（{info['count']} 顆{extra}）")
        elif self.img is not None and self.geo is None and self.stack.currentIndex() == 1 and self.prog_tabs.currentIndex() == 0:
            self.start_teach_interactive(auto_from_import=True)
            self.notify("ok", f"座標檔已匯入：{os.path.basename(path)}（{info['count']} 顆{extra}）→ 已自動啟動首顆浮動呼吸框，請拖曳對角 2 顆元件定位")
        else:
            self.notify("ok", f"座標檔已匯入：{os.path.basename(path)}（{info['count']} 顆{extra}）")

    def _ensure_teach_preview_ready(self):
        """即使尚未手動拉比例尺、尚未框選首顆外框，也能依座標跨距建立預覽比例尺與首顆浮動參考框，立即跳出呼吸點位。"""
        rows = self.recipe["coords"].get("rows", [])
        if self.img is None or not rows:
            return None
        ih, iw = self.img.shape[:2]
        k = UNIT_TO_MM.get(self.cb_unit.currentText(), 0.001)
        c = dict(self.recipe["coords"], off_x=0.0, off_y=0.0)
        pts = [transform_coord_mm(r["x"] * k, r["y"] * k, c) for r in rows]
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        span_x = max(max(xs) - min(xs), 1.0)
        span_y = max(max(ys) - min(ys), 1.0)

        if self.ppm_x is None or self.ppm_y is None:
            # 預設先以大圖寬高約 28% 範圍浮動顯示首顆元件群組，待拖曳第 2 顆時自動精準解算真實 Pixel
            est_ppm = min((iw * 0.28) / span_x, (ih * 0.28) / span_y)
            est_ppm = float(np.clip(est_ppm, 1.0, 200.0))
            self.ppm_x = self.ppm_y = est_ppm
            self.ppm_is_preview = True
            self.lb_cal.setText("比例尺：預估浮動中（請在右側大圖拖曳對角 2 顆呼吸元件，將自動解算精準 Pixel）")

        real_rect = self._active_teach_unit_rect(allow_preview=False)
        if real_rect is not None:
            return real_rect

        if self._teach_preview_rect is None:
            wpx = max(min(span_x * self.ppm_x * 1.15, iw * 0.85), 120.0)
            hpx = max(min(span_y * self.ppm_y * 1.15, ih * 0.85), 120.0)
            self._teach_preview_rect = ((iw - wpx) / 2.0, (ih - hpx) / 2.0, wpx, hpx)
            # 自動將浮動群組置中於預覽參考框，讓首顆一出現就在大圖正中央清晰可見
            if not self.teach_anchors and abs(self.sp_ox.value()) < 1e-6 and abs(self.sp_oy.value()) < 1e-6:
                mcx = (max(xs) + min(xs)) / 2.0
                mcy = (max(ys) + min(ys)) / 2.0
                org = self.cb_origin.currentText().split()[-1]
                ox = -mcx if org == "center" else (wpx / self.ppm_x) / 2.0 - mcx
                oy = -mcy if org == "center" else (hpx / self.ppm_y) / 2.0 - mcy
                for w_sp, val in ((self.sp_ox, ox), (self.sp_oy, oy)):
                    w_sp.blockSignals(True)
                    w_sp.setValue(val)
                    w_sp.blockSignals(False)
                self.ui_to_recipe()
        return tuple(self._teach_preview_rect)

    def _unit_teach_hud_text(self):
        n = len(self.teach_anchors)
        if n == 0:
            return "首顆浮動呼吸定位：請點選任一橘色呼吸元件 → 拖曳至實測位置（建議先拉對角 2 顆自動校正方向與 Pixel，右鍵結束）"
        if n == 1:
            return "已定位第 1 顆 ✓！請繼續點選對角第 2 顆呼吸元件拖曳至實測位置（放開即自動解算精準 Pixel 與方向，右鍵結束）"
        if self.teach_unit_rect is None:
            return f"已完成 {n} 顆定位並自動校正 Pixel ✓！可繼續補點微調，或按左側「框選首顆大小（單片 W/H）」（右鍵結束）"
        return f"已完成 {n} 顆首顆定位 ✓！可繼續點選呼吸框微調，或右鍵結束進入步驟 3 展開陣列"

    def start_define_unit_fov(self):
        if self.img is None:
            self.notify("warn", "請先載入 AOI 大圖")
            return
        if self.ppm_x is None or self.ppm_y is None:
            if self.recipe["coords"].get("rows"):
                self.start_teach_interactive()
                self.notify("warn", "尚未取得 Pixel 比例：請先拖曳對角 2 顆呼吸元件自動解算 Pixel（或於選用區手動拉比例尺），再框選首顆大小")
            else:
                self.notify("warn", "請先匯入座標檔並完成首顆 2 點呼吸定位（或於選用區定義比例尺）")
            return
        if self.ppm_is_preview and len(self.teach_anchors) < 2:
            self.notify("warn", "目前仍為預估浮動比例尺：建議先拖曳對角 2 顆呼吸元件解算真實 Pixel 後再框選首顆大小，避免單片 W/H (mm) 失準")
        self.view.cancel_teach_mode()
        self.view.start_pick("unit_fov")
        self.view.show_hud("框選首顆大小（單片外框）：請在右側大圖拉出首顆 Unit 外框（已定位元件會自動鎖定不跑位）", "rgba(19, 115, 51, 238)")
        self.notify("info", "框選首顆大小：請在右側大圖框選單片外框（完成後自動換算實體 mm 並保留元件定位）")

    def start_teach_interactive(self, auto_from_import=False):
        if self.img is None or not self.recipe["coords"].get("rows"):
            if not auto_from_import:
                self.notify("warn", "請先載入右側 AOI 大圖並匯入座標檔")
            return
        urect = self._ensure_teach_preview_ready()
        if urect is None:
            return
        fit_to_unit = (self.teach_unit_rect is not None or self.geo is not None)
        comp_items = self.draw_comps(quiet=True, fit_unit=fit_to_unit)
        if not fit_to_unit:
            self.view.fit_view()
        if comp_items:
            self.view.start_teach_select(comp_items, scope="unit", hud_text=self._unit_teach_hud_text())
            if not auto_from_import:
                self.notify("info", "首顆浮動呼吸定位已啟動：請點選橘色呼吸元件拖曳至實測位置（拉滿對角 2 顆即自動校正 Pixel）")

    def start_teach_adjust_anchor(self, idx):
        if not (0 <= idx < len(self.teach_anchors)) or self.img is None or self.ppm_x is None:
            return
        ref = self.teach_anchors[idx]["ref"]
        cm = crop_size_mm(ref, self.recipe["crop_mm"])
        self.draw_comps(quiet=True, fit_unit=False)
        orig = (self.teach_anchors[idx]["fx"], self.teach_anchors[idx]["fy"])
        self.view.start_teach_drag_for(ref, max(cm * self.ppm_x, 12.0), max(cm * self.ppm_y, 12.0), orig_xy=orig, scope="unit")

    def on_teach_dropped(self, ref, fx, fy):
        if getattr(self.view, "teach_scope", "unit") == "fullboard":
            self.on_fullboard_teach_dropped(ref, fx, fy)
            return
        for a in self.teach_anchors:
            if a["ref"] == ref:
                a["fx"], a["fy"] = float(fx), float(fy)
                break
        else:
            self.teach_anchors.append({"ref": ref, "fx": float(fx), "fy": float(fy)})
        self.recompute_teach_in(redraw=True, announce=True)
        # 連續定位體驗：拖完第 1 顆後自動保持呼吸，讓使用者直接拖第 2、3 顆無需重複點按鈕（右鍵隨時結束）
        comp_items = self.draw_comps(quiet=True, fit_unit=False)
        if comp_items:
            self.view.start_teach_select(comp_items, scope="unit", hud_text=self._unit_teach_hud_text())

    def teach_delete_anchor(self, idx):
        if 0 <= idx < len(self.teach_anchors):
            removed = self.teach_anchors.pop(idx)
            if len(self.teach_anchors) < 2:
                base = solve_scale(self.measures)
                if base:
                    self.ppm_x, self.ppm_y, _ = base
                    self.ppm_is_preview = False
                elif self.fb_transform is None or self.fb_transform.get("is_preview"):
                    self.ppm_is_preview = True
            self.recompute_teach_in(redraw=True, announce=False)
            self.notify("info", f"已移除 Teach-in 綁定：{removed['ref']}")

    def _active_teach_unit_rect(self, allow_preview=False):
        if self.teach_unit_rect is not None:
            return tuple(self.teach_unit_rect)
        if self.geo is not None:
            return self.unit_rect_by_no(self.sp_gold_unit.value()) or self.geo.unit_rect(0, 0)
        if allow_preview and self._teach_preview_rect is not None:
            return tuple(self._teach_preview_rect)
        return None

    def _refresh_teach_table(self):
        self.tb_teach.setRowCount(0)
        rows = self.recipe["coords"].get("rows", [])
        k = UNIT_TO_MM.get(self.cb_unit.currentText(), 0.001)
        rmap = {r["ref"]: (r["x"] * k, r["y"] * k) for r in rows}
        errs = (self.teach_fit_result or {}).get("anchor_errors_px", {})
        for idx, a in enumerate(self.teach_anchors):
            r = self.tb_teach.rowCount()
            self.tb_teach.insertRow(r)
            self.tb_teach.setRowHeight(r, 28)
            ref = a["ref"]
            cm = rmap.get(ref)
            self.tb_teach.setItem(r, 0, QTableWidgetItem(ref))
            self.tb_teach.setItem(r, 1, QTableWidgetItem(f"({cm[0]:.2f}, {cm[1]:.2f})" if cm else "—"))
            self.tb_teach.setItem(r, 2, QTableWidgetItem(f"({a['fx']:.1f}, {a['fy']:.1f})"))
            self.tb_teach.setItem(r, 3, QTableWidgetItem(f"{errs[ref]:.2f}" if ref in errs else "—"))
            act_w = QWidget()
            act_l = QHBoxLayout(act_w)
            act_l.setContentsMargins(2, 2, 2, 2)
            act_l.setSpacing(4)
            b_edit = QPushButton("✎")
            b_edit.setObjectName("IconEditBtn")
            b_edit.setFixedSize(26, 22)
            b_edit.clicked.connect(lambda _=False, i=idx: self.start_teach_adjust_anchor(i))
            b_del = QPushButton("✕")
            b_del.setObjectName("IconDelBtn")
            b_del.setFixedSize(26, 22)
            b_del.clicked.connect(lambda _=False, i=idx: self.teach_delete_anchor(i))
            act_l.addWidget(b_edit)
            act_l.addWidget(b_del)
            self.tb_teach.setCellWidget(r, 4, act_w)

    def recompute_teach_in(self, redraw=True, announce=False):
        urect = self._active_teach_unit_rect(allow_preview=True)
        rows = self.recipe["coords"].get("rows", [])
        if urect is None and self.img is not None and rows:
            urect = self._ensure_teach_preview_ready()
        if urect is None or not rows or not self.teach_anchors or not self.ppm_x or not self.ppm_y:
            self.teach_fit_result = None
            self._refresh_teach_table()
            if redraw and urect is not None and rows and self.ppm_x and self.ppm_y:
                self.draw_comps(quiet=True, fit_unit=False)
            return
        self.ui_to_recipe()
        c = self.recipe["coords"]
        base_scale = solve_scale(self.measures)
        has_fb_scale = bool(self.fb_transform is not None and not self.fb_transform.get("is_preview"))
        scale_unconstrained = (base_scale is None) and (not has_fb_scale)
        has_real_rect = (self._active_teach_unit_rect(allow_preview=False) is not None)
        init_px = base_scale[0] if base_scale else self.ppm_x
        init_py = base_scale[1] if base_scale else self.ppm_y
        img_shape = self.img.shape[:2] if self.img is not None else None
        res = solve_teach_in(
            self.teach_anchors, urect, init_px, init_py, rows, c["unit"],
            origin=c["origin"], cur_cfg=c, auto_orient=True, refine_scale=True,
            scale_unconstrained=scale_unconstrained, has_unit_rect=has_real_rect, img_shape=img_shape,
        )
        self.teach_fit_result = res
        if res is None:
            self._refresh_teach_table()
            return
        scale_note = ""
        if res.get("scale_refined"):
            self.ppm_x, self.ppm_y = res["ppm_x"], res["ppm_y"]
            self.ppm_is_preview = False
            scale_note = f"｜Pixel 自動解算：X {1000/self.ppm_x:.3f} / Y {1000/self.ppm_y:.3f} um/px"
            self.lb_cal.setText(f"比例尺（首顆 Teach-in 自動解算）：X {1000/self.ppm_x:.3f} / Y {1000/self.ppm_y:.3f} um/px")
            if self.teach_unit_rect is not None:
                self.sp_uw.setValue(self.teach_unit_rect[2] / self.ppm_x)
                self.sp_uh.setValue(self.teach_unit_rect[3] / self.ppm_y)
        for w in (self.ck_r90, self.ck_fx, self.ck_fy, self.sp_ox, self.sp_oy):
            w.blockSignals(True)
        self.ck_r90.setChecked(res["rot90"])
        self.ck_fx.setChecked(res["flip_x"])
        self.ck_fy.setChecked(res["flip_y"])
        self.sp_ox.setValue(res["off_x"])
        self.sp_oy.setValue(res["off_y"])
        for w in (self.ck_r90, self.ck_fx, self.ck_fy, self.sp_ox, self.sp_oy):
            w.blockSignals(False)
        self.ui_to_recipe()
        if self.geo is not None and not getattr(self, "_syncing_geo_unit", False):
            self.rebuild_geo(quiet=True)
        self._refresh_teach_table()
        if len(self.teach_anchors) == 1 and self.ppm_is_preview:
            msg = f"首顆定位：已綁定 1 顆（{self.teach_anchors[0]['ref']}）→ 請再拖曳對角第 2 顆自動解算精準 Pixel 與方向"
            self.lb_teach_fit.setText(msg)
            self.lb_teach_fit.setStyleSheet("color: #174ea6; font-weight: bold;")
        else:
            next_hint = " → 下一步請「框選首顆大小」" if self.teach_unit_rect is None else ""
            msg = f"首顆定位：綁定 {len(self.teach_anchors)} 顆｜殘差 {res['mean_err_px']:.2f} px｜擬合度 {res['fit_score']:.1f}%{scale_note}{next_hint}"
            self.lb_teach_fit.setText(msg)
            self.lb_teach_fit.setStyleSheet("color: #137333; font-weight: bold;" if res["fit_score"] >= 90 else "color: #b06000; font-weight: bold;")
        if redraw:
            self.draw_comps(quiet=True, fit_unit=False)
        if announce:
            self.notify("ok" if (len(self.teach_anchors) >= 2 and res["fit_score"] >= 90) else "info", msg)

    def auto_offset(self):
        rows = self.recipe["coords"]["rows"]
        if not rows:
            return
        self.ui_to_recipe()
        c = dict(self.recipe["coords"], off_x=0.0, off_y=0.0)
        k = UNIT_TO_MM[c["unit"]]
        pts = [transform_coord_mm(r["x"] * k, r["y"] * k, c) for r in rows]
        mcx = (max(p[0] for p in pts) + min(p[0] for p in pts)) / 2.0
        mcy = (max(p[1] for p in pts) + min(p[1] for p in pts)) / 2.0
        ox = -mcx if c["origin"] == "center" else self.sp_uw.value() / 2.0 - mcx
        oy = -mcy if c["origin"] == "center" else self.sp_uh.value() / 2.0 - mcy
        self.sp_ox.setValue(ox)
        self.sp_oy.setValue(oy)
        self.draw_comps(quiet=True, fit_unit=False)

    # ---------- 多點對位 ----------
    def _align_list(self, kind):
        key = "panel_marks" if kind == "panel" else "unit_marks"
        lst = self.recipe["alignment"].setdefault(key, [])
        if not lst:
            lst.append(default_align_mark_cfg(("大板" if kind == "panel" else "小板") + " 1"))
        while len(self.align_tpls[kind]) < len(lst):
            self.align_tpls[kind].append(None)
        self.align_tpls[kind] = self.align_tpls[kind][:len(lst)]
        self.align_cur_idx[kind] = max(0, min(self.align_cur_idx[kind], len(lst) - 1))
        return lst

    def _align_cfg(self, kind, idx=None):
        lst = self._align_list(kind)
        return lst[self.align_cur_idx[kind] if idx is None else max(0, min(idx, len(lst) - 1))]

    def _align_tpl(self, kind, idx=None):
        self._align_list(kind)
        i = self.align_cur_idx[kind] if idx is None else idx
        return self.align_tpls[kind][i] if 0 <= i < len(self.align_tpls[kind]) else None

    def _set_align_tpl(self, kind, img, idx=None):
        self._align_list(kind)
        self.align_tpls[kind][self.align_cur_idx[kind] if idx is None else idx] = img

    def align_add_mark(self, kind):
        lst = self._align_list(kind)
        tag = "大板" if kind == "panel" else "小板"
        new_name = f"{tag} {len(lst) + 1}"
        lst.append(default_align_mark_cfg(new_name))
        self.align_tpls[kind].append(None)
        self.align_cur_idx[kind] = len(lst) - 1
        self._rebuild_align_mark_table(kind)
        self._sync_align_recipe_to_ui(kind)
        self.notify("info", f"已新增「{new_name}」（目前共 {len(lst)} 個），請點「框選金點」於右側大圖框選")

    def _unit_mark_base_rect(self, cfg=None):
        """回傳指定小板金點所屬 Unit（unit_no）在 FOV 上的矩形；尚未展開陣列時退回單顆 FOV 基準框。"""
        u_no = max(1, int((cfg or {}).get("unit_no", 1) or 1))
        if self.geo is not None:
            if not self.numbering:
                self.numbering = self._current_numbering_map()
            ur = self.unit_rect_by_no(u_no)
            if ur is not None:
                return tuple(ur)
        return self._active_teach_unit_rect()

    def _on_unit_mark_meta_changed(self, kind="unit"):
        if kind != "unit" or getattr(self, "_syncing_align_meta", False):
            return
        ui = self.align_ui.get("unit")
        if not ui:
            return
        cfg = self._align_cfg("unit")
        if ui.get("sp_unit_no") is not None:
            cfg["unit_no"] = int(ui["sp_unit_no"].value())
        if ui.get("sp_cad_x") is not None and ui.get("sp_cad_y") is not None:
            cfg["cad_x"] = round(float(ui["sp_cad_x"].value()), 4)
            cfg["cad_y"] = round(float(ui["sp_cad_y"].value()), 4)
        self._rebuild_align_mark_table("unit")
        if self.img is not None:
            if self.geo is not None:
                self.draw_units()
            else:
                self._redraw_align_overlays()

    def _refresh_smd_mark_combo(self):
        ui = getattr(self, "align_ui", {}).get("unit")
        cb = ui.get("cb_smd_mark") if ui else None
        if cb is None:
            return
        cb.blockSignals(True)
        cb.clear()
        marks = [
            r for r in (self.fb_rows or [])
            if "MARK" in str(r.get("layer", "")).upper()
            or "MARK" in str(r.get("name", "")).upper()
            or "FID" in str(r.get("name", "")).upper()
        ]
        if not marks:
            cb.addItem("（尚未匯入含 Mark 的 SMD 檔）", None)
        else:
            for r in marks:
                ux, uy = float(r.get("ux", 0.0)), float(r.get("uy", 0.0))
                gx, gy = float(r.get("gx", 0.0)), float(r.get("gy", 0.0))
                lbl = f"{r['name']}｜Unit({ux:.3f}, {uy:.3f})｜Global({gx:.3f}, {gy:.3f})"
                cb.addItem(lbl, r)
        cb.blockSignals(False)

    def import_selected_smd_mark_to_unit(self):
        ui = self.align_ui.get("unit")
        cb = ui.get("cb_smd_mark") if ui else None
        if cb is None or cb.currentData() is None:
            self.notify("warn", "目前 SMD 檔沒有偵測到 Mark 列（或尚未匯入 SMD 檔）")
            return
        row = cb.currentData()
        cfg = self._align_cfg("unit")
        ux_mm, uy_mm = float(row.get("ux", 0.0)), float(row.get("uy", 0.0))
        gx_mm, gy_mm = float(row.get("gx", 0.0)), float(row.get("gy", 0.0))
        # 若已有整板 Homography 且有圖，直接將 Global 座標投影至 FOV 並自動辨識所屬 Unit 片號
        projected_ok = False
        if self.fb_transform is not None and not self.fb_transform.get("is_preview") and self.img is not None:
            H = self.fb_transform.get("H")
            if H is not None:
                fx, fy = apply_homography_pt(H, gx_mm, gy_mm)
                if self.geo is not None and self.numbering:
                    best_u, best_d, best_ur = None, 1e18, None
                    for rc, u_no in self.numbering.items():
                        rx, ry, rw, rh = self.geo.unit_rect(*rc)
                        d = math.hypot(fx - (rx + rw / 2.0), fy - (ry + rh / 2.0))
                        if d < best_d:
                            best_d, best_u, best_ur = d, u_no, (rx, ry, rw, rh)
                    if best_u is not None and best_ur is not None:
                        cfg["unit_no"] = int(best_u)
                        ur = best_ur
                    else:
                        ur = self._unit_mark_base_rect(cfg)
                else:
                    ur = self._unit_mark_base_rect(cfg)
                if ur is not None:
                    px = self.ppm_x or self.fb_transform.get("ppm_x") or 10.0
                    py = self.ppm_y or self.fb_transform.get("ppm_y") or 10.0
                    hw_px = max(12.0, float(row.get("obb_l", 0.6)) * px * 0.8)
                    hh_px = max(12.0, float(row.get("obb_w", 0.6)) * py * 0.8)
                    rel_cx, rel_cy = fx - ur[0], fy - ur[1]
                    cfg["mark_rect"] = [rel_cx - hw_px, rel_cy - hh_px, rel_cx + hw_px, rel_cy + hh_px]
                    cfg["abs_mark_rect"] = [fx - hw_px, fy - hh_px, fx + hw_px, fy + hh_px]
                    cfg["ref_center"] = [rel_cx, rel_cy]
                    pad = max(24.0, max(hw_px, hh_px) * 1.4)
                    cfg["search_rect"] = [rel_cx - hw_px - pad, rel_cy - hh_px - pad, rel_cx + hw_px + pad, rel_cy + hh_px + pad]
                    cfg["abs_search_rect"] = [fx - hw_px - pad, fy - hh_px - pad, fx + hw_px + pad, fy + hh_px + pad]
                    self._set_align_tpl("unit", safe_crop(self.img, fx, fy, hw_px * 2.0, hh_px * 2.0))
                    projected_ok = True
        cfg["cad_x"] = round(ux_mm if (abs(ux_mm) > 1e-6 or abs(uy_mm) > 1e-6) else gx_mm, 4)
        cfg["cad_y"] = round(uy_mm if (abs(ux_mm) > 1e-6 or abs(uy_mm) > 1e-6) else gy_mm, 4)
        self._sync_align_recipe_to_ui("unit")
        self._rebuild_align_mark_table("unit")
        if projected_ok:
            self.align_test_now("unit")
            self.notify("ok", f"已從 SMD 帶入 Mark「{row['name']}」至 Unit #{cfg['unit_no']} 並自動擷取樣板")
        else:
            self.notify("ok", f"已從 SMD 帶入 Mark「{row['name']}」座標 ({cfg['cad_x']:.3f}, {cfg['cad_y']:.3f}) mm，可按「依座標定位」或「框選對位點」")

    def apply_unit_mark_from_coord(self):
        """依步驟 1 輸入的小板金點座標 (X, Y) 直接在所屬 Unit（unit_no）下層定位金點與搜尋框。"""
        if self.img is None:
            self.notify("warn", "請先載入 AOI 大圖")
            return
        if not self._ensure_ppm_from_fullboard():
            return
        cfg = self._align_cfg("unit")
        self._sync_align_ui_to_recipe("unit")
        ur = self._unit_mark_base_rect(cfg)
        if ur is None:
            self.notify("warn", "請先框選首顆大小（單片 FOV 框）或完成陣列展開")
            return
        cx_mm = float(cfg.get("cad_x") or 0.0)
        cy_mm = float(cfg.get("cad_y") or 0.0)
        self.ui_to_recipe()
        fx, fy = comp_center_px(ur, cx_mm, cy_mm, self.ppm_x, self.ppm_y, self.recipe["coords"])
        rel_cx, rel_cy = fx - ur[0], fy - ur[1]
        half_w = max(14.0, 0.5 * self.ppm_x)
        half_h = max(14.0, 0.5 * self.ppm_y)
        pad = max(24.0, max(half_w, half_h) * 1.4)
        cfg["mark_rect"] = [rel_cx - half_w, rel_cy - half_h, rel_cx + half_w, rel_cy + half_h]
        cfg["abs_mark_rect"] = [fx - half_w, fy - half_h, fx + half_w, fy + half_h]
        cfg["ref_center"] = [rel_cx, rel_cy]
        cfg["search_rect"] = [rel_cx - half_w - pad, rel_cy - half_h - pad, rel_cx + half_w + pad, rel_cy + half_h + pad]
        cfg["abs_search_rect"] = [fx - half_w - pad, fy - half_h - pad, fx + half_w + pad, fy + half_h + pad]
        self._set_align_tpl("unit", safe_crop(self.img, fx, fy, half_w * 2.0, half_h * 2.0))
        self._rebuild_align_mark_table("unit")
        self.align_test_now("unit", urect=ur)
        self.notify("ok", f"已依座標 ({cx_mm:.3f}, {cy_mm:.3f}) mm 於 Unit #{cfg.get('unit_no', 1)} 下層定位小板金點")

    def _sync_single_unit_and_marks_to_geo(self, sync_teach_rect=False):
        """當全板陣列 (self.geo) 建立或更新時，自動同步單顆參考框、重鎖 Teach-in 元件偏移與小板金點相對位置（杜絕基準片漂移）。"""
        if self.geo is None:
            return
        self.numbering = self._current_numbering_map()
        self.unit_align_offsets = {}
        if sync_teach_rect:
            ref_u = int(self.sp_ref_unit.value()) if hasattr(self, "sp_ref_unit") else 1
            ref_ur = self.unit_rect_by_no(ref_u) or self.geo.unit_rect(0, 0)
            if ref_ur is not None:
                self.teach_unit_rect = tuple(ref_ur)
                self._teach_preview_rect = None
                if self.teach_anchors:
                    self._syncing_geo_unit = True
                    try:
                        self.recompute_teach_in(redraw=False, announce=False)
                    finally:
                        self._syncing_geo_unit = False
        changed_marks = False
        for cfg in self._align_list("unit"):
            u_no = max(1, int(cfg.get("unit_no", 1) or 1))
            ur = self.unit_rect_by_no(u_no)
            if ur is None:
                continue
            ux, uy, uw, uh = ur
            amr = cfg.get("abs_mark_rect")
            if amr and len(amr) == 4:
                ax0, ay0, ax1, ay1 = [float(v) for v in amr]
                rel = [ax0 - ux, ay0 - uy, ax1 - ux, ay1 - uy]
                cfg["mark_rect"] = rel
                rcx, rcy = (rel[0] + rel[2]) / 2.0, (rel[1] + rel[3]) / 2.0
                cfg["ref_center"] = [rcx, rcy]
                if self.ppm_x and self.ppm_y:
                    cfg["cad_x"] = round((rcx - uw / 2.0) / self.ppm_x, 4)
                    cfg["cad_y"] = round((uh / 2.0 - rcy) / self.ppm_y, 4)
                changed_marks = True
            asr = cfg.get("abs_search_rect")
            if asr and len(asr) == 4:
                sx0, sy0, sx1, sy1 = [float(v) for v in asr]
                cfg["search_rect"] = [sx0 - ux, sy0 - uy, sx1 - ux, sy1 - uy]
                changed_marks = True
        if changed_marks:
            self._sync_align_recipe_to_ui("unit")
            self._rebuild_align_mark_table("unit")

    def expanded_unit_marks(self):
        """將已設定的小板對位金點依單顆 Pitch 展開至整板每一個 Unit（含基準所屬 Unit 標記）。"""
        if self.geo is None or not self.numbering:
            return []
        out = []
        w_px = self.geo.unit_w * self.geo.ppm_x
        h_px = self.geo.unit_h * self.geo.ppm_y
        for m_idx, cfg in enumerate(self._align_list("unit")):
            mr = cfg.get("mark_rect")
            sr = cfg.get("search_rect")
            rc_rel = cfg.get("ref_center")
            if mr is None and cfg.get("cad_x") is not None and cfg.get("cad_y") is not None:
                cx, cy = comp_center_px(
                    (0.0, 0.0, w_px, h_px),
                    float(cfg["cad_x"]), float(cfg["cad_y"]),
                    self.geo.ppm_x, self.geo.ppm_y, self.recipe["coords"],
                )
                hw = max(10.0, 0.4 * self.geo.ppm_x)
                hh = max(10.0, 0.4 * self.geo.ppm_y)
                mr = [cx - hw, cy - hh, cx + hw, cy + hh]
                rc_rel = [cx, cy]
                pad = max(20.0, max(hw, hh) * 1.4)
                sr = [cx - hw - pad, cy - hh - pad, cx + hw + pad, cy + hh + pad]
            if not mr or len(mr) != 4:
                continue
            if not rc_rel:
                rc_rel = [(mr[0] + mr[2]) / 2.0, (mr[1] + mr[3]) / 2.0]
            if not sr or len(sr) != 4:
                pad = max(20.0, max(mr[2] - mr[0], mr[3] - mr[1]) * 1.2)
                sr = [mr[0] - pad, mr[1] - pad, mr[2] + pad, mr[3] + pad]
            base_u = max(1, int(cfg.get("unit_no", 1) or 1))
            tag = cfg.get("name", f"小板 {m_idx + 1}")
            for (r, c), u_no in sorted(self.numbering.items(), key=lambda kv: kv[1]):
                ux, uy, _, _ = self.geo.unit_rect(r, c)
                out.append({
                    "mark_idx": m_idx,
                    "name": tag,
                    "unit_no": int(u_no),
                    "base_unit_no": base_u,
                    "is_base": (int(u_no) == base_u),
                    "mark_rect": (ux + mr[0], uy + mr[1], ux + mr[2], uy + mr[3]),
                    "search_rect": (ux + sr[0], uy + sr[1], ux + sr[2], uy + sr[3]),
                    "center": (ux + rc_rel[0], uy + rc_rel[1]),
                })
        return out

    def _redraw_align_overlays(self):
        """重繪目前所有仍存在的大板／小板對位框與搜尋框；已展開陣列時同步顯示全板展開的小板金點。"""
        if self.img is None:
            return
        self.view.clear_overlay(keep_measure=True)
        for cfg in self._align_list("panel"):
            tag = cfg.get("name", "大板")
            mr, sr = cfg.get("mark_rect"), cfg.get("search_rect")
            if sr and len(sr) == 4:
                self.view.add_rect(sr[0], sr[1], sr[2] - sr[0], sr[3] - sr[1], "#ff9800", 2, f"{tag}搜尋框", 10, dashed=True)
            if mr and len(mr) == 4:
                self.view.add_rect(mr[0], mr[1], mr[2] - mr[0], mr[3] - mr[1], "#ea4335", 2.5, tag, 11)

        if self.geo is not None and self.numbering:
            for em in self.expanded_unit_marks():
                mr, sr = em["mark_rect"], em["search_rect"]
                if em["is_base"]:
                    self.view.add_rect(sr[0], sr[1], sr[2] - sr[0], sr[3] - sr[1], "#ab47bc", 2.0, f"{em['name']}(U#{em['unit_no']})搜尋", 9, dashed=True)
                    self.view.add_rect(mr[0], mr[1], mr[2] - mr[0], mr[3] - mr[1], "#137333", 2.5, f"{em['name']}@U#{em['unit_no']}", 10)
                else:
                    self.view.add_rect(sr[0], sr[1], sr[2] - sr[0], sr[3] - sr[1], "#ce93d8", 1.2, None, dashed=True)
                    self.view.add_rect(mr[0], mr[1], mr[2] - mr[0], mr[3] - mr[1], "#9c27b0", 1.6, None)
        else:
            for cfg in self._align_list("unit"):
                ur = self._unit_mark_base_rect(cfg)
                if ur is None:
                    continue
                tag = f"{cfg.get('name', '小板')}@U#{cfg.get('unit_no', 1)}"
                mr, sr = cfg.get("mark_rect"), cfg.get("search_rect")
                ux, uy = ur[0], ur[1]
                if sr and len(sr) == 4:
                    self.view.add_rect(ux + sr[0], uy + sr[1], sr[2] - sr[0], sr[3] - sr[1], "#ab47bc", 2, f"{tag}搜尋框", 10, dashed=True)
                if mr and len(mr) == 4:
                    self.view.add_rect(ux + mr[0], uy + mr[1], mr[2] - mr[0], mr[3] - mr[1], "#00bcd4", 2.5, tag, 11)

    def align_delete_mark(self, kind, idx):
        lst = self._align_list(kind)
        if not (0 <= idx < len(lst)):
            return
        tag = lst[idx].get("name", f"點 {idx + 1}")
        if len(lst) <= 1:
            # 僅剩 1 筆時，重置該列對位點資料並同步清除畫布上的框線
            lst[0] = default_align_mark_cfg("大板 1" if kind == "panel" else "小板 1")
            self.align_tpls[kind][0] = None
            self.align_cur_idx[kind] = 0
            self._rebuild_align_mark_table(kind)
            self._sync_align_recipe_to_ui(kind)
            self._redraw_align_overlays()
            self.notify("info", f"已清除最後 1 個對位點「{tag}」的框選與圖面標註")
            return
        lst.pop(idx)
        self.align_tpls[kind].pop(idx)
        self.align_cur_idx[kind] = max(0, min(self.align_cur_idx[kind], len(lst) - 1))
        self._rebuild_align_mark_table(kind)
        self._sync_align_recipe_to_ui(kind)
        self._redraw_align_overlays()
        self.notify("ok", f"已刪除對位點「{tag}」並同步移除圖面標註")

    def _select_align_mark(self, kind, row):
        if 0 <= row < len(self._align_list(kind)):
            self.align_cur_idx[kind] = row
            self._sync_align_recipe_to_ui(kind)
            self._refresh_align_count_badges(kind)
            u = getattr(self, "align_ui", {}).get(kind)
            if u and "tb" in u and 0 <= row < u["tb"].rowCount() and u["tb"].currentRow() != row:
                u["tb"].blockSignals(True)
                u["tb"].selectRow(row)
                u["tb"].blockSignals(False)

    def _refresh_align_count_badges(self, kind):
        lst = self._align_list(kind)
        total = len(lst)
        marked = sum(1 for c in lst if c.get("mark_rect") is not None)
        searched = sum(1 for c in lst if c.get("search_rect") is not None)
        cur_i = max(0, min(self.align_cur_idx.get(kind, 0), max(0, total - 1)))
        cur_cfg = lst[cur_i] if lst else {}
        cur_name = cur_cfg.get("name", f"點 {cur_i + 1}") if lst else "—"
        u_tag = f" (U#{cur_cfg.get('unit_no', 1)})" if kind == "unit" and lst else ""
        txt = f"已新增 {total} 個｜已框金點 {marked}/{total}｜搜尋框 {searched}/{total}｜目前：{cur_name}{u_tag}"
        if marked == total and total > 0:
            style = (
                "background-color: #e6f4ea; color: #137333; border: 1px solid #a8dab5; "
                "border-radius: 5px; padding: 2px 7px; font-weight: bold;"
            )
        elif marked > 0:
            style = (
                "background-color: #fef7e0; color: #b06000; border: 1px solid #fbbc04; "
                "border-radius: 5px; padding: 2px 7px; font-weight: bold;"
            )
        else:
            style = (
                "background-color: #f1f3f4; color: #5f6368; border: 1px solid #dadce0; "
                "border-radius: 5px; padding: 2px 7px; font-weight: bold;"
            )
        u = getattr(self, "align_ui", {}).get(kind)
        if u and "lb_cnt" in u:
            u["lb_cnt"].setText(txt)
            u["lb_cnt"].setStyleSheet(style)

    def _fill_one_align_table(self, tb, kind, lst):
        tb.setRowCount(0)
        has_u = (tb.columnCount() == 7)
        for i, cfg in enumerate(lst):
            r = tb.rowCount()
            tb.insertRow(r)
            tb.setRowHeight(r, 28)
            tb.setItem(r, 0, QTableWidgetItem(cfg.get("name", f"點 {i + 1}")))
            col = 1
            if has_u:
                u_no = max(1, int(cfg.get("unit_no", 1) or 1))
                it_u = QTableWidgetItem(f"Unit #{u_no}")
                it_u.setForeground(QBrush(QColor("#174ea6")))
                tb.setItem(r, col, it_u)
                col += 1
            rc = cfg.get("ref_center")
            cx_mm, cy_mm = cfg.get("cad_x"), cfg.get("cad_y")
            if rc:
                m_txt = f"✓ ({rc[0]:.0f},{rc[1]:.0f})"
                if has_u and cx_mm is not None and cy_mm is not None:
                    m_txt = f"✓ ({cx_mm:.2f},{cy_mm:.2f})mm"
                it_m = QTableWidgetItem(m_txt)
                it_m.setForeground(QBrush(QColor("#137333")))
            elif has_u and cx_mm is not None and cy_mm is not None:
                it_m = QTableWidgetItem(f"座標 ({cx_mm:.2f},{cy_mm:.2f})mm 待框")
                it_m.setForeground(QBrush(QColor("#b06000")))
            else:
                it_m = QTableWidgetItem("未框選")
                it_m.setForeground(QBrush(QColor("#c5221f")))
            tb.setItem(r, col, it_m)
            col += 1
            has_sr = bool(cfg.get("search_rect"))
            it_s = QTableWidgetItem("✓ 已框" if has_sr else "未框")
            it_s.setForeground(QBrush(QColor("#137333" if has_sr else "#80868b")))
            tb.setItem(r, col, it_s)
            col += 1
            b_pick = QPushButton("重框" if rc else "框選")
            b_pick.setObjectName("" if rc else "SmallMarkBtn")
            b_pick.setFixedSize(52, 22)
            b_pick.setToolTip(f"直接框選「{cfg.get('name', f'點 {i + 1}')}」的對位點（自動選取此列）")
            b_pick.clicked.connect(lambda _=False, k=kind, idx=i: self.start_align_pick_row(k, idx, "mark"))
            w_p = QWidget()
            lp = QHBoxLayout(w_p)
            lp.setContentsMargins(3, 2, 3, 2)
            lp.setAlignment(Qt.AlignCenter)
            lp.addWidget(b_pick)
            tb.setCellWidget(r, col, w_p)
            col += 1
            sc = cfg.get("last_score")
            it_sc = QTableWidgetItem(f"{sc:.3f}" if sc is not None else "—")
            if sc is not None:
                it_sc.setForeground(QBrush(QColor("#137333" if sc >= float(cfg.get("min_score", 0.7)) else "#c5221f")))
            tb.setItem(r, col, it_sc)
            col += 1
            b_del = QPushButton("✕")
            b_del.setObjectName("IconDelBtn")
            b_del.setFixedSize(24, 20)
            b_del.clicked.connect(lambda _=False, k=kind, idx=i: self.align_delete_mark(k, idx))
            tb.setCellWidget(r, col, b_del)
        if 0 <= self.align_cur_idx[kind] < tb.rowCount():
            tb.selectRow(self.align_cur_idx[kind])

    def start_align_pick_row(self, kind, idx, role="mark"):
        self._select_align_mark(kind, idx)
        self.start_align_pick(kind, role)

    def _rebuild_align_mark_table(self, kind):
        lst = self._align_list(kind)
        u = getattr(self, "align_ui", {}).get(kind)
        if u and "tb" in u:
            self._fill_one_align_table(u["tb"], kind, lst)
        self._refresh_align_count_badges(kind)

    def _sync_align_ui_to_recipe(self, kind):
        cfg = self._align_cfg(kind)
        ui = self.align_ui[kind]
        cfg["rgb_channel"] = ui["cb_rgb"].currentData() or "gray"
        cfg["binarize"] = ui["ck_bin"].isChecked()
        cfg["bin_mode"] = ui["cb_bmode"].currentData() or "manual"
        cfg["bin_thr"] = ui["sp_bthr"].value()
        cfg["min_score"] = ui["sp_minsc"].value()
        if ui.get("sp_unit_no") is not None:
            cfg["unit_no"] = int(ui["sp_unit_no"].value())
        if ui.get("sp_cad_x") is not None and ui.get("sp_cad_y") is not None:
            if cfg.get("cad_x") is not None or abs(ui["sp_cad_x"].value()) > 1e-6 or abs(ui["sp_cad_y"].value()) > 1e-6:
                cfg["cad_x"] = round(float(ui["sp_cad_x"].value()), 4)
                cfg["cad_y"] = round(float(ui["sp_cad_y"].value()), 4)
        return cfg

    def _sync_align_recipe_to_ui(self, kind):
        cfg = self._align_cfg(kind)
        ui = self.align_ui[kind]
        self._syncing_align_meta = True
        try:
            ws = [ui["cb_rgb"], ui["ck_bin"], ui["cb_bmode"], ui["sp_bthr"], ui["sp_minsc"]]
            for extra in ("sp_unit_no", "sp_cad_x", "sp_cad_y"):
                if ui.get(extra) is not None:
                    ws.append(ui[extra])
            for w in ws:
                w.blockSignals(True)
            ui["cb_rgb"].setCurrentIndex(max(0, ui["cb_rgb"].findData(cfg.get("rgb_channel", "gray"))))
            ui["ck_bin"].setChecked(bool(cfg.get("binarize", False)))
            ui["cb_bmode"].setCurrentIndex(max(0, ui["cb_bmode"].findData(cfg.get("bin_mode", "manual"))))
            ui["sp_bthr"].setValue(int(cfg.get("bin_thr", 128)))
            ui["sp_minsc"].setValue(float(cfg.get("min_score", 0.70)))
            if ui.get("sp_unit_no") is not None:
                ui["sp_unit_no"].setValue(max(1, int(cfg.get("unit_no", 1) or 1)))
            if ui.get("sp_cad_x") is not None:
                ui["sp_cad_x"].setValue(float(cfg.get("cad_x") or 0.0))
            if ui.get("sp_cad_y") is not None:
                ui["sp_cad_y"].setValue(float(cfg.get("cad_y") or 0.0))
            for w in ws:
                w.blockSignals(False)
        finally:
            self._syncing_align_meta = False
        self._refresh_align_preview(kind)

    def _refresh_align_preview(self, kind):
        cfg = self._sync_align_ui_to_recipe(kind)
        tpl = self._align_tpl(kind)
        ui = self.align_ui[kind]
        if tpl is None or tpl.size == 0:
            ui["lb_thumb"].setPixmap(QPixmap())
            ui["lb_thumb"].setText("樣板")
            return
        proc = preprocess_align_image(tpl, cfg["rgb_channel"], cfg["binarize"], cfg["bin_mode"], cfg["bin_thr"])
        ui["lb_thumb"].setPixmap(np2pix(proc).scaled(52, 52, Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def start_align_pick(self, kind, role):
        if self.img is None:
            self.notify("warn", "請先載入 AOI 大圖")
            return
        cfg = self._align_cfg(kind)
        if kind == "unit" and self._unit_mark_base_rect(cfg) is None:
            self.notify("warn", "學習小板金點前，請先在步驟 2 定義單片 FOV 框（或完成陣列展開）")
            return
        self.view.start_pick(f"{kind}_{role}")
        u_hint = f"（所屬 Unit #{cfg.get('unit_no', 1)} 下層）" if kind == "unit" else ""
        self.notify("info", f"請在右側大圖框選「{cfg.get('name', kind)}{'對位點' if role == 'mark' else '搜尋框'}」{u_hint}")

    def align_auto_rgb(self, kind):
        tpl = self._align_tpl(kind)
        if tpl is None:
            self.notify("warn", "請先框選對位點")
            return
        info = analyze_rgb_lighting(tpl)
        ui = self.align_ui[kind]
        ui["cb_rgb"].setCurrentIndex(max(0, ui["cb_rgb"].findData(info["best_channel"])))
        self._refresh_align_preview(kind)
        self.align_test_now(kind)

    def _resolve_align_search_roi(self, kind, idx, urect=None):
        cfg = self._align_cfg(kind, idx)
        srect, mrect = cfg.get("search_rect"), cfg.get("mark_rect")
        H, W = self.img.shape[:2]
        if kind == "panel":
            if srect:
                return tuple(srect)
            if mrect:
                x0, y0, x1, y1 = mrect
                pad = max(60, int(max(x1 - x0, y1 - y0) * 1.5))
                return (max(0, x0 - pad), max(0, y0 - pad), min(W, x1 + pad), min(H, y1 + pad))
            return None
        ur = urect or self._unit_mark_base_rect(cfg)
        if ur is None:
            return None
        ux, uy, _, _ = ur
        if srect:
            return (ux + srect[0], uy + srect[1], ux + srect[2], uy + srect[3])
        if mrect:
            x0, y0, x1, y1 = mrect
            pad = max(24, int(max(x1 - x0, y1 - y0) * 1.2))
            return (ux + x0 - pad, uy + y0 - pad, ux + x1 + pad, uy + y1 + pad)
        return None

    def align_test_now(self, kind, idx=None, urect=None, draw=True, update_cfg=True, roi_scale=1.0):
        if self.img is None:
            return None
        if idx is None:
            idx = self.align_cur_idx[kind]
            self._sync_align_ui_to_recipe(kind)
        tpl = self._align_tpl(kind, idx)
        if tpl is None:
            return None
        cfg = self._align_cfg(kind, idx)
        roi = self._resolve_align_search_roi(kind, idx, urect=urect)
        if roi is None:
            return None
        if roi_scale and abs(roi_scale - 1.0) > 1e-3:
            sx0, sy0, sx1, sy1 = roi
            H, W = self.img.shape[:2]
            cx_r, cy_r = (sx0 + sx1) / 2.0, (sy0 + sy1) / 2.0
            hw_r, hh_r = (sx1 - sx0) * roi_scale / 2.0, (sy1 - sy0) * roi_scale / 2.0
            roi = (max(0.0, cx_r - hw_r), max(0.0, cy_r - hh_r), min(float(W), cx_r + hw_r), min(float(H), cy_r + hh_r))
        res = locate_align_mark(self.img, tpl, roi, cfg)
        rgb_info = analyze_rgb_lighting(tpl)
        if update_cfg:
            cfg["mean_rgb"] = list(rgb_info["mean_rgb"])
            cfg["last_score"] = round(res["score"], 4)
            cfg["last_pos"] = [round(res["cx"], 1), round(res["cy"], 1)]
        ref_c = cfg.get("ref_center")
        if kind == "panel" and ref_c:
            ref_xy = (ref_c[0], ref_c[1])
            dx, dy = res["cx"] - ref_c[0], res["cy"] - ref_c[1]
        elif kind == "unit" and ref_c:
            ur = urect or self._unit_mark_base_rect(cfg)
            ref_xy = (ur[0] + ref_c[0], ur[1] + ref_c[1]) if ur else (0.0, 0.0)
            dx, dy = res["cx"] - ref_xy[0], res["cy"] - ref_xy[1]
        else:
            ref_xy, dx, dy = None, 0.0, 0.0
        res["dx"], res["dy"], res["ref_xy"] = float(dx), float(dy), ref_xy
        res["roi"], res["name"] = tuple(roi), cfg.get("name", kind)
        if draw:
            ui = self.align_ui[kind]
            tag = cfg.get("name", kind)
            u_tag = f"@U#{cfg.get('unit_no', 1)}" if kind == "unit" else ""
            info_txt = f"[{tag}{u_tag} {'PASS' if res['ok'] else 'FAIL'}] 分數 {res['score']:.3f}｜偏移 ({dx:+.1f},{dy:+.1f})｜RGB {rgb_info['mean_rgb']}"
            ui["lb_info"].setText(info_txt)
            ui["lb_info"].setStyleSheet("color: #137333; font-weight: bold;" if res["ok"] else "color: #c5221f; font-weight: bold;")
            self._rebuild_align_mark_table(kind)
            self._refresh_align_preview(kind)
            sx0, sy0, sx1, sy1 = roi
            rx, ry, rw, rh = res["rect"]
            self.view.add_rect(sx0, sy0, sx1 - sx0, sy1 - sy0, "#ff9800", 2, f"{tag}搜尋框", 10, dashed=True)
            self.view.add_rect(rx, ry, rw, rh, "#34a853" if res["ok"] else "#ea4335", 2.5, f"{tag} {res['score']:.2f}", 11)
        return res

    def _has_learned_unit_marks(self):
        lst = self._align_list("unit")
        return any(self._align_tpl("unit", i) is not None for i in range(len(lst)))

    def align_test_all_units_on_board(self, draw=True, base_dx=0.0, base_dy=0.0):
        """以 BFS 鄰近外推由基準 Unit 展開至全板每一個 Unit，逐片搜尋小板金點並記錄精準偏移（克服累計 Pitch 誤差）。"""
        if self.img is None or self.geo is None:
            return None
        if not self.numbering:
            self.numbering = self._current_numbering_map()
        lst = self._align_list("unit")
        self._sync_align_ui_to_recipe("unit")
        valid_idxs = [i for i in range(len(lst)) if self._align_tpl("unit", i) is not None]
        if not valid_idxs:
            return None

        skip_set = set(self.recipe["panel"].get("skip_units", []))
        rc_to_u = dict(self.numbering)
        u_to_rc = {u: rc for rc, u in rc_to_u.items()}
        base_u = max(1, int(lst[valid_idxs[0]].get("unit_no", 1) or 1))
        seed_rc = u_to_rc.get(base_u) or next(iter(rc_to_u.keys()))

        # BFS 順序走訪全板：從基準片往外逐圈擴散，讓每一片繼承鄰近已對齊片的偏移趨勢
        from collections import deque
        order = []
        visited = {seed_rc}
        q = deque([seed_rc])
        while q:
            r, c = q.popleft()
            order.append((r, c))
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nb = (r + dr, c + dc)
                if nb in rc_to_u and nb not in visited:
                    visited.add(nb)
                    q.append(nb)
        for rc in sorted(rc_to_u.keys()):
            if rc not in visited:
                order.append(rc)

        matched = {}
        offsets = {}
        mark_scores_by_idx = {i: [] for i in valid_idxs}

        def _predict_prior(r, c):
            if not matched:
                return float(base_dx), float(base_dy)
            # 1. 同列或同欄若有連續 2 片已匹配，做線性外推吸收累積 Pitch 誤差
            preds = []
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                n1 = (r + dr, c + dc)
                n2 = (r + 2 * dr, c + 2 * dc)
                if n1 in matched and n2 in matched:
                    preds.append((2.0 * matched[n1][0] - matched[n2][0], 2.0 * matched[n1][1] - matched[n2][1]))
            if preds:
                return float(np.mean([p[0] for p in preds])), float(np.mean([p[1] for p in preds]))
            # 2. 否則取相鄰 4 鄰居平均
            adj = [matched[(r + dr, c + dc)] for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)) if (r + dr, c + dc) in matched]
            if adj:
                return float(np.mean([p[0] for p in adj])), float(np.mean([p[1] for p in adj]))
            # 3. 退回最近已匹配片
            near_rc = min(matched.keys(), key=lambda k: (k[0] - r) ** 2 + (k[1] - c) ** 2)
            return matched[near_rc]

        def _eval_unit_at(ux, uy, uw, uh, pdx, pdy, roi_scale=1.0):
            ur_p = (ux + pdx, uy + pdy, uw, uh)
            rs = []
            for i in valid_idxs:
                r_m = self.align_test_now("unit", idx=i, urect=ur_p, draw=False, update_cfg=False, roi_scale=roi_scale)
                if r_m is not None:
                    r_m["mark_idx"] = i
                    rs.append(r_m)
            comb = combine_multi_mark_results(rs)
            return comb, rs

        pass_units = 0
        tot_units = 0
        all_unit_scores = []
        for r, c in order:
            u_no = int(rc_to_u[(r, c)])
            if u_no in skip_set:
                continue
            tot_units += 1
            ux, uy, uw, uh = self.geo.unit_rect(r, c)
            pdx, pdy = _predict_prior(r, c)
            comb, rs = _eval_unit_at(ux, uy, uw, uh, pdx, pdy, roi_scale=1.0)
            used_pdx, used_pdy = pdx, pdy
            # 若預測位置未過關，先嘗試擴大搜尋框 1.8x，再嘗試未偏移原位救援
            if not comb["ok"]:
                comb_w, rs_w = _eval_unit_at(ux, uy, uw, uh, pdx, pdy, roi_scale=1.8)
                if comb_w["ok"] or comb_w["score"] > comb["score"]:
                    comb, rs = comb_w, rs_w
            if not comb["ok"] and (abs(pdx - base_dx) > 1.0 or abs(pdy - base_dy) > 1.0):
                comb_0, rs_0 = _eval_unit_at(ux, uy, uw, uh, base_dx, base_dy, roi_scale=1.5)
                if comb_0["ok"] or comb_0["score"] > comb["score"]:
                    comb, rs, used_pdx, used_pdy = comb_0, rs_0, base_dx, base_dy

            tot_dx = used_pdx + float(comb["dx"])
            tot_dy = used_pdy + float(comb["dy"])
            avg_sc = float(comb["score"])
            all_unit_scores.append(avg_sc)
            for rm in rs:
                mark_scores_by_idx[rm["mark_idx"]].append(float(rm["score"]))
            offsets[u_no] = {
                "dx": tot_dx, "dy": tot_dy,
                "ok": bool(comb["ok"]),
                "score": avg_sc,
                "passed": int(comb["passed"]),
                "total": int(comb["total"]),
                "marks": [
                    {"rect": rm["rect"], "roi": rm["roi"], "ok": rm["ok"], "score": rm["score"], "name": rm["name"]}
                    for rm in rs
                ],
            }
            if comb["ok"]:
                pass_units += 1
                matched[(r, c)] = (tot_dx, tot_dy)

        self.unit_align_offsets = offsets
        for i, scs in mark_scores_by_idx.items():
            if scs:
                lst[i]["last_score"] = round(float(np.mean(scs)), 4)
        mean_sc = float(np.mean(all_unit_scores)) if all_unit_scores else 0.0
        summary = {
            "ok": (tot_units > 0 and pass_units == tot_units),
            "passed": pass_units, "total": tot_units,
            "passed_units": pass_units, "total_units": tot_units,
            "score": mean_sc, "mean_score": mean_sc,
            "dx": offsets.get(base_u, {}).get("dx", 0.0),
            "dy": offsets.get(base_u, {}).get("dy", 0.0),
            "offsets": offsets,
        }
        if draw:
            ui = self.align_ui["unit"]
            info_txt = f"全板小板測定：通過 {pass_units}/{tot_units} 片｜平均分數 {mean_sc:.3f}｜單顆疊圖與金點已逐片自動對齊"
            ui["lb_info"].setText(info_txt)
            ui["lb_info"].setStyleSheet("color: #137333; font-weight: bold;" if summary["ok"] else "color: #b06000; font-weight: bold;")
            self._rebuild_align_mark_table("unit")
            self.draw_units()
            self.notify("ok" if summary["ok"] else "warn", info_txt)
        return summary

    def align_test_all(self, kind, urect=None, draw=True):
        if kind == "unit" and urect is None and self.geo is not None and draw and self._has_learned_unit_marks():
            return self.align_test_all_units_on_board(draw=True)
        lst = self._align_list(kind)
        self._sync_align_ui_to_recipe(kind)
        results = [r for i in range(len(lst)) if self._align_tpl(kind, i) is not None and (r := self.align_test_now(kind, idx=i, urect=urect, draw=draw)) is not None]
        comb = combine_multi_mark_results(results)
        if draw:
            self.notify("ok" if comb["ok"] else "warn", f"{'大板' if kind == 'panel' else '小板'}多點測定：通過 {comb['passed']}/{comb['total']} 點")
        return comb

    @staticmethod
    def _clear_grid_layout(lay):
        while lay.count():
            item = lay.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()

    def _update_block_cols_header(self):
        bcols = list(self._block_cols)
        total = sum(bcols)
        if len(bcols) > 1:
            txt = f"各 Block X 排數（由左至右，可設不同）：{' + '.join(str(x) for x in bcols)} ＝ {total} 欄"
        else:
            txt = f"單 Block X 排數：{total} 欄"
        if hasattr(self, "lb_block_cols_hdr"):
            self.lb_block_cols_hdr.setText(txt)
        if hasattr(self, "lb_fb_block_cols_hdr"):
            self.lb_fb_block_cols_hdr.setText(txt)

    def _rebuild_block_cols_ui(self, block_cols_list):
        bcols = [max(1, int(x)) for x in (block_cols_list or [1])]
        self._block_cols = list(bcols)
        self.recipe["panel"]["block_cols"] = list(bcols)
        self.recipe["panel"]["blocks"] = len(bcols)
        self.recipe["panel"]["cols"] = sum(bcols)

        prev_sync = self._syncing_block_cols
        self._syncing_block_cols = True
        try:
            self._block_col_spins = []
            self._fb_block_col_spins = []
            show = len(bcols) > 1
            per_row = 3
            targets = []
            if hasattr(self, "lay_block_cols"):
                targets.append((self.w_block_cols, self.lay_block_cols, self._block_col_spins))
            if hasattr(self, "lay_fb_block_cols"):
                targets.append((self.w_fb_block_cols, self.lay_fb_block_cols, self._fb_block_col_spins))

            for box_w, lay, store in targets:
                self._clear_grid_layout(lay)
                box_w.setVisible(show)
                if show:
                    rows_cnt = (len(bcols) + per_row - 1) // per_row
                    box_w.setMinimumHeight(34 + rows_cnt * 34)
                    for bi, cnt in enumerate(bcols):
                        cell = QWidget()
                        cell.setObjectName("BlockColCell")
                        cell.setMinimumHeight(30)
                        cell.setStyleSheet("QWidget#BlockColCell { background: transparent; border: none; }")
                        hl = QHBoxLayout(cell)
                        hl.setContentsMargins(0, 1, 0, 1)
                        hl.setSpacing(4)
                        lb = QLabel(f"B{bi + 1}")
                        lb.setStyleSheet("color: #202124; font-weight: bold; border: none; background: transparent;")
                        sp = QSpinBox()
                        sp.setRange(1, 200)
                        sp.setValue(cnt)
                        sp.setFixedWidth(64)
                        sp.setFixedHeight(28)
                        sp.setToolTip(f"第 {bi + 1} 個 Block（由左至右）的 X 排數（欄數）")
                        sp.valueChanged.connect(lambda v, idx=bi: self._on_single_block_col_changed(idx, v))
                        hl.addWidget(lb)
                        hl.addWidget(sp)
                        hl.addStretch(1)
                        lay.addWidget(cell, bi // per_row, bi % per_row)
                        store.append(sp)
                else:
                    box_w.setMinimumHeight(0)

            total = sum(bcols)
            if hasattr(self, "sp_cols") and self.sp_cols.value() != total:
                self.sp_cols.setValue(total)
            if hasattr(self, "sp_fb_cols") and self.sp_fb_cols.value() != total:
                self.sp_fb_cols.setValue(total)
            if hasattr(self, "sp_blocks") and self.sp_blocks.value() != len(bcols):
                self.sp_blocks.setValue(len(bcols))
            if hasattr(self, "sp_fb_blocks") and self.sp_fb_blocks.value() != len(bcols):
                self.sp_fb_blocks.setValue(len(bcols))
            self._update_block_cols_header()
            self._refresh_block_anchor_label()
        finally:
            self._syncing_block_cols = prev_sync

    def _refresh_geo_after_block_cols_change(self):
        if self.img is not None and self.ppm_x is not None and (self.geo is not None or self.box is not None):
            self.rebuild_geo(quiet=True)
            if self.geo is not None:
                self.lb_pitch.setText(f"間距：X {self.geo.pitch_x:.3f} / Y {self.geo.pitch_y:.3f} mm")
                self.draw_units()

    def _on_blocks_changed(self, val):
        if self._syncing_block_cols:
            return
        self._picking_blocks = False
        val = max(1, int(val))
        old = list(self._block_cols) if self._block_cols else [max(1, int(self.sp_cols.value()))]
        if val == 1:
            new_bc = [max(1, sum(old))]
        elif len(old) == 1:
            new_bc = normalize_block_cols(max(val, old[0]), val)
        elif val > len(old):
            new_bc = old + [old[-1]] * (val - len(old))
        else:
            new_bc = old[:val]
        self._rebuild_block_cols_ui(new_bc)
        self._refresh_geo_after_block_cols_change()

    def _on_total_cols_changed(self, val):
        if self._syncing_block_cols:
            return
        val = max(1, int(val))
        blocks = max(1, int(self.sp_blocks.value())) if hasattr(self, "sp_blocks") else 1
        if blocks == 1:
            self._rebuild_block_cols_ui([val])
        elif sum(self._block_cols) != val:
            self._rebuild_block_cols_ui(normalize_block_cols(val, blocks))
        self._refresh_geo_after_block_cols_change()

    def _on_single_block_col_changed(self, b_idx, val):
        if self._syncing_block_cols or not (0 <= b_idx < len(self._block_cols)):
            return
        val = max(1, int(val))
        self._block_cols[b_idx] = val
        self.recipe["panel"]["block_cols"] = list(self._block_cols)
        self.recipe["panel"]["cols"] = sum(self._block_cols)
        prev_sync = self._syncing_block_cols
        self._syncing_block_cols = True
        try:
            if b_idx < len(self._block_col_spins) and self._block_col_spins[b_idx].value() != val:
                self._block_col_spins[b_idx].setValue(val)
            if b_idx < len(self._fb_block_col_spins) and self._fb_block_col_spins[b_idx].value() != val:
                self._fb_block_col_spins[b_idx].setValue(val)
            total = sum(self._block_cols)
            if hasattr(self, "sp_cols") and self.sp_cols.value() != total:
                self.sp_cols.setValue(total)
            if hasattr(self, "sp_fb_cols") and self.sp_fb_cols.value() != total:
                self.sp_fb_cols.setValue(total)
            self._update_block_cols_header()
        finally:
            self._syncing_block_cols = prev_sync
        self._refresh_geo_after_block_cols_change()

    def _equalize_block_cols(self):
        blocks = max(1, int(self.sp_blocks.value()))
        total = max(blocks, sum(self._block_cols))
        self._rebuild_block_cols_ui(normalize_block_cols(total, blocks))
        self._refresh_geo_after_block_cols_change()

    def _on_pick_cancelled(self):
        self.view.hide_hud()
        if getattr(self, "_picking_blocks", False):
            self._picking_blocks = False
            self._refresh_block_anchor_label()
        self.notify("info", "已取消互動點選模式")

    def _on_pick_target_changed(self, target):
        if target != "block_anchor" and getattr(self, "_picking_blocks", False):
            self._picking_blocks = False
            self._refresh_block_anchor_label()

    def start_pick_block_anchor(self):
        if self.img is None:
            self.notify("warn", "請先載入 AOI 大圖")
            return
        total = max(1, int(self.sp_blocks.value()))
        bas = self.recipe["panel"].setdefault("block_anchors", [])
        had_prev = len(bas) > 0
        # 每次點擊一律從 Block 1 重頭開始，並在全部完成前將按鈕反灰鎖定防止二次誤按
        bas.clear()
        self._picking_blocks = True
        self._refresh_block_anchor_label()
        bc_tag = f"（{self._block_cols[0]} 欄）" if (len(self._block_cols) >= 1 and total > 1) else ""
        self.view.start_pick("block_anchor")
        self.view.show_hud(f"Block 框選進度：請框選 Block 1/{total}{bc_tag} 最右下角固定元件（右鍵取消）", "rgba(26, 115, 232, 238)")
        prefix = "已重設先前紀錄，重新" if had_prev else ""
        self.notify("info", f"{prefix}請依序框選 Block 1/{total}{bc_tag} 最右下角固定元件（完成前按鈕已鎖定防誤按）")

    def clear_block_anchors(self):
        self._picking_blocks = False
        self.recipe["panel"]["block_anchors"] = []
        if self.view.pick_mode and self.view.pick_target == "block_anchor":
            self.view.pick_mode = False
            self.view.pick_first = None
            self.view.setDragMode(QGraphicsView.ScrollHandDrag)
        self.view.hide_hud()
        self._refresh_block_anchor_label()
        if self.img is not None:
            self.view.clear_overlay(keep_measure=True)

    def _refresh_block_anchor_label(self):
        bas = self.recipe["panel"].get("block_anchors", [])
        total = max(1, int(self.sp_blocks.value()))
        done_n = len(bas)
        if done_n >= total:
            self._picking_blocks = False
        is_picking = bool(getattr(self, "_picking_blocks", False)) and (done_n < total)
        self.lb_block_anchors.setText(
            "Block 右下固定元件：尚未框選" if not bas else "已框選：" + " ｜ ".join(f"B{i+1}:({p[0]:.1f},{p[1]:.1f})" for i, p in enumerate(bas))
        )
        if hasattr(self, "lb_block_progress"):
            if done_n == 0:
                if is_picking:
                    txt = f"Block 進度 (0/{total})：▶ 正在框選 Block 1/{total} 右下固定元件（完成前按鈕反灰防誤按）"
                    sty = "background-color: #e8f0fe; color: #174ea6; border: 1px solid #8ab4f8; border-radius: 5px; padding: 4px 8px; font-weight: bold;"
                elif total == 1:
                    txt = "Block 進度：Block=1（可略過，或點上方按鈕框選固定元件）"
                    sty = "background-color: #f1f3f4; color: #5f6368; border: 1px solid #dadce0; border-radius: 5px; padding: 4px 8px; font-weight: bold;"
                else:
                    txt = f"Block 進度：0 / {total}（待框選 Block 1/{total} 右下固定元件）"
                    sty = "background-color: #fef7e0; color: #b06000; border: 1px solid #fbbc04; border-radius: 5px; padding: 4px 8px; font-weight: bold;"
            elif done_n < total:
                steps = "  →  ".join(
                    (f"Block {i+1} ✓已完成" if i < done_n else (f"▶ 請框選 Block {i+1}" if i == done_n else f"Block {i+1} 待框選"))
                    for i in range(total)
                )
                txt = f"Block 進度 ({done_n}/{total})：{steps}"
                sty = "background-color: #e8f0fe; color: #174ea6; border: 1px solid #8ab4f8; border-radius: 5px; padding: 4px 8px; font-weight: bold;"
            else:
                txt = f"Block 進度 ({done_n}/{total})：全部 {total} 個 Block 固定元件已完成 ✓"
                sty = "background-color: #e6f4ea; color: #137333; border: 1px solid #81c995; border-radius: 5px; padding: 4px 8px; font-weight: bold;"
            self.lb_block_progress.setText(txt)
            self.lb_block_progress.setStyleSheet(sty)
            if hasattr(self, "lb_fb_block_progress"):
                self.lb_fb_block_progress.setText(txt)
                self.lb_fb_block_progress.setStyleSheet(sty)
        if hasattr(self, "btn_pick_block"):
            self.btn_pick_block.setEnabled(not is_picking)
            if is_picking:
                self.btn_pick_block.setText(f"框選中：請框 Block {done_n + 1}/{total}（完成前反灰）")
            elif done_n == 0:
                self.btn_pick_block.setText(f"框選 Block 1/{total} 右下固定元件")
            else:
                self.btn_pick_block.setText(f"重新框選全部 {total} 個 Block")

    # ---------- 單顆 Pitch 陣列展開（同步展開小板金點） ----------
    def _current_numbering_map(self):
        p = self.recipe["panel"]
        bcols = normalize_block_cols(p.get("cols", 10), p.get("blocks", 1), p.get("block_cols"))
        return unit_numbering(
            int(p["rows"]), sum(bcols), len(bcols), p["start_corner"],
            p["col_first"], p["serpentine"], p["mirror"], p["block_continuous"],
            block_cols=bcols,
        )

    def _unit_anchor_from_ui(self):
        rect = self.teach_unit_rect
        if rect is None:
            return None
        self.ui_to_recipe()
        numbering = self._current_numbering_map()
        ref_u = max(1, int(self.sp_ref_unit.value())) if hasattr(self, "sp_ref_unit") else 1
        ref_rc = None
        for rc, u_no in numbering.items():
            if u_no == ref_u:
                ref_rc = rc
                break
        if ref_rc is None:
            ref_rc = (0, 0)
        px_mm = float(self.sp_pitch_x.value()) if (hasattr(self, "sp_pitch_x") and self.sp_pitch_x.value() > 1e-6) else float(self.sp_uw.value())
        py_mm = float(self.sp_pitch_y.value()) if (hasattr(self, "sp_pitch_y") and self.sp_pitch_y.value() > 1e-6) else float(self.sp_uh.value())
        bg_mm = float(self.sp_block_gap.value()) if hasattr(self, "sp_block_gap") else 0.0
        return {
            "rect": tuple(rect),
            "ref_rc": ref_rc,
            "pitch_x_mm": px_mm,
            "pitch_y_mm": py_mm,
            "block_gap_mm": bg_mm,
        }

    def expand_array_from_single_unit(self, quiet=False):
        """先完成單顆定義後，以單顆 FOV 與 Pitch X / Y 展開整個拼板陣列，並同步展開所有小板金點。"""
        if self.img is None:
            if not quiet:
                self.notify("warn", "請先載入 AOI 大圖")
            return False
        if not self._ensure_ppm_from_fullboard():
            return False
        if self.teach_unit_rect is None:
            if not quiet:
                self.notify("warn", "請先於步驟 2 完成「框首顆 FOV 定義單片 W/H」，再依單顆 Pitch 展開陣列")
            return False
        self.recipe["panel"]["expand_from_unit"] = True
        self.grid = None
        ua = self._unit_anchor_from_ui()
        if ua is None:
            return False
        try:
            self.geo = Geometry(self.recipe, self.ppm_x, self.ppm_y, unit_anchor=ua)
        except Exception as e:
            self.geo = None
            if not quiet:
                self.notify("error", f"單顆 Pitch 展開陣列失敗：{e}")
            return False
        self.box = tuple(self.geo.box())
        self.numbering = self._current_numbering_map()
        self._sync_single_unit_and_marks_to_geo(sync_teach_rect=False)
        if hasattr(self, "sp_pitch_x") and self.sp_pitch_x.value() <= 1e-6:
            self.sp_pitch_x.blockSignals(True)
            self.sp_pitch_x.setValue(self.geo.pitch_x)
            self.sp_pitch_x.blockSignals(False)
        if hasattr(self, "sp_pitch_y") and self.sp_pitch_y.value() <= 1e-6:
            self.sp_pitch_y.blockSignals(True)
            self.sp_pitch_y.setValue(self.geo.pitch_y)
            self.sp_pitch_y.blockSignals(False)
        self.lb_pitch.setText(f"間距（由單顆展開）：X {self.geo.pitch_x:.3f} / Y {self.geo.pitch_y:.3f} mm")
        u_sum = self.align_test_all_units_on_board(draw=False) if self._has_learned_unit_marks() else None
        self.draw_units()
        exp_cnt = len(self.expanded_unit_marks())
        if not quiet:
            if u_sum:
                um_note = f"，小板金點逐片自動對位通過 {u_sum['passed_units']}/{u_sum['total_units']} 片"
            elif exp_cnt:
                um_note = f"，並同步展開小板金點共 {exp_cnt} 點"
            else:
                um_note = ""
            comp_note = "＋單顆元件全板疊圖" if (self.recipe["coords"].get("rows") and self.ck_show_expanded_comps.isChecked()) else ""
            self.notify("ok", f"已依單顆 Pitch (X {self.geo.pitch_x:.3f} / Y {self.geo.pitch_y:.3f} mm) 展開 {self.geo.rows}×{self.geo.cols} 陣列{comp_note}{um_note}")
        return True

    def start_pick_adjacent_pitch(self):
        if self.img is None:
            self.notify("warn", "請先載入 AOI 大圖")
            return
        if not self._ensure_ppm_from_fullboard():
            return
        if self.teach_unit_rect is None:
            self.notify("warn", "請先於步驟 2 框選首顆單片 FOV，再框選相鄰顆計算 Pitch")
            return
        self.view.start_pick("adj_pitch")
        self.view.show_hud("請框選與基準單顆相鄰的下一顆 Unit（左右算 Pitch X、上下算 Pitch Y，右鍵取消）", "rgba(26, 115, 232, 238)")
        self.notify("info", "請在右側大圖框選與首顆相鄰的下一顆 Unit 以自動計算 Pitch X / Y")

    # ---------- SMD／全板座標對位 ----------
    def pick_fullboard_coords(self):
        p, _ = QFileDialog.getOpenFileName(self, "匯入 SMD／全板座標檔", "", "SMD／座標 (*.smd *.txt *.csv *.tsv *.xlsx *.xls);;所有 (*)")
        if p:
            self.ed_fb_coord.set_path_silently(p)
            self.load_fullboard_coords(p)

    def _on_prog_tab_changed(self, idx):
        self.view.cancel_teach_mode()
        if idx == 0 and self.img is not None and self.fb_rows and self.geo is None:
            self._recompute_fb_progressive(draw=True, start_breathing=True)

    def _fb_base_transform(self):
        if not self.fb_rows or self.img is None:
            return None
        return estimate_initial_fullboard_transform(
            self.fb_rows, self.img,
            flip_x=self.ck_fb_fx.isChecked(),
            flip_y=self.ck_fb_fy.isChecked(),
            rot90=self.ck_fb_r90.isChecked(),
        )

    def _on_fb_orient_changed(self):
        if not self.fb_rows or self.img is None:
            return
        self._recompute_fb_progressive(draw=True, start_breathing=True)

    def load_fullboard_coords(self, path):
        path = normalize_file_path(path)
        if not path:
            return
        try:
            rows, info = parse_fullboard_coords(path, dedup_lines=self.ck_fb_dedup.isChecked())
        except Exception as e:
            self.notify("error", f"SMD／全板座標匯入失敗：{e}")
            return
        self.fb_rows = rows
        self.fb_corners = auto_pick_four_corners(rows)
        self.fb_transform = None
        self._refresh_smd_mark_combo()
        m_cnt = info.get("mark_count", 0)
        m_tag = f"｜偵測到 Mark {m_cnt} 筆（可於小板金點直接帶入）" if m_cnt else ""
        self.lb_fb_info.setText(f"已匯入 SMD／全板座標共 {info['count']} 筆（去重 {info['skipped_dup']} 筆{m_tag}）")
        if self.img is not None:
            self._recompute_fb_progressive(draw=True, start_breathing=True)
            self.notify("ok", f"SMD 檔已匯入（{info['count']} 筆）：右側畫布已顯示浮動呼吸點位，請點選呼吸點拖曳貼合")
        else:
            self._rebuild_fb_corner_table()
            self.notify("ok", f"SMD 檔已匯入：{os.path.basename(path)}（{info['count']} 筆，載入大圖後即顯示浮動呼吸點位）")

    def _recompute_fb_progressive(self, draw=True, start_breathing=False):
        bound_cnt = sum(1 for c in self.fb_corners if c.get("fx") is not None)
        if bound_cnt < 3 and self.fb_transform is not None and not self.fb_transform.get("is_preview"):
            res = self.fb_transform
        else:
            base_tr = self._fb_base_transform()
            res = solve_fullboard_progressive(self.fb_corners, base_transform=base_tr)
            self.fb_transform = res
        errs = (res or {}).get("errors", {})
        for c in self.fb_corners:
            c["err_px"] = errs.get(c["name"]) if (isinstance(errs, dict) and c.get("fx") is not None) else None
        self._rebuild_fb_corner_table()
        if res is not None:
            if res.get("is_preview"):
                msg = f"{res['mode']}｜已標定 {bound_cnt} 點（請點選右側浮動呼吸點位拖曳至實測位置，滿 3～4 點即完成形變擬合）"
                self.lb_fb_fit.setText(msg)
                self.lb_fb_fit.setStyleSheet("color: #e65100; font-weight: bold;")
            else:
                if not self.measures:
                    self._apply_fullboard_ppm(res["ppm_x"], res["ppm_y"], "全板擬合自動同步")
                err_val = float(res.get("mean_err_px", res.get("mean_err", 0.0)))
                mode_txt = res.get("mode") or res.get("mode_label") or "整板擬合"
                msg = f"{mode_txt} 遮罩擬合成功｜殘差 {err_val:.2f} px｜Pixel X {1000/res['ppm_x']:.3f} / Y {1000/res['ppm_y']:.3f} um/px"
                self.lb_fb_fit.setText(msg)
                self.lb_fb_fit.setStyleSheet("color: #137333; font-weight: bold;")
        if draw and self.img is not None:
            self.draw_fullboard_overlay(start_breathing=start_breathing)
        return res

    def start_fullboard_teach_interactive(self):
        if self.img is None:
            self.notify("warn", "請先載入右側 AOI 大圖")
            return
        if not self.fb_rows:
            self.notify("warn", "請先匯入全板座標檔")
            return
        self._recompute_fb_progressive(draw=True, start_breathing=True)
        self.notify("info", "整板浮動呼吸點位已啟動：請在右側畫布點選閃爍呼吸點（優先四角信標），再拖曳至實測元件位置")

    def reset_fb_bindings(self):
        if not self.fb_rows:
            return
        self.fb_corners = auto_pick_four_corners(self.fb_rows)
        self._recompute_fb_progressive(draw=(self.img is not None), start_breathing=(self.img is not None))
        self.notify("info", "已重設全板對位點，右側畫布已恢復初始浮動呼吸遮罩")

    def _rebuild_fb_corner_table(self):
        self.tb_fb_corners.setRowCount(0)
        for i, c in enumerate(self.fb_corners):
            r = self.tb_fb_corners.rowCount()
            self.tb_fb_corners.insertRow(r)
            self.tb_fb_corners.setRowHeight(r, 28)
            self.tb_fb_corners.setItem(r, 0, QTableWidgetItem(c["corner"]))
            self.tb_fb_corners.setItem(r, 1, QTableWidgetItem(c["name"]))
            self.tb_fb_corners.setItem(r, 2, QTableWidgetItem(f"({c['gx']:.2f}, {c['gy']:.2f})"))
            fov_txt = f"({c['fx']:.1f}, {c['fy']:.1f})" if c.get("fx") is not None else "未標定"
            it_fov = QTableWidgetItem(fov_txt)
            if c.get("fx") is not None:
                it_fov.setForeground(QBrush(QColor("#137333")))
            self.tb_fb_corners.setItem(r, 3, it_fov)
            self.tb_fb_corners.setItem(r, 4, QTableWidgetItem(f"{c['err_px']:.2f}" if c.get("err_px") is not None else "—"))

            act_w = QWidget()
            act_l = QHBoxLayout(act_w)
            act_l.setContentsMargins(2, 2, 2, 2)
            act_l.setSpacing(3)
            b_drag = QPushButton("✎" if c.get("fx") is not None else "拖曳")
            b_drag.setObjectName("IconEditBtn" if c.get("fx") is not None else "SmallMarkBtn")
            b_drag.setToolTip("從此點目前的浮動遮罩位置拉出導引虛線，拖曳至 FOV 實測元件位置")
            b_drag.clicked.connect(lambda _=False, idx=i: self.start_pick_fb_corner(idx))
            act_l.addWidget(b_drag)
            b_clr = QPushButton("✕")
            b_clr.setObjectName("IconDelBtn")
            b_clr.setFixedWidth(24)
            b_clr.setToolTip("清除此點標定（若是額外補點則移除該列）")
            b_clr.clicked.connect(lambda _=False, idx=i: self.clear_fb_corner(idx))
            act_l.addWidget(b_clr)
            self.tb_fb_corners.setCellWidget(r, 5, act_w)

    def start_pick_fb_corner(self, idx):
        if self.img is None or not (0 <= idx < len(self.fb_corners)):
            self.notify("warn", "請先載入 AOI 大圖")
            return
        self._active_fb_corner_idx = idx
        if self.fb_transform is None:
            self._recompute_fb_progressive(draw=False)
        self.draw_fullboard_overlay(start_breathing=False)
        c = self.fb_corners[idx]
        if c.get("fx") is not None and c.get("fy") is not None:
            mx, my = c["fx"], c["fy"]
        elif self.fb_transform is not None:
            mx, my = project_fullboard_point(self.fb_transform["H"], c["gx"], c["gy"])
        else:
            mx, my = self.img.shape[1] / 2.0, self.img.shape[0] / 2.0
        img_span = max(self.img.shape[0], self.img.shape[1])
        bsize = max(24.0, img_span * 0.015)
        tag = f"{c['corner']}:{c['name']}"
        self._fb_drag_target_name = c["name"]
        self.view.start_teach_drag_for(tag, bsize, bsize, orig_xy=(mx, my), scope="fullboard")
        self.notify("info", f"整板 Teach-in [{tag}]：請沿青色導引虛線將浮動框拖曳至右側 FOV 實測元件並點擊放置")

    def clear_fb_corner(self, idx):
        if not (0 <= idx < len(self.fb_corners)):
            return
        c = self.fb_corners[idx]
        if c["corner"] in ("左上", "右上", "左下", "右下"):
            c["fx"] = c["fy"] = c["err_px"] = None
        else:
            self.fb_corners.pop(idx)
        self._recompute_fb_progressive(draw=(self.img is not None), start_breathing=(self.img is not None))

    def on_fullboard_teach_dropped(self, ref_label, fx, fy):
        # 解析拖曳點對應的真實座標列
        target_name = getattr(self, "_fb_drag_target_name", "") or ""
        self._fb_drag_target_name = ""
        item_map = getattr(self, "_fb_teach_map", {})
        row_info = item_map.get(ref_label)
        if row_info is not None:
            target_name = row_info["name"]
        elif not target_name:
            target_name = ref_label.split(":", 1)[-1].strip()

        for c in self.fb_corners:
            if c["name"] == target_name:
                c["fx"], c["fy"] = float(fx), float(fy)
                break
        else:
            src_row = row_info or next((r for r in self.fb_rows if r["name"] == target_name), None)
            if src_row is not None:
                extra_no = sum(1 for c in self.fb_corners if c["corner"].startswith("補點")) + 1
                self.fb_corners.append({
                    "corner": f"補點{extra_no}", "name": src_row["name"],
                    "gx": src_row["gx"], "gy": src_row["gy"],
                    "fx": float(fx), "fy": float(fy), "err_px": None,
                })

        res = self._recompute_fb_progressive(draw=True, start_breathing=True)
        bound_cnt = sum(1 for c in self.fb_corners if c.get("fx") is not None)
        if res and not res.get("is_preview"):
            self.notify("ok", f"已更新 [{target_name}] → {res['mode']} 擬合殘差 {res['mean_err_px']:.2f} px（可繼續點選呼吸點微調，或右鍵結束）")
        else:
            self.notify("info", f"已標定 [{target_name}]（目前 {bound_cnt} 點）：遮罩已即時跟隨，請繼續點選其餘呼吸角點拖曳對位")

    def _apply_fullboard_ppm(self, px, py, tag="全板擬合"):
        """同步真實全板擬合的 Pixel 比例，並連動重算已框選的首顆單片寬高與陣列幾何（避免最上排比例跑掉）。"""
        px, py = float(px), float(py)
        if px <= 1e-6 or py <= 1e-6:
            return False
        self.ppm_x, self.ppm_y = px, py
        self.ppm_is_preview = False
        self.lb_cal.setText(f"比例尺（{tag}）：X {1000/self.ppm_x:.3f} / Y {1000/self.ppm_y:.3f} um/px")
        if self.teach_unit_rect is not None:
            _, _, wpx, hpx = self.teach_unit_rect
            self.sp_uw.setValue(wpx / self.ppm_x)
            self.sp_uh.setValue(hpx / self.ppm_y)
        if self.box is not None or self.grid is not None:
            self.rebuild_geo(quiet=True)
        return True

    def solve_fullboard_fit(self, draw=True):
        res = solve_fullboard_transform(self.fb_corners)
        if res is None:
            if self.img is not None and self.fb_rows:
                self._recompute_fb_progressive(draw=draw, start_breathing=True)
            self.notify("warn", "請至少拖曳標定 3 個角點（建議 4 個角點以啟用 Homography 形變拉伸），右側呼吸點位已啟動")
            return None
        self.fb_transform = res
        for c in self.fb_corners:
            c["err_px"] = res["errors"].get(c["name"]) if c.get("fx") is not None else None
        self._rebuild_fb_corner_table()
        # 全板擬合本身即具備精準 Pixel 比例：若未手動拉比例尺則一律同步最新擬合值，避免被舊預覽值鎖死
        if not self.measures or self.ppm_x is None or self.ppm_y is None or self.ppm_is_preview:
            self._apply_fullboard_ppm(res["ppm_x"], res["ppm_y"], "全板擬合自動同步")
        msg = f"{res['mode']} 遮罩擬合成功｜殘差 {res['mean_err_px']:.2f} px｜Pixel X {1000/res['ppm_x']:.3f} / Y {1000/res['ppm_y']:.3f} um/px"
        self.lb_fb_fit.setText(msg)
        self.lb_fb_fit.setStyleSheet("color: #137333; font-weight: bold;")
        if draw:
            self.draw_fullboard_overlay(start_breathing=False)
        self.notify("ok", msg)
        return res

    def _ensure_ppm_from_fullboard(self):
        if self.ppm_x is not None and self.ppm_y is not None and not self.ppm_is_preview:
            return True
        if self.fb_transform is not None and not self.fb_transform.get("is_preview"):
            return self._apply_fullboard_ppm(self.fb_transform["ppm_x"], self.fb_transform["ppm_y"], "全板擬合")
        if self.ppm_x is not None and self.ppm_y is not None:
            return True
        self.notify("warn", "請先完成首顆 2 點呼吸定位（自動解算 Pixel）或手動拉比例尺，再進行框選")
        return False

    def start_fb_define_first_unit(self):
        if self.fb_transform is not None and not self.fb_transform.get("is_preview") and (self.ppm_x is None or self.ppm_is_preview):
            self._apply_fullboard_ppm(self.fb_transform["ppm_x"], self.fb_transform["ppm_y"], "全板擬合")
        self.start_define_unit_fov()

    def start_fb_box_pick(self):
        if not self._ensure_ppm_from_fullboard():
            return
        self.start_box_pick()

    def sync_fullboard_ppm(self):
        if not self.fb_transform or self.fb_transform.get("is_preview"):
            self.notify("warn", "請先完成至少 3～4 點整板擬合後再同步 Pixel 比例")
            return
        self._apply_fullboard_ppm(self.fb_transform["ppm_x"], self.fb_transform["ppm_y"], "全板四角擬合")
        self.notify("ok", "已同步 Pixel 比例至比例尺並更新單片／陣列幾何")

    def pick_fb_target_source(self):
        p, _ = QFileDialog.getOpenFileName(self, "匯入指定座標／位號來源檔", "", "清單 (*.csv *.txt *.tsv *.xlsx *.xls);;所有 (*)")
        if p:
            self.ed_fb_target_src.set_path_silently(p)
            self.load_fb_target_source(p)

    def load_fb_target_source(self, path):
        path = normalize_file_path(path)
        if not path:
            return
        try:
            lines = read_tabular_lines(path)
        except Exception as e:
            self.notify("error", f"來源檔讀取失敗：{e}")
            return
        if not lines:
            return

        H = [norm_header(h) for h in lines[0]]
        col_prog = next((i for i, h in enumerate(H) if h in ("PROGRAM", "RECIPE", "BOARD", "BD", "PROG", "程式", "程式名稱", "機台程式")), -1)
        col_name = next((i for i, h in enumerate(H) if h in ("NAME", "REFDES", "REF", "DESIGNATOR", "COMP", "位號", "元件", "點位")), -1)
        col_gx = next((i for i, h in enumerate(H) if h in ("GLOBAL_X", "GLOBALX", "X", "CAD_X", "POSX", "CENTER_X")), -1)
        col_gy = next((i for i, h in enumerate(H) if h in ("GLOBAL_Y", "GLOBALY", "Y", "CAD_Y", "POSY", "CENTER_Y")), -1)
        col_ow = next((i for i, h in enumerate(H) if h in ("OBB_W", "WIDTH", "W")), -1)
        col_ol = next((i for i, h in enumerate(H) if h in ("OBB_L", "LENGTH", "H", "L")), -1)
        has_header = (col_prog >= 0 or col_name >= 0 or col_gx >= 0 or col_gy >= 0)
        data_lines = lines[1:] if has_header else lines

        def _fval(row, idx):
            if idx < 0 or idx >= len(row):
                return None
            try:
                return float(row[idx].strip())
            except Exception:
                return None

        items = []
        names = set()
        first_prog = ""
        for idx_r, r in enumerate(data_lines):
            if not any(cell.strip() for cell in r):
                continue
            prog = r[col_prog].strip() if (col_prog >= 0 and col_prog < len(r)) else ""
            if prog and not first_prog:
                first_prog = prog
            if col_name >= 0 and col_name < len(r):
                nm = r[col_name].strip()
            elif not has_header and r and r[0].strip():
                nm = r[0].strip()
            else:
                nm = ""
            gx = _fval(r, col_gx)
            gy = _fval(r, col_gy)
            ow = _fval(r, col_ow)
            ol = _fval(r, col_ol)
            if not nm and gx is None:
                continue
            if not nm:
                nm = f"PT_{idx_r + 1}"
            names.add(nm.upper())
            items.append({
                "program": prog, "name": nm, "gx": gx, "gy": gy,
                "obb_w": ow if (ow and ow > 0) else 0.6,
                "obb_l": ol if (ol and ol > 0) else 0.6,
            })

        auto_opened = ""
        if first_prog and hasattr(self, "ck_fb_auto_open") and self.ck_fb_auto_open.isChecked():
            if first_prog != self.bd() and self.root():
                prev_bd = self.bd()
                self.load_recipe(explicit_name=first_prog)
                if self.bd() != prev_bd or self.loaded_program_name:
                    auto_opened = self.bd()

        self.fb_target_names = names
        self.fb_target_items = items
        self._refresh_fb_targets_table()
        extra = f"｜已自動開啟程式 {auto_opened}" if auto_opened else ""
        self.notify("ok", f"已載入指定切圖來源檔：{os.path.basename(path)}（{len(items)} 筆目標{extra}）")

    def _refresh_fb_targets_table(self):
        if not hasattr(self, "tb_fb_targets"):
            return
        self.tb_fb_targets.setRowCount(0)
        items = getattr(self, "fb_target_items", [])
        if not items:
            self.lb_fb_target_info.setText("目前模式：全板所有座標點位皆切圖")
            return
        fb_by_name = {r["name"].upper(): r for r in self.fb_rows}
        ready_cnt = 0
        for it in items:
            row_i = self.tb_fb_targets.rowCount()
            self.tb_fb_targets.insertRow(row_i)
            matched_row = fb_by_name.get(it["name"].upper())
            if matched_row is not None:
                coord_txt = f"({matched_row['gx']:.3f}, {matched_row['gy']:.3f})"
                st_txt, st_col = "✓ 命中全板座標", "#137333"
                ready_cnt += 1
            elif it.get("gx") is not None and it.get("gy") is not None:
                coord_txt = f"({it['gx']:.3f}, {it['gy']:.3f})"
                st_txt, st_col = "✓ 來源直接座標", "#1a73e8"
                ready_cnt += 1
            else:
                coord_txt = "—"
                st_txt, st_col = "未命中", "#c5221f"
            self.tb_fb_targets.setItem(row_i, 0, QTableWidgetItem(it.get("program") or self.bd() or "—"))
            self.tb_fb_targets.setItem(row_i, 1, QTableWidgetItem(it["name"]))
            self.tb_fb_targets.setItem(row_i, 2, QTableWidgetItem(coord_txt))
            st_it = QTableWidgetItem(st_txt)
            st_it.setForeground(QColor(st_col))
            self.tb_fb_targets.setItem(row_i, 3, st_it)
        self.lb_fb_target_info.setText(
            f"指定切圖模式：來源檔共 {len(items)} 筆目標（可切圖 {ready_cnt} 顆）"
        )

    def clear_fb_target_source(self):
        self.fb_target_names = set()
        self.fb_target_items = []
        self.ed_fb_target_src.clear()
        self._refresh_fb_targets_table()

    def _filtered_fb_rows(self, for_crop=False):
        """整板遮罩模式無視 Mark / Unit / Layer；若「全板切圖」分頁有匯入指定來源檔則僅切指定點位（支援名稱命中與直接座標）。"""
        if for_crop and getattr(self, "fb_target_items", None):
            fb_by_name = {r["name"].upper(): r for r in self.fb_rows}
            out = []
            seen = set()
            for it in self.fb_target_items:
                key = it["name"].upper()
                mr = fb_by_name.get(key)
                if mr is not None:
                    if key not in seen:
                        out.append(mr)
                        seen.add(key)
                elif it.get("gx") is not None and it.get("gy") is not None:
                    out.append({
                        "no": len(out) + 1, "name": it["name"], "layer": "TARGET", "type": "POINT",
                        "gx": float(it["gx"]), "gy": float(it["gy"]),
                        "ux": float(it["gx"]), "uy": float(it["gy"]),
                        "obb_l": float(it.get("obb_l", 0.6)), "obb_w": float(it.get("obb_w", 0.6)),
                        "angle": 0.0, "handle": "", "is_mark": False,
                    })
            return out
        if for_crop and getattr(self, "fb_target_names", None):
            return [r for r in self.fb_rows if r["name"].upper() in self.fb_target_names]
        return list(self.fb_rows)

    def draw_fullboard_overlay(self, start_breathing=False):
        if self.img is None or not self.fb_rows:
            return []
        if self.fb_transform is None:
            self.fb_transform = solve_fullboard_progressive(self.fb_corners, base_transform=self._fb_base_transform())
        if self.fb_transform is None:
            return []

        H, px, py = self.fb_transform["H"], self.fb_transform["ppm_x"], self.fb_transform["ppm_y"]
        self.view.clear_overlay(keep_measure=True)

        img_h, img_w = self.img.shape[:2]
        img_span = float(max(img_h, img_w, 100))
        min_box_px = max(8.0, img_span * 0.004)
        beacon_px = max(22.0, img_span * 0.016)

        # 繪製整板遮罩外框虛線四邊形，讓使用者一眼看出目前遮罩整體方位與拉伸方向
        gxs = [r["gx"] for r in self.fb_rows]
        gys = [r["gy"] for r in self.fb_rows]
        quad_cad = [(min(gxs), max(gys)), (max(gxs), max(gys)), (max(gxs), min(gys)), (min(gxs), min(gys))]
        quad_px = [project_fullboard_point(H, qx, qy) for qx, qy in quad_cad]
        for qi in range(4):
            x0, y0 = quad_px[qi]
            x1, y1 = quad_px[(qi + 1) % 4]
            ln = QGraphicsLineItem(x0, y0, x1, y1)
            ln.setPen(self.view._pen("#00bcd4", 2.0, dashed=True))
            ln.setZValue(4)
            self.view.scene_.addItem(ln)
            self.view.overlay.append(ln)

        corner_by_name = {c["name"]: c for c in self.fb_corners}
        rows = self._filtered_fb_rows(False)
        # 若點位極多（>3000），確保所有角點／綁定點必畫，其餘均勻抽樣繪製以兼顧流暢度
        step = max(1, len(rows) // 2500)
        draw_set = []
        seen_ids = set()
        for idx_r, r in enumerate(rows):
            if r["name"] in corner_by_name or (idx_r % step == 0):
                draw_set.append(r)
                seen_ids.add(id(r))

        comp_items = []
        self._fb_teach_map = {}
        fb_r90 = _fullboard_is_rot90(H, float(np.mean(gxs)), float(np.mean(gys)))
        for r in draw_set:
            fx, fy = project_fullboard_point(H, r["gx"], r["gy"])
            c_entry = corner_by_name.get(r["name"])
            is_beacon = c_entry is not None
            if is_beacon:
                bw = bh = max(r["obb_w"] * px, r["obb_l"] * py, beacon_px)
                tag = f"{c_entry['corner']}:{r['name']}"
                lbl_txt = f"{'✓' if c_entry.get('fx') is not None else '●'}{c_entry['corner']}:{r['name']}"
                rit = self.view.add_rect(fx - bw / 2.0, fy - bh / 2.0, bw, bh, "#00e5ff", 2.6, lbl_txt, fontsize=11)
            else:
                eff_ang = float(r.get("angle", 0.0)) + (90.0 if fb_r90 else 0.0)
                w_mm, h_mm = adapt_box_size_for_rotation(r["obb_l"], r["obb_w"], 0.0, eff_ang)
                bw = max(w_mm * px, min_box_px)
                bh = max(h_mm * py, min_box_px)
                tag = r["name"]
                rit = self.view.add_rect(fx - bw / 2.0, fy - bh / 2.0, bw, bh, "#ff8f00", 1.6)
            self._fb_teach_map[tag] = r
            comp_items.append({
                "ref": tag, "cx": fx, "cy": fy,
                "bw": bw, "bh": bh, "rect_item": rit,
                "is_beacon": is_beacon,
            })

        # 已標定錨點額外畫出藍色鎖定十字（不重複加文字避免與信標文字重疊）
        for c in self.fb_corners:
            if c.get("fx") is not None and c.get("fy") is not None:
                self.view.add_cross(c["fx"], c["fy"], "#1a73e8", 14, "")

        if start_breathing and comp_items:
            self.view.start_teach_select(comp_items, scope="fullboard")
        return comp_items

    def run_fullboard_crop(self):
        if self.img is None:
            self.notify("warn", "請先載入 AOI 大圖")
            return
        if (self.fb_transform is None or self.fb_transform.get("is_preview")) and self.solve_fullboard_fit(draw=False) is None:
            return
        rows = self._filtered_fb_rows(True)
        if not rows:
            self.notify("warn", "尚未匯入全板座標")
            return
        d_base = self.results_dir(create=True) or os.path.join(os.path.dirname(self.img_path) or ".", "fullboard_results")
        out_dir = os.path.join(d_base, f"{time.strftime('%Y%m%d_%H%M%S')}_fullboard_crops")
        os.makedirs(out_dir, exist_ok=True)
        H, px, py, pad_mm = self.fb_transform["H"], self.fb_transform["ppm_x"], self.fb_transform["ppm_y"], self.sp_fb_pad.value()
        cx_m = float(np.mean([r["gx"] for r in rows]))
        cy_m = float(np.mean([r["gy"] for r in rows]))
        fb_r90 = _fullboard_is_rot90(H, cx_m, cy_m)
        tiles, index_rows = [], []
        for idx, r in enumerate(rows):
            fx, fy = project_fullboard_point(H, r["gx"], r["gy"])
            eff_ang = float(r.get("angle", 0.0)) + (90.0 if fb_r90 else 0.0)
            w_mm, h_mm = adapt_box_size_for_rotation(r["obb_l"], r["obb_w"], 0.0, eff_ang)
            cw = max(12.0, (w_mm + 2.0 * pad_mm) * px)
            ch = max(12.0, (h_mm + 2.0 * pad_mm) * py)
            crop = safe_crop(self.img, fx, fy, cw, ch)
            fn = f"{idx + 1:04d}_{sanitize_segment(r['name'])}.png"
            imwrite_any(os.path.join(out_dir, fn), crop)
            index_rows.append([idx + 1, r["name"], round(fx, 1), round(fy, 1), fn])
            if len(tiles) < 36:
                t = cv2.resize(crop, (140, 140), interpolation=cv2.INTER_AREA)
                cv2.putText(t, r["name"][:14], (3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1)
                tiles.append(t)
        with open(os.path.join(out_dir, "crop_index.csv"), "w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(["No", "Name", "FOV_X", "FOV_Y", "File"])
            w.writerows(index_rows)
        if tiles:
            per = 6
            rows_img = []
            for i in range(0, len(tiles), per):
                chunk = tiles[i:i + per]
                while len(chunk) < per:
                    chunk.append(np.zeros_like(tiles[0]))
                rows_img.append(np.hstack(chunk))
            imwrite_any(os.path.join(out_dir, "_overview.png"), np.vstack(rows_img))
        msg = f"全板最終切圖完成（純影像模式）：共 {len(index_rows)} 顆 → {out_dir}"
        self.lb_fb_crop.setText(msg)
        self.notify("ok", msg)

    # ======================================================================
    #  公用槽、Recipe 讀寫、影像與幾何
    # ======================================================================

    def pick_root(self):
        d = QFileDialog.getExistingDirectory(self, "選公用槽根目錄", self.root() or "")
        if d:
            self.ed_root.set_path_silently(d)
            self.refresh_bd()

    def refresh_bd(self, silent=False):
        r = self.root()
        if r and os.path.isdir(r):
            opts = load_program_options(r)
            self.machine_models = list(opts["machine_models"])
            self.processes = list(opts["processes"])
            self.process_types = list(opts["process_types"])
            self.lb_opt_path.setText("設定來源：" + opts["source"])
            nas_cfg = os.path.join(r, "_config", "program_options.json")
            if not os.path.isfile(nas_cfg):
                save_program_options(
                    self.processes, self.process_types,
                    machine_models=self.machine_models,
                    root_dir=r, updated_by=self.ed_machine.text().strip(),
                )
            else:
                save_program_options(
                    self.processes, self.process_types,
                    machine_models=self.machine_models,
                    root_dir="", updated_by=self.ed_machine.text().strip(),
                )
                try:
                    ld = json.load(open(LOCAL_CONFIG_PATH, "r", encoding="utf-8")) if os.path.isfile(LOCAL_CONFIG_PATH) else {}
                    ld["last_root"] = r
                    with open(LOCAL_CONFIG_PATH, "w", encoding="utf-8") as f:
                        json.dump(ld, f, ensure_ascii=False, indent=2)
                except Exception:
                    pass

        self.all_programs = []
        if r and os.path.isdir(r):
            try:
                cand_dirs = [
                    e.name for e in os.scandir(r)
                    if e.name not in RESERVED_DIRS and e.is_dir()
                ]
            except Exception:
                cand_dirs = []
            if len(cand_dirs) <= 8:
                self.all_programs = sorted(n for n in cand_dirs if os.path.isfile(os.path.join(r, n, "recipe.json")))
            else:
                def _has_recipe(prog_n):
                    return prog_n if os.path.isfile(os.path.join(r, prog_n, "recipe.json")) else None
                with ThreadPoolExecutor(max_workers=min(16, len(cand_dirs))) as ex:
                    found = [x for x in ex.map(_has_recipe, cand_dirs) if x]
                self.all_programs = sorted(found)

        cur_txt = self.cb_program.currentText().strip()
        self._sync_option_widgets()
        self._apply_program_segment_filter(auto_select=False, keep_text=cur_txt if cur_txt else None)
        self.refresh_audit_log_view()
        if not silent:
            self.notify("info" if (r and os.path.isdir(r)) else "warn",
                        f"已重新整理公用槽：共 {len(self.all_programs)} 個程式" if (r and os.path.isdir(r)) else "公用槽根目錄不存在")

    def new_recipe(self):
        self.loaded_program_name = ""
        self.recipe = default_recipe()
        self.geo = self.grid = self.box = self.golden = None
        self.smd_bom = None
        self.measures, self.teach_anchors, self.results = [], [], []
        self.ppm_x = self.ppm_y = self.teach_unit_rect = self.teach_fit_result = None
        self.ppm_is_preview = False
        self._teach_preview_rect = None
        self.align_tpls = {"panel": [None], "unit": [None]}
        self.align_cur_idx = {"panel": 0, "unit": 0}
        self.unit_align_offsets = {}
        self._picking_blocks = False
        self.ed_device.clear()
        if hasattr(self, "ed_bd"):
            self.ed_bd.clear()
        self.recipe_to_ui()
        self._rebuild_cal_table()
        self.fill_refs()
        self.fill_results()
        self.view.clear_overlay(keep_measure=False)
        if not self.builder_mode:
            self._sync_compare_lock_ui()
        self.notify("info", "已建立空白 Recipe")

    def ui_to_recipe(self):
        p = self.recipe["panel"]
        bcols = normalize_block_cols(self.sp_cols.value(), self.sp_blocks.value(), self._block_cols)
        p.update(
            rows=self.sp_rows.value(), cols=sum(bcols), blocks=len(bcols), block_cols=list(bcols),
            unit_w=self.sp_uw.value(), unit_h=self.sp_uh.value(),
            pitch_x=self.sp_pitch_x.value() if hasattr(self, "sp_pitch_x") else float(p.get("pitch_x", 0.0) or 0.0),
            pitch_y=self.sp_pitch_y.value() if hasattr(self, "sp_pitch_y") else float(p.get("pitch_y", 0.0) or 0.0),
            ref_unit=self.sp_ref_unit.value() if hasattr(self, "sp_ref_unit") else int(p.get("ref_unit", 1) or 1),
            block_gap_mm=self.sp_block_gap.value() if hasattr(self, "sp_block_gap") else float(p.get("block_gap_mm", 0.0) or 0.0),
            start_corner=self.cb_corner.currentText().split()[-1], col_first=self.cb_dir.currentIndex() == 0,
            serpentine=self.ck_serp.isChecked(), mirror=self.ck_mirror.isChecked(),
            block_continuous=self.ck_blockc.isChecked(),
            skip_units=[int(x) for x in re.findall(r"\d+", self.ed_skip.text())],
        )
        c = self.recipe["coords"]
        c.setdefault("ref_offset_mm", {})
        c.update(
            unit=self.cb_unit.currentText(), origin=self.cb_origin.currentText().split()[-1],
            flip_x=self.ck_fx.isChecked(), flip_y=self.ck_fy.isChecked(), rot90=self.ck_r90.isChecked(),
            off_x=self.sp_ox.value(), off_y=self.sp_oy.value(),
            teach_anchors=list(self.teach_anchors),
            teach_unit_rect=list(self.teach_unit_rect) if self.teach_unit_rect is not None else None,
        )
        self.recipe["smd_bom"] = {
            "file": self.ed_smd_bom.text().strip() if hasattr(self, "ed_smd_bom") else "",
            "selected_type": (self.cb_smd_type.currentData() or "") if hasattr(self, "cb_smd_type") else "",
            "filter_nc": self.ck_smd_filter_nc.isChecked() if hasattr(self, "ck_smd_filter_nc") else True,
            "smd_types": list(self.smd_bom.get("smd_types", [])) if self.smd_bom else [],
            "rows": [dict(r) for r in self.smd_bom.get("rows", [])] if self.smd_bom else [],
        }
        self.recipe["alignment"]["mode"] = self.cb_align_mode.currentData() or "panel_first"
        self._sync_align_ui_to_recipe("panel")
        self._sync_align_ui_to_recipe("unit")
        tbl = parse_crop_mm_text(self.ed_crop.text())
        if tbl:
            self.recipe["crop_mm"] = tbl
        old_ref_search = dict(self.recipe.get("compare", {}).get("ref_search_mm", {}))
        old_spec_rules = {k: dict(v) for k, v in (self.recipe.get("compare", {}).get("spec_rules") or {}).items() if isinstance(v, dict)}
        self.recipe["compare"] = {
            "threshold": self.sp_thr.value(),
            "search_mm": self.sp_search.value(),
            "ref_search_mm": old_ref_search,
            "spec_rules": old_spec_rules,
            "vision_model": self.cb_vision_model.currentData() or "hybrid_aoi",
            "multi_light_recheck": self.ck_multi_light.isChecked(),
            "spectral_recheck": self.ck_spectral_recheck.isChecked(),
            "sec_threshold": self.sp_sec_thr.value(),
        }
        dev, bd_code, model, proc, ptype = self.program_parts()
        self.recipe["bd"] = self.bd()
        self.recipe["program"] = {"device": dev, "bd": bd_code, "machine_model": model, "process": proc, "process_type": ptype}
        fb_h = None
        if self.fb_transform and not self.fb_transform.get("is_preview") and self.fb_transform.get("H") is not None:
            fb_h = np.asarray(self.fb_transform["H"], dtype=float).tolist()
        self.recipe["fullboard"] = {
            "file": self.ed_fb_coord.text().strip() if hasattr(self, "ed_fb_coord") else "",
            "dedup": self.ck_fb_dedup.isChecked() if hasattr(self, "ck_fb_dedup") else True,
            "flip_x": self.ck_fb_fx.isChecked() if hasattr(self, "ck_fb_fx") else False,
            "flip_y": self.ck_fb_fy.isChecked() if hasattr(self, "ck_fb_fy") else True,
            "rot90": self.ck_fb_r90.isChecked() if hasattr(self, "ck_fb_r90") else False,
            "pad_mm": self.sp_fb_pad.value() if hasattr(self, "sp_fb_pad") else 0.30,
            "rows": list(self.fb_rows),
            "corners": [dict(c) for c in self.fb_corners],
            "H": fb_h,
            "ppm_x": float(self.fb_transform["ppm_x"]) if (fb_h and self.fb_transform) else None,
            "ppm_y": float(self.fb_transform["ppm_y"]) if (fb_h and self.fb_transform) else None,
            "mean_err": float(self.fb_transform.get("mean_err", 0.0)) if (fb_h and self.fb_transform) else None,
        }
        return self.recipe

    def recipe_to_ui(self):
        p = self.recipe["panel"]
        self.sp_rows.setValue(p["rows"])
        bcols = normalize_block_cols(p.get("cols", 10), p.get("blocks", 1), p.get("block_cols"))
        self._rebuild_block_cols_ui(bcols)
        self.sp_uw.setValue(p["unit_w"])
        self.sp_uh.setValue(p["unit_h"])
        if hasattr(self, "sp_pitch_x"):
            self.sp_pitch_x.setValue(float(p.get("pitch_x", 0.0) or 0.0))
        if hasattr(self, "sp_pitch_y"):
            self.sp_pitch_y.setValue(float(p.get("pitch_y", 0.0) or 0.0))
        if hasattr(self, "sp_ref_unit"):
            self.sp_ref_unit.setValue(max(1, int(p.get("ref_unit", 1) or 1)))
        if hasattr(self, "sp_block_gap"):
            self.sp_block_gap.setValue(float(p.get("block_gap_mm", 0.0) or 0.0))
        self.cb_corner.setCurrentIndex({"RB": 0, "LB": 1, "RT": 2, "LT": 3}.get(p["start_corner"], 0))
        self.cb_dir.setCurrentIndex(0 if p["col_first"] else 1)
        self.ck_serp.setChecked(p["serpentine"])
        self.ck_mirror.setChecked(p["mirror"])
        self.ck_blockc.setChecked(p["block_continuous"])
        self.ed_skip.setText(",".join(str(x) for x in p.get("skip_units", [])))
        self._refresh_block_anchor_label()

        c = self.recipe["coords"]
        for w in (self.cb_unit, self.cb_origin, self.ck_fx, self.ck_fy, self.ck_r90, self.sp_ox, self.sp_oy):
            w.blockSignals(True)
        self.cb_unit.setCurrentText(c["unit"])
        self.cb_origin.setCurrentIndex({"center": 0, "lb": 1, "lt": 2}.get(c["origin"], 0))
        self.ck_fx.setChecked(c["flip_x"])
        self.ck_fy.setChecked(c["flip_y"])
        self.ck_r90.setChecked(c["rot90"])
        self.sp_ox.setValue(c["off_x"])
        self.sp_oy.setValue(c["off_y"])
        for w in (self.cb_unit, self.cb_origin, self.ck_fx, self.ck_fy, self.ck_r90, self.sp_ox, self.sp_oy):
            w.blockSignals(False)

        self.teach_anchors = list(c.get("teach_anchors", []))
        self.teach_unit_rect = tuple(c["teach_unit_rect"]) if c.get("teach_unit_rect") else None
        self.ed_coord.set_path_silently(c.get("file", ""))
        self.lb_coordinfo.setText("座標 %d 顆（來自 recipe）" % len(c.get("rows", [])))
        self._refresh_teach_table()

        sb = self.recipe.get("smd_bom") or {}
        if sb.get("rows"):
            self.smd_bom = build_smd_bom_index(sb.get("rows"), file_path=sb.get("file", ""), smd_types=sb.get("smd_types"))
        else:
            self.smd_bom = None
        if hasattr(self, "ed_smd_bom"):
            self.ed_smd_bom.set_path_silently(sb.get("file", ""))
        if hasattr(self, "ck_smd_filter_nc"):
            self.ck_smd_filter_nc.blockSignals(True)
            self.ck_smd_filter_nc.setChecked(bool(sb.get("filter_nc", True)))
            self.ck_smd_filter_nc.blockSignals(False)
        self._rebuild_smd_type_combo(
            self.smd_bom["smd_types"] if self.smd_bom else [],
            selected=sb.get("selected_type", ""),
        )
        self._apply_smd_bom_to_coords(announce=False)

        al = self.recipe.setdefault("alignment", default_recipe()["alignment"])
        if "panel_marks" not in al:
            al["panel_marks"] = [al.get("panel_mark") or default_align_mark_cfg("大板 1")]
        if "unit_marks" not in al:
            al["unit_marks"] = [al.get("unit_mark") or default_align_mark_cfg("小板 1")]
        self.cb_align_mode.setCurrentIndex(max(0, self.cb_align_mode.findData(al.get("mode", "panel_first"))))
        self._rebuild_align_mark_table("panel")
        self._rebuild_align_mark_table("unit")
        self._sync_align_recipe_to_ui("panel")
        self._sync_align_recipe_to_ui("unit")
        self.ed_crop.setText(format_crop_mm_table(self.recipe["crop_mm"]))
        cp = self.recipe.get("compare", {})
        self.sp_thr.setValue(cp.get("threshold", 0.65))
        self.sp_search.setValue(cp.get("search_mm", 0.3))
        vm = cp.get("vision_model", "hybrid_aoi")
        self.cb_vision_model.setCurrentIndex(max(0, self.cb_vision_model.findData(vm)))
        self.onnx_model_path = OFFLINE_ONNX_ENGINE.discover_default_onnx()
        self.ck_multi_light.setChecked(bool(cp.get("multi_light_recheck", True)))
        self.ck_spectral_recheck.setChecked(bool(cp.get("spectral_recheck", True)))
        self.sp_sec_thr.setValue(float(cp.get("sec_threshold", 0.62)))
        self._refresh_sec_light_label()
        self.tb_map.setRowCount(0)
        for k, v in self.recipe.get("compmap", {}).items():
            self._map_add(k, v)

        fb = self.recipe.get("fullboard") or {}
        if hasattr(self, "ed_fb_coord"):
            for w in (self.ck_fb_dedup, self.ck_fb_fx, self.ck_fb_fy, self.ck_fb_r90):
                w.blockSignals(True)
            self.ck_fb_dedup.setChecked(bool(fb.get("dedup", True)))
            self.ck_fb_fx.setChecked(bool(fb.get("flip_x", False)))
            self.ck_fb_fy.setChecked(bool(fb.get("flip_y", True)))
            self.ck_fb_r90.setChecked(bool(fb.get("rot90", False)))
            for w in (self.ck_fb_dedup, self.ck_fb_fx, self.ck_fb_fy, self.ck_fb_r90):
                w.blockSignals(False)
            if hasattr(self, "sp_fb_pad"):
                self.sp_fb_pad.setValue(float(fb.get("pad_mm", 0.30)))
            self.ed_fb_coord.set_path_silently(fb.get("file", ""))
            self.fb_rows = list(fb.get("rows", []))
            self.fb_corners = [dict(c) for c in fb.get("corners", [])]
            if fb.get("H") is not None and fb.get("ppm_x") and fb.get("ppm_y"):
                err_val = float(fb.get("mean_err_px", fb.get("mean_err") or 0.0))
                self.fb_transform = {
                    "H": np.array(fb["H"], dtype=np.float64),
                    "ppm_x": float(fb["ppm_x"]),
                    "ppm_y": float(fb["ppm_y"]),
                    "mean_err_px": err_val,
                    "mean_err": err_val,
                    "errors": {},
                    "is_preview": False,
                    "mode": "已載入儲存之整板 Homography",
                }
                self.lb_fb_fit.setText(
                    f"已還原整板 Homography｜殘差 {err_val:.2f} px｜"
                    f"Pixel X {1000/self.fb_transform['ppm_x']:.3f} / Y {1000/self.fb_transform['ppm_y']:.3f} um/px"
                )
                self.lb_fb_fit.setStyleSheet("color: #137333; font-weight: bold;")
            else:
                self.fb_transform = None
                self.lb_fb_fit.setText("匯入全板座標檔後，點選右側閃爍呼吸點拉至實測元件，滿 3～4 點即完成形變擬合並同步 Pixel")
                self.lb_fb_fit.setStyleSheet("")
            if self.fb_rows:
                self.lb_fb_info.setText(f"已還原全板 CAD 座標共 {len(self.fb_rows)} 筆（來自 recipe）")
            else:
                self.lb_fb_info.setText("全板座標檔（選用）：尚未匯入（僅含 Global_X/Y 之全板 CAD 需要，可做整板形變擬合）")
            self._refresh_smd_mark_combo()
            self._rebuild_fb_corner_table()
            self._refresh_fb_targets_table()

    def _remember_local_last_program(self, prog_name):
        try:
            ld = json.load(open(LOCAL_CONFIG_PATH, "r", encoding="utf-8")) if os.path.isfile(LOCAL_CONFIG_PATH) else {}
            ld["last_root"] = self.root()
            ld["last_program"] = prog_name or ""
            with open(LOCAL_CONFIG_PATH, "w", encoding="utf-8") as f:
                json.dump(ld, f, ensure_ascii=False, indent=2)
        except Exception:
            pass

    def _get_machine_cfg(self):
        machs = self.recipe.get("machines", {}) or {}
        key = sanitize_segment(self.ed_machine.text()) or "machine"
        if key in machs:
            return machs[key]
        for v in machs.values():
            if isinstance(v, dict):
                return v
        return None

    def _set_program_fields(self, device, machine_model, process, process_type, bd_code=""):
        ws = [self.ed_device, self.cb_machine_model, self.cb_process, self.cb_process_type]
        if hasattr(self, "ed_bd"):
            ws.append(self.ed_bd)
        for w in ws:
            w.blockSignals(True)
        self.ed_device.setText(device)
        if hasattr(self, "ed_bd"):
            self.ed_bd.setText(bd_code or "")
        if machine_model:
            if self.cb_machine_model.findText(machine_model) < 0:
                self.cb_machine_model.addItem(machine_model)
            self.cb_machine_model.setCurrentText(machine_model)
        if process:
            if self.cb_process.findText(process) < 0:
                self.cb_process.addItem(process)
            self.cb_process.setCurrentText(process)
        if process_type:
            if self.cb_process_type.findText(process_type) < 0:
                self.cb_process_type.addItem(process_type)
            self.cb_process_type.setCurrentText(process_type)
        for w in ws:
            w.blockSignals(False)
        self._update_program_preview()

    @staticmethod
    def _is_bundled_fov_path(path):
        if not path:
            return False
        return os.path.basename(path).lower().startswith("fov_image.")

    @staticmethod
    def _find_program_fov_image(bdir, recipe=None):
        if not bdir or not os.path.isdir(bdir):
            return ""
        rel = (recipe or {}).get("fov_image", "") if isinstance(recipe, dict) else ""
        if rel:
            cand = os.path.join(bdir, os.path.basename(rel))
            if os.path.isfile(cand):
                return cand
        for ext in (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"):
            cand = os.path.join(bdir, "fov_image" + ext)
            if os.path.isfile(cand):
                return cand
        return ""

    def _save_program_fov_image(self, bdir, prev_bdir=""):
        """將建置程式用的 FOV 大圖複製／保存於程式資料夾內（fov_image.<ext>），跨電腦或原暫存圖移走仍可開啟。"""
        if not bdir:
            return ""
        os.makedirs(bdir, exist_ok=True)
        existing = self._find_program_fov_image(bdir, self.recipe)
        valid_exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

        if self.img is not None:
            # 若程式已有內建 FOV 大圖，且目前僅是在「比對」頁載入了待測板圖，不可誤覆蓋標準原圖
            if existing and self._img_loaded_from == "compare":
                self.recipe["fov_image"] = os.path.basename(existing)
                return existing

            src = normalize_file_path(self.img_path)
            ext = os.path.splitext(src)[1].lower() if src else ".png"
            if ext not in valid_exts:
                ext = ".png"
            dst = os.path.join(bdir, "fov_image" + ext)
            saved_ok = False

            if src and os.path.isfile(src):
                try:
                    if os.path.abspath(src) != os.path.abspath(dst):
                        shutil.copy2(src, dst)
                    saved_ok = True
                except Exception:
                    saved_ok = False
            if not saved_ok:
                dst = os.path.join(bdir, "fov_image.png")
                try:
                    imwrite_any(dst, self.img)
                    saved_ok = os.path.isfile(dst)
                except Exception:
                    saved_ok = False

            if saved_ok:
                # 清除舊副檔名的 fov_image.* 避免並存兩份
                for old_ext in valid_exts:
                    old_p = os.path.join(bdir, "fov_image" + old_ext)
                    if os.path.abspath(old_p) != os.path.abspath(dst) and os.path.isfile(old_p):
                        try:
                            os.remove(old_p)
                        except Exception:
                            pass
                if src and not self._is_bundled_fov_path(src):
                    self.recipe["fov_image_orig_name"] = os.path.basename(src)
                self.recipe["fov_image"] = os.path.basename(dst)
                self.img_path = dst
                self._img_loaded_from = "bundled"
                if hasattr(self, "ed_img"):
                    self.ed_img.set_path_silently(dst)
                if hasattr(self, "ed_cmp_img") and self.stack.currentIndex() == 1:
                    self.ed_cmp_img.set_path_silently(dst)
                return dst
            return existing

        if prev_bdir and os.path.abspath(prev_bdir) != os.path.abspath(bdir) and not existing:
            prev_fov = self._find_program_fov_image(prev_bdir, self.recipe)
            if prev_fov:
                dst = os.path.join(bdir, os.path.basename(prev_fov))
                try:
                    shutil.copy2(prev_fov, dst)
                    self.recipe["fov_image"] = os.path.basename(dst)
                    return dst
                except Exception:
                    pass
        if existing:
            self.recipe["fov_image"] = os.path.basename(existing)
        return existing

    def load_program_fov_image(self):
        name = self.loaded_program_name or self.bd()
        if not self.root() or not name:
            self.notify("warn", "請先開啟或指定程式")
            return
        bdir = os.path.join(self.root(), name)
        bundled = self._find_program_fov_image(bdir, self.recipe)
        if not bundled:
            self.notify("warn", "此程式資料夾內尚未保存內建 FOV 大圖，請先開圖並按「儲存 Recipe」")
            return
        self.load_image(bundled, source="bundled")
        self.notify("ok", f"已載入程式內建 FOV 大圖：{os.path.basename(bundled)}")

    def save_recipe(self, save_as=False):
        if not self.root():
            self.notify("warn", "請先指定公用槽根目錄")
            return False
        d, b, m_mod, p, t = self.program_parts()
        target_name = compose_program_name(d, m_mod, p, t, bd_code=b)
        if not target_name:
            self.notify("warn", "請填寫 Device 並選擇機型、製程與製程種類")
            return False
        if self._is_program_locked(target_name):
            self.notify("error", f"🔒 程式「{target_name}」目前正在主比對視窗掃檢使用中，禁止覆寫！請改存其他程式名稱。")
            return False
        prev_name = self.loaded_program_name
        prev_bdir = os.path.join(self.root(), prev_name) if prev_name else ""
        bdir = os.path.join(self.root(), target_name)
        os.makedirs(bdir, exist_ok=True)
        if prev_name and prev_name != target_name:
            src_g = os.path.join(prev_bdir, "golden")
            dst_g = os.path.join(bdir, "golden")
            if os.path.isdir(src_g) and not os.path.isdir(dst_g):
                try:
                    shutil.copytree(src_g, dst_g)
                except Exception:
                    pass
            src_a = os.path.join(prev_bdir, "align")
            dst_a = os.path.join(bdir, "align")
            if os.path.isdir(src_a) and not os.path.isdir(dst_a):
                try:
                    shutil.copytree(src_a, dst_a)
                except Exception:
                    pass
        self.loaded_program_name = target_name
        self.cb_program.setEditText(target_name)
        self.ui_to_recipe()
        self.map_to_recipe(quiet=True)
        bundled_fov = self._save_program_fov_image(bdir, prev_bdir=prev_bdir)
        m = sanitize_segment(self.ed_machine.text()) or "machine"
        if bundled_fov:
            self.recipe["last_image_path"] = bundled_fov
        elif self.img_path:
            self.recipe["last_image_path"] = self.img_path
        real_ppm_x = None if self.ppm_is_preview else self.ppm_x
        real_ppm_y = None if self.ppm_is_preview else self.ppm_y
        if self.geo is not None or self.measures or real_ppm_x is not None or self.img_path or bundled_fov:
            ppm_avg = self.geo.ppm if self.geo is not None else ((real_ppm_x + real_ppm_y) / 2.0 if (real_ppm_x and real_ppm_y) else None)
            self.recipe.setdefault("machines", {})[m] = {
                "box": list(self.box) if self.box is not None else None,
                "grid": self.grid,
                "ppm": ppm_avg,
                "measures": self.measures,
                "ppm_x": real_ppm_x,
                "ppm_y": real_ppm_y,
                "image": os.path.basename(bundled_fov or self.img_path),
                "image_path": bundled_fov or self.img_path,
            }
        adir = self.align_dir(create=True)
        if adir:
            for kind in ("panel", "unit"):
                for i, tpl in enumerate(self.align_tpls[kind]):
                    if tpl is not None:
                        imwrite_any(os.path.join(adir, f"{kind}_mark_{i}.png"), tpl)
        self.recipe["history"].append({"t": time.strftime("%Y-%m-%d %H:%M:%S"), "by": m, "action": "save as" if save_as else "save"})
        path = os.path.join(bdir, "recipe.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.recipe, f, ensure_ascii=False, indent=1)
        if not self.builder_mode:
            self._remember_local_last_program(target_name)
        self.refresh_bd(silent=True)
        if self.builder_mode and self.host_compare is not None:
            try:
                if (self.host_compare.root() and os.path.normcase(os.path.abspath(self.root()))
                        == os.path.normcase(os.path.abspath(self.host_compare.root()))):
                    self.host_compare.refresh_bd(silent=True)
            except Exception:
                pass
        elif not self.builder_mode:
            self._sync_compare_lock_ui()
        fov_note = "（含內建 FOV 大圖）" if bundled_fov else ""
        self.notify("ok", f"{'已另存程式' if save_as else 'Recipe 已儲存'}：{target_name}{fov_note}")
        return True

    def load_recipe(self, explicit_name=None):
        typed = self._clean_program_label(explicit_name or self.cb_program.currentText().strip())
        if not self.root() or not typed:
            self.notify("warn", "請先指定公用槽根目錄與程式名稱")
            return False
        if self._is_program_locked(typed):
            self.notify("error", f"🔒 程式「{typed}」目前正在主比對視窗掃檢使用中，禁止在「程式建立」視窗叫出！")
            return False
        t0 = time.time()
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            # 若使用者只打了模糊關鍵字並按開啟，自動取最關聯的第一筆
            name = typed
            bdir = os.path.join(self.root(), name)
            path = os.path.join(bdir, "recipe.json")
            loaded = None
            try:
                with open(path, "r", encoding="utf-8") as f:
                    loaded = json.load(f)
            except Exception:
                ranked = fuzzy_rank_programs(typed, self.all_programs)
                if ranked:
                    name = ranked[0]
                    if self._is_program_locked(name):
                        self.notify("error", f"🔒 程式「{name}」目前正在主比對視窗掃檢使用中，禁止在「程式建立」視窗叫出！")
                        return False
                    bdir = os.path.join(self.root(), name)
                    path = os.path.join(bdir, "recipe.json")
                    try:
                        with open(path, "r", encoding="utf-8") as f:
                            loaded = json.load(f)
                    except Exception:
                        loaded = None
            if loaded is None:
                self.notify("warn", "找不到程式：" + typed)
                return False
            if self._is_program_locked(name):
                self.notify("error", f"🔒 程式「{name}」目前正在主比對視窗掃檢使用中，禁止在「程式建立」視窗叫出！")
                return False

            self.loaded_program_name = name
            self.cb_program.setEditText(name)
            self.recipe = default_recipe(name)
            for k, v in loaded.items():
                if isinstance(v, dict) and isinstance(self.recipe.get(k), dict):
                    self.recipe[k].update(v)
                else:
                    self.recipe[k] = v

            prog = self.recipe.get("program", {})
            if prog.get("device") and prog.get("process") and prog.get("process_type"):
                self._set_program_fields(
                    prog["device"],
                    prog.get("machine_model") or (self.machine_models[0] if self.machine_models else "ALL"),
                    prog["process"],
                    prog["process_type"],
                    bd_code=prog.get("bd", ""),
                )
            else:
                p_dev, p_bd, p_mod, p_proc, p_type = parse_program_name(
                    name, self.machine_models, self.processes, self.process_types
                )
                self._set_program_fields(p_dev, p_mod, p_proc, p_type, bd_code=p_bd)

            adir = self.align_dir(create=False)
            gdir = self.golden_dir(create=False)
            mach = self._get_machine_cfg()
            bundled_img = self._find_program_fov_image(bdir, self.recipe)
            legacy_img = normalize_file_path((mach or {}).get("image_path") or self.recipe.get("last_image_path") or "")
            target_img = bundled_img or (legacy_img if (legacy_img and os.path.isfile(legacy_img)) else "")
            keep_cmp_img = (self.stack.currentIndex() == 0 and self.img is not None and self._img_loaded_from == "compare")
            need_reload_img = bool(
                (not keep_cmp_img) and target_img
                and ((not self.img_path) or (os.path.abspath(target_img) != os.path.abspath(self.img_path)))
            )

            panel_cnt = len(self._align_list("panel"))
            unit_cnt = len(self._align_list("unit"))

            def _load_align_worker():
                out = {"panel": [None] * panel_cnt, "unit": [None] * unit_cnt}
                if not adir:
                    return out
                try:
                    afiles = {e.name for e in os.scandir(adir) if e.is_file()}
                except Exception:
                    return out
                for kind, cnt in (("panel", panel_cnt), ("unit", unit_cnt)):
                    for i in range(cnt):
                        fn_new = f"{kind}_mark_{i}.png"
                        fn_old = f"{kind}_mark.png"
                        if fn_new in afiles:
                            out[kind][i] = imread_any(os.path.join(adir, fn_new))
                        elif i == 0 and fn_old in afiles:
                            out[kind][i] = imread_any(os.path.join(adir, fn_old))
                return out

            # 併發預載：同時讀取「FOV 大圖＋標準件單檔快取包＋對位樣板」，主執行緒同步完成 recipe_to_ui()
            with ThreadPoolExecutor(max_workers=3) as ex:
                fut_align = ex.submit(_load_align_worker)
                fut_img = ex.submit(imread_any, target_img) if need_reload_img else None
                fut_pack = ex.submit(self._load_golden_pack, gdir) if gdir else None
                self.align_tpls = fut_align.result()
                self.recipe_to_ui()
                preloaded_img = fut_img.result() if fut_img is not None else None
                preloaded_pack = fut_pack.result() if fut_pack is not None else None

            img_note = ""
            if keep_cmp_img:
                if mach:
                    self.apply_machine(mach)
                img_note = f"（保留目前比對大圖：{os.path.basename(self.img_path)}）"
            elif target_img:
                if need_reload_img:
                    self.load_image(target_img, source="bundled" if bundled_img else "program", preloaded_img=preloaded_img)
                elif mach:
                    self.apply_machine(mach)
                if bundled_img:
                    orig_n = self.recipe.get("fov_image_orig_name") or os.path.basename(bundled_img)
                    img_note = f"（已載入程式內建 FOV 大圖：{orig_n}）"
                else:
                    img_note = f"（已載入原路徑大圖：{os.path.basename(target_img)}，按儲存 Recipe 可複製進程式資料夾）"
            else:
                if mach:
                    self.apply_machine(mach)
                if legacy_img:
                    img_note = "（此舊版程式尚未內嵌 FOV 大圖且原暫存檔已不在原位，請重新開圖並儲存 Recipe）"

            if preloaded_pack is not None or (gdir and os.path.isfile(os.path.join(gdir, "golden.json"))):
                self.load_golden(silent=True, preloaded_pack=preloaded_pack)
            else:
                self.golden = None
                self.fill_refs()
                self.lb_goldinfo.setText("此程式尚無標準件")
            if not self.builder_mode:
                self._remember_local_last_program(name)
                self._sync_compare_lock_ui()
            dt = time.time() - t0
            self.notify("ok", f"已開啟程式：{name}{img_note}（耗時 {dt:.2f} 秒）")
            return True
        finally:
            QApplication.restoreOverrideCursor()

    def apply_machine(self, mach):
        if mach.get("measures"):
            self.measures = [dict(m, axis=m.get("axis", "Y" if classify_measure(m.get("dx", 0), m.get("dy", 0)) == "Y" else "X")) for m in mach["measures"]]
            self._rebuild_cal_table()
        if mach.get("ppm_x") and mach.get("ppm_y"):
            self.ppm_x, self.ppm_y = float(mach["ppm_x"]), float(mach["ppm_y"])
            self.ppm_is_preview = False
            self.lb_cal.setText(f"比例尺（已載入）：X {1000/self.ppm_x:.3f} / Y {1000/self.ppm_y:.3f} um/px")
        if mach.get("grid") and self.img is not None:
            g = mach["grid"]
            if len(g) == 2 and len(g[0]) == self.sp_cols.value() and len(g[1]) == self.sp_rows.value():
                self.grid = ([tuple(x) for x in g[0]], [tuple(x) for x in g[1]])
                self.box = tuple(mach["box"]) if mach.get("box") else None
                self.rebuild_geo(quiet=True)
        elif mach.get("box") and self.img is not None:
            self.box = tuple(mach["box"])
            self.grid = None
            self.rebuild_geo(quiet=True)

    def pick_image(self, source=None):
        p, _ = QFileDialog.getOpenFileName(self, "AOI 大圖", "", "影像 (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)")
        if p:
            self.load_image(p, source=source)

    def load_image(self, path, source=None, preloaded_img=None):
        path = normalize_file_path(path)
        if not path:
            return
        img = preloaded_img if preloaded_img is not None else imread_any(path)
        if img is None:
            self.notify("error", "讀不到影像：" + path)
            return
        prev_img_path = getattr(self, "img_path", "")
        self.img = img
        self.img_path = path
        if prev_img_path and os.path.normpath(prev_img_path) != os.path.normpath(path):
            self._unit_comp_overrides = {}
            self._unit_override_ctx = None
        if source is None:
            if self._is_bundled_fov_path(path):
                source = "bundled"
            else:
                source = "compare" if self.stack.currentIndex() == 0 else "program"
        self._img_loaded_from = source
        self.ed_img.set_path_silently(path)
        self.ed_cmp_img.set_path_silently(path)
        pix = np2pix(img)
        self.view.set_image(pix)
        if hasattr(self, "cmp_board_view"):
            self.cmp_board_view.set_image(pix)
        self.geo = self.grid = self.box = None
        self.unit_align_offsets = {}
        tag_src = "［程式內建原圖］" if source == "bundled" else ""
        self.lb_status.setText(f"影像 {img.shape[1]} × {img.shape[0]} px｜{os.path.basename(path)} {tag_src}".strip())
        mach = self._get_machine_cfg()
        if mach:
            self.apply_machine(mach)
        auto_breath_note = ""
        if self.stack.currentIndex() == 1 and self.prog_tabs.currentIndex() == 0 and self.geo is None:
            if self.fb_rows:
                self._recompute_fb_progressive(draw=True, start_breathing=True)
            elif self.recipe["coords"].get("rows") and not self.teach_anchors and self.teach_unit_rect is None:
                self.start_teach_interactive(auto_from_import=True)
                auto_breath_note = " → 已自動跳出首顆呼吸框，請拖曳對角 2 顆定位"
            elif self.recipe["coords"].get("rows") and self.teach_unit_rect is not None and self.ppm_x is not None:
                self.draw_comps(quiet=True, fit_unit=False)
        self.notify("ok", f"已載入大圖：{os.path.basename(path)}（{img.shape[1]}×{img.shape[0]} px）{auto_breath_note}")

    def start_box_pick(self):
        if self.img is None or self.ppm_x is None:
            self.notify("warn", "請先載入大圖並定義比例尺")
            return
        self.view.start_pick("box")
        self.notify("info", "手動對角定位：點左上片左上角，再點右下片右下角")

    def on_box_picked(self, x0, y0, x1, y1):
        target = self.view.pick_target
        if target == "measure":
            dist = math.hypot(x1 - x0, y1 - y0)
            if dist < 2 or not (0 <= self._active_measure_row < len(self.measures)):
                return
            idx = self._active_measure_row
            m = self.measures[idx]
            m.update(dx=x1 - x0, dy=y1 - y0, px=dist, x0=x0, y0=y0, x1=x1, y1=y1)
            self.view.set_measure_line(x0, y0, x1, y1, "#4285f4", 2.5, f"{m.get('axis','X')}: {dist:.1f} px")
            self._rebuild_cal_table()
            self.tb_cal.selectRow(idx)
            ed = self.tb_cal.cellWidget(idx, 3)
            if isinstance(ed, QLineEdit) and not ed.text().strip():
                ed.setFocus()
            self.notify("ok", f"第 {idx + 1} 列標註完成：{dist:.1f} px，請填寫實際 mm")
            return
        if target == "unit_fov":
            self.view.pick_mode = False
            self.view.setCursor(Qt.ArrowCursor)
            self.view.hide_hud()
            rx0, rx1 = sorted((x0, x1))
            ry0, ry1 = sorted((y0, y1))
            wpx, hpx = rx1 - rx0, ry1 - ry0
            if wpx < 5 or hpx < 5:
                return
            self.teach_unit_rect = (rx0, ry0, wpx, hpx)
            self._teach_preview_rect = None
            self.sp_uw.setValue(wpx / self.ppm_x)
            self.sp_uh.setValue(hpx / self.ppm_y)
            self.ui_to_recipe()
            if self.geo is not None:
                self.rebuild_geo(quiet=True)
            if self.teach_anchors:
                self.recompute_teach_in(redraw=True, announce=False)
                self.notify("ok", f"首顆大小已定義（{wpx/self.ppm_x:.3f} × {hpx/self.ppm_y:.3f} mm），已定位元件自動鎖定不跑位！可接著至步驟 3 展開陣列")
            else:
                self.draw_comps(quiet=True, fit_unit=True)
                self.notify("ok", f"已由 FOV 定義單片：{wpx/self.ppm_x:.3f} × {hpx/self.ppm_y:.3f} mm")
            return
        if target == "adj_pitch":
            self.view.pick_mode = False
            self.view.setCursor(Qt.ArrowCursor)
            self.view.hide_hud()
            if self.teach_unit_rect is None or self.ppm_x is None or self.ppm_y is None:
                return
            ux0, uy0, uw, uh = self.teach_unit_rect
            ucx, ucy = ux0 + uw / 2.0, uy0 + uh / 2.0
            acx, acy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
            dx, dy = abs(acx - ucx), abs(acy - ucy)
            updated = []
            if dx >= uw * 0.45:
                self.sp_pitch_x.setValue(dx / self.ppm_x)
                updated.append(f"Pitch X = {dx / self.ppm_x:.3f} mm")
            if dy >= uh * 0.45:
                self.sp_pitch_y.setValue(dy / self.ppm_y)
                updated.append(f"Pitch Y = {dy / self.ppm_y:.3f} mm")
            if not updated:
                self.notify("warn", "所框位置與基準單顆過近，請框選相鄰的下一顆 Unit")
                return
            self.expand_array_from_single_unit(quiet=False)
            return
        if target == "block_anchor":
            cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
            bas = self.recipe["panel"].setdefault("block_anchors", [])
            total = max(1, int(self.sp_blocks.value()))
            bas.append([round(cx, 1), round(cy, 1)])
            done_n = len(bas)
            self._refresh_block_anchor_label()
            self.view.add_cross(cx, cy, "#ff6d00", 14, f"B#{done_n} ✓")
            if done_n < total:
                nxt_tag = f"（{self._block_cols[done_n]} 欄）" if (len(self._block_cols) > done_n and total > 1) else ""
                self.view.start_pick("block_anchor")
                self.view.show_hud(
                    f"Block {done_n}/{total} 完成 ✓！請繼續框選 Block {done_n + 1}/{total}{nxt_tag} 最右下角固定元件（右鍵取消）",
                    "rgba(19, 115, 51, 238)",
                )
                self.notify("ok", f"Block {done_n}/{total} 已完成 ✓！請繼續框選 Block {done_n + 1}/{total}{nxt_tag} 最右下角固定元件")
            else:
                self._picking_blocks = False
                self._refresh_block_anchor_label()
                self.view.pick_mode = False
                self.view.setCursor(Qt.ArrowCursor)
                self.view.hide_hud()
                if self.geo is not None or self.box is not None or (self.recipe["panel"].get("expand_from_unit") and self.teach_unit_rect is not None):
                    self.rebuild_geo(quiet=True)
                    if self.geo is not None:
                        self._sync_single_unit_and_marks_to_geo(sync_teach_rect=False)
                        if self._has_learned_unit_marks():
                            self.align_test_all_units_on_board(draw=False)
                        self.lb_pitch.setText(f"間距：X {self.geo.pitch_x:.3f} / Y {self.geo.pitch_y:.3f} mm")
                        self.draw_units()
                self.notify("ok", f"全部 {total}/{total} 個 Block 最右下角固定元件框選完成 ✓")
            return
        if target == "fb_corner":
            idx = self._active_fb_corner_idx
            if 0 <= idx < len(self.fb_corners):
                cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
                self.fb_corners[idx]["fx"], self.fb_corners[idx]["fy"] = cx, cy
                self.view.add_cross(cx, cy, "#1a73e8", 12, self.fb_corners[idx]["corner"])
                self._rebuild_fb_corner_table()
                if sum(1 for c in self.fb_corners if c["fx"] is not None) >= 4:
                    self.solve_fullboard_fit(draw=True)
            return
        if target in ("panel_mark", "panel_search", "unit_mark", "unit_search"):
            kind, role = target.split("_", 1)
            rx0, rx1 = sorted((x0, x1))
            ry0, ry1 = sorted((y0, y1))
            if rx1 - rx0 < 4 or ry1 - ry0 < 4:
                return
            idx = self.align_cur_idx[kind]
            cfg = self._align_cfg(kind, idx)
            if kind == "panel":
                if role == "mark":
                    cfg["mark_rect"] = [rx0, ry0, rx1, ry1]
                    cfg["ref_center"] = [(rx0 + rx1) / 2.0, (ry0 + ry1) / 2.0]
                    self._set_align_tpl("panel", safe_crop(self.img, (rx0 + rx1) / 2.0, (ry0 + ry1) / 2.0, rx1 - rx0, ry1 - ry0), idx)
                    if not cfg.get("search_rect"):
                        H, W = self.img.shape[:2]
                        pad = max(60, int(max(rx1 - rx0, ry1 - ry0) * 1.5))
                        cfg["search_rect"] = [max(0, rx0 - pad), max(0, ry0 - pad), min(W, rx1 + pad), min(H, ry1 + pad)]
                    self._rebuild_align_mark_table("panel")
                    self.align_test_now("panel", idx=idx)
                else:
                    cfg["search_rect"] = [rx0, ry0, rx1, ry1]
                    self._rebuild_align_mark_table("panel")
                    self._redraw_align_overlays()
                    if self._align_tpl("panel", idx) is not None:
                        self.align_test_now("panel", idx=idx)
            else:
                ur = self._unit_mark_base_rect(cfg)
                if ur is None:
                    return
                ux, uy, uw, uh = ur
                rel = [rx0 - ux, ry0 - uy, rx1 - ux, ry1 - uy]
                if role == "mark":
                    cfg["mark_rect"] = rel
                    cfg["abs_mark_rect"] = [rx0, ry0, rx1, ry1]
                    rcx, rcy = (rel[0] + rel[2]) / 2.0, (rel[1] + rel[3]) / 2.0
                    cfg["ref_center"] = [rcx, rcy]
                    if self.ppm_x and self.ppm_y:
                        cfg["cad_x"] = round((rcx - uw / 2.0) / self.ppm_x, 4)
                        cfg["cad_y"] = round((uh / 2.0 - rcy) / self.ppm_y, 4)
                    self._set_align_tpl("unit", safe_crop(self.img, (rx0 + rx1) / 2.0, (ry0 + ry1) / 2.0, rx1 - rx0, ry1 - ry0), idx)
                    if not cfg.get("search_rect"):
                        pad = max(24, int(max(rx1 - rx0, ry1 - ry0) * 1.2))
                        cfg["search_rect"] = [rel[0] - pad, rel[1] - pad, rel[2] + pad, rel[3] + pad]
                        cfg["abs_search_rect"] = [rx0 - pad, ry0 - pad, rx1 + pad, ry1 + pad]
                    self._sync_align_recipe_to_ui("unit")
                    self._rebuild_align_mark_table("unit")
                    if self.geo is not None:
                        self.align_test_all_units_on_board(draw=True)
                    else:
                        self.align_test_now("unit", idx=idx, urect=ur)
                else:
                    cfg["search_rect"] = rel
                    cfg["abs_search_rect"] = [rx0, ry0, rx1, ry1]
                    self._rebuild_align_mark_table("unit")
                    if self.geo is not None:
                        if self._has_learned_unit_marks():
                            self.align_test_all_units_on_board(draw=True)
                        else:
                            self.draw_units()
                    else:
                        self._redraw_align_overlays()
                        if self._align_tpl("unit", idx) is not None:
                            self.align_test_now("unit", idx=idx, urect=ur)
            return

        self.ui_to_recipe()
        self.recipe["panel"]["expand_from_unit"] = False
        self.box, self.grid = (x0, y0, x1, y1), None
        self.rebuild_geo()
        if self.geo is not None:
            self._sync_single_unit_and_marks_to_geo(sync_teach_rect=True)
            if hasattr(self, "sp_pitch_x"):
                self.sp_pitch_x.blockSignals(True)
                self.sp_pitch_x.setValue(self.geo.pitch_x)
                self.sp_pitch_x.blockSignals(False)
            if hasattr(self, "sp_pitch_y"):
                self.sp_pitch_y.blockSignals(True)
                self.sp_pitch_y.setValue(self.geo.pitch_y)
                self.sp_pitch_y.blockSignals(False)
            self.lb_pitch.setText(f"間距：X {self.geo.pitch_x:.3f} / Y {self.geo.pitch_y:.3f} mm")
            u_sum = self.align_test_all_units_on_board(draw=False) if self._has_learned_unit_marks() else None
            self.draw_units()
            u_note = f"｜小板金點逐片自動對位通過 {u_sum['passed_units']}/{u_sum['total_units']} 片" if u_sum else ""
            c_note = "｜單顆元件已同步展開至全板" if (self.recipe["coords"].get("rows") and self.ck_show_expanded_comps.isChecked()) else ""
            self.notify("ok", f"全板陣列完成（{self.geo.rows}×{self.geo.cols}，Pitch X {self.geo.pitch_x:.3f} / Y {self.geo.pitch_y:.3f} mm）{c_note}{u_note}")

    def ensure_geo(self, quiet=False):
        has_unit_expand = bool(self.recipe["panel"].get("expand_from_unit") and self.teach_unit_rect is not None)
        if self.img is None or self.ppm_x is None or (self.grid is None and self.box is None and not has_unit_expand):
            if not quiet:
                self.notify("warn", "請先載入大圖、定義比例尺並完成單顆 Pitch 展開或陣列定位")
            return False
        self.rebuild_geo(quiet=quiet)
        if self.geo is None:
            return False
        self.numbering = self._current_numbering_map()
        return True

    def rebuild_geo(self, quiet=False):
        self.ui_to_recipe()
        if self.ppm_x is None or self.ppm_y is None:
            self.geo = None
            return
        try:
            if self.grid is not None:
                cs, rs = self.grid
                p = self.recipe["panel"]
                if len(cs) != int(p["cols"]) or len(rs) != int(p["rows"]):
                    self.grid = None
                    self.geo = Geometry(self.recipe, self.ppm_x, self.ppm_y, box=self.box) if self.box is not None else None
                    return
                self.geo = Geometry(self.recipe, self.ppm_x, self.ppm_y, grid=self.grid)
            elif self.recipe["panel"].get("expand_from_unit") and self.teach_unit_rect is not None:
                ua = self._unit_anchor_from_ui()
                if ua is not None:
                    self.geo = Geometry(self.recipe, self.ppm_x, self.ppm_y, unit_anchor=ua)
                    self.box = tuple(self.geo.box())
                elif self.box is not None:
                    self.geo = Geometry(self.recipe, self.ppm_x, self.ppm_y, box=self.box)
            elif self.box is not None:
                self.geo = Geometry(self.recipe, self.ppm_x, self.ppm_y, box=self.box)
        except Exception as e:
            self.geo = None
            if not quiet:
                self.notify("error", f"幾何計算錯誤：{e}")

    def auto_grid(self):
        if self.img is None or self.ppm_x is None:
            self.notify("warn", "請先載入大圖並定義比例尺")
            return
        self.ui_to_recipe()
        p = self.recipe["panel"]
        res = detect_grid(self.img, p["rows"], p["cols"], self.box) or detect_grid(self.img, p["rows"], p["cols"], None)
        if res is None:
            self.notify("warn", f"找不到 {p['rows']} 列 × {p['cols']} 欄")
            return
        self.grid = res
        self.rebuild_geo()
        if self.geo is not None:
            self.lb_pitch.setText(f"間距：X {self.geo.pitch_x:.3f} / Y {self.geo.pitch_y:.3f} mm")
            self.draw_units()
            self.notify("ok", f"自動偵測 {p['cols']} 欄 × {p['rows']} 列完成")

    def unit_rect_by_no(self, n):
        for rc, num in self.numbering.items():
            if num == n:
                return self.geo.unit_rect(*rc)
        return None

    def draw_units(self):
        if not self.ensure_geo():
            return
        self.view.clear_overlay(keep_measure=True)
        skip = set(self.recipe["panel"]["skip_units"])
        _, _, w0, h0 = self.geo.unit_rect(0, 0)
        fs = int(max(6, min(w0 * 0.35, h0 * 0.15, 48)))
        ref_u = int(self.sp_ref_unit.value()) if hasattr(self, "sp_ref_unit") else 1
        show_comps = bool(
            self.recipe["coords"].get("rows")
            and (not hasattr(self, "ck_show_expanded_comps") or self.ck_show_expanded_comps.isChecked())
        )
        for (r, c), n in self.numbering.items():
            x, y, w, h = self.geo.unit_rect(r, c)
            self.view.add_rect(x, y, w, h, "#9aa0a6" if n in skip else "#00bcd4", 1.5, n, fs)
            if show_comps and n not in skip:
                uoff = self.unit_align_offsets.get(n)
                ux_eff = x + uoff["dx"] if (uoff and uoff.get("ok")) else x
                uy_eff = y + uoff["dy"] if (uoff and uoff.get("ok")) else y
                comp_col = "#ff6d00" if n == ref_u else "#fb8c00"
                comp_w = 1.6 if n == ref_u else 1.1
                for _rf, cx, cy, sw, sh in self.comp_px_list((ux_eff, uy_eff, w, h)):
                    bw, bh = max(sw, 6.0), max(sh, 6.0)
                    self.view.add_rect(cx - bw / 2.0, cy - bh / 2.0, bw, bh, comp_col, comp_w)
        if self.geo.blocks > 1:
            col_cursor = 0
            for b, cnt in enumerate(self.geo.block_cols):
                x0, y0, _, _ = self.geo.unit_rect(0, col_cursor)
                x1, y1, w1, h1 = self.geo.unit_rect(self.geo.rows - 1, col_cursor + cnt - 1)
                self.view.add_rect(
                    x0 - 3, y0 - 3, (x1 + w1 - x0) + 6, (y1 + h1 - y0) + 6,
                    "#f57c00", 2.0, None, dashed=True,
                )
                t = QGraphicsTextItem(f"B{b + 1} ({cnt}欄)")
                t.setDefaultTextColor(QColor("#e65100"))
                f = QFont()
                f.setPointSize(11)
                f.setBold(True)
                t.setFont(f)
                t.setFlag(QGraphicsTextItem.ItemIgnoresTransformations, True)
                t.setPos(x0 - 3, max(0.0, y0 - max(26.0, h0 * 0.45)))
                t.setZValue(8)
                self.view.scene_.addItem(t)
                self.view.overlay.append(t)
                col_cursor += cnt
        # 繪製小板對位金點：若已完成逐片自動對位則畫出每片實際抓到的綠／紅框與搜尋框；否則畫理論展開紫／綠框
        if self.unit_align_offsets:
            for (_rc), n in sorted(self.numbering.items(), key=lambda kv: kv[1]):
                uoff = self.unit_align_offsets.get(n)
                if not uoff:
                    continue
                for mk in uoff.get("marks", []):
                    sx0, sy0, sx1, sy1 = mk["roi"]
                    rx, ry, rw, rh = mk["rect"]
                    ok_m = bool(mk.get("ok"))
                    self.view.add_rect(sx0, sy0, sx1 - sx0, sy1 - sy0, "#81c784" if ok_m else "#ff9800", 1.1, None, dashed=True)
                    lbl = f"{mk['name']} {mk['score']:.2f}" if (n == ref_u or not ok_m) else None
                    self.view.add_rect(rx, ry, rw, rh, "#34a853" if ok_m else "#ea4335", 2.0 if ok_m else 2.2, lbl, 9)
        else:
            for em in self.expanded_unit_marks():
                mr, sr = em["mark_rect"], em["search_rect"]
                if em["is_base"]:
                    self.view.add_rect(sr[0], sr[1], sr[2] - sr[0], sr[3] - sr[1], "#ab47bc", 1.8, None, dashed=True)
                    self.view.add_rect(mr[0], mr[1], mr[2] - mr[0], mr[3] - mr[1], "#137333", 2.2, f"{em['name']}@U#{em['unit_no']}", 9)
                else:
                    self.view.add_rect(sr[0], sr[1], sr[2] - sr[0], sr[3] - sr[1], "#ce93d8", 1.0, None, dashed=True)
                    self.view.add_rect(mr[0], mr[1], mr[2] - mr[0], mr[3] - mr[1], "#9c27b0", 1.5, None)

    def comp_px_list(self, urect):
        c = self.recipe["coords"]
        k = UNIT_TO_MM[c["unit"]]
        px = self.geo.ppm_x if self.geo is not None else self.ppm_x
        py = self.geo.ppm_y if self.geo is not None else self.ppm_y
        off_map = c.get("ref_offset_mm") or {}
        b_rot90 = bool(c.get("rot90", False))
        out = []
        for r in c["rows"]:
            cx, cy = comp_center_px(urect, r["x"] * k, r["y"] * k, px, py, c)
            odx, ody = off_map.get(r["ref"], (0.0, 0.0))
            cx += float(odx) * px
            cy += float(ody) * py
            cw_mm, ch_mm = crop_size_xy_mm(r["ref"], self.recipe["crop_mm"], rot_deg=r.get("rot", 0.0), board_rot90=b_rot90)
            out.append((r["ref"], cx, cy, cw_mm * px, ch_mm * py))
        return out

    def draw_comps(self, quiet=False, fit_unit=True):
        if self.img is None or self.ppm_x is None:
            return []
        urect = self._active_teach_unit_rect(allow_preview=True)
        if urect is None or not self.recipe["coords"]["rows"]:
            return []
        has_real_unit = (self._active_teach_unit_rect(allow_preview=False) is not None)
        self.ui_to_recipe()
        self.view.clear_overlay(keep_measure=True)
        x, y, w, h = urect
        px_list = self.comp_px_list(urect)
        if has_real_unit:
            self.view.add_rect(x, y, w, h, "#34a853", 2.5, "UNIT", 11)
            fit_rect = (x, y, w, h)
        else:
            if px_list:
                xs = [p[1] for p in px_list]
                ys = [p[2] for p in px_list]
                pad = 16.0
                gx0, gy0 = min(xs) - pad, min(ys) - pad
                gw, gh = max(max(xs) - min(xs) + pad * 2.0, 40.0), max(max(ys) - min(ys) + pad * 2.0, 40.0)
            else:
                gx0, gy0, gw, gh = x, y, w, h
            lbl = "首顆已定位（下一步：框選首顆大小）" if (len(self.teach_anchors) >= 2 and not self.ppm_is_preview) else "首顆浮動範圍（拖曳對角 2 顆定位）"
            self.view.add_rect(gx0, gy0, gw, gh, "#00897b", 2.0, lbl, 10, dashed=True)
            fit_rect = (gx0, gy0, gw, gh)
        comp_items = []
        for ref, cx, cy, sw, sh in px_list:
            bw, bh = max(sw, 8.0), max(sh, 8.0)
            rect_it = self.view.add_rect(cx - bw / 2.0, cy - bh / 2.0, bw, bh, "#ff8f00", 1.8)
            self.view.add_rect(cx - 2, cy - 2, 4, 4, "#ea4335", 1.5)
            comp_items.append({"ref": ref, "cx": cx, "cy": cy, "bw": bw, "bh": bh, "rect_item": rect_it})
        for a in self.teach_anchors:
            self.view.add_cross(a["fx"], a["fy"], "#1a73e8", 10, f"T:{a['ref']}")
        if fit_unit:
            fx, fy, fw, fh = fit_rect
            self.view.fitInView(QRectF(fx - fw * 0.25, fy - fh * 0.25, fw * 1.5, fh * 1.5), Qt.KeepAspectRatio)
        return comp_items

    def on_view_clicked(self, x, y):
        if self.geo is None:
            return
        for rc, n in self.numbering.items():
            ux, uy, uw, uh = self.geo.unit_rect(*rc)
            if ux <= x <= ux + uw and uy <= y <= uy + uh:
                self.lb_status.setText(f"點到第 {n} 片（列 {rc[0]+1} 欄 {rc[1]+1}）")
                return

    # ======================================================================
    #  標準件與代料（直接存於 <程式名稱>/golden/）
    # ======================================================================

    def ref_dir(self, ref, create=True):
        gdir = self.golden_dir(create=create)
        if not gdir:
            return ""
        d = os.path.join(gdir, "refs", ref)
        if create:
            os.makedirs(d, exist_ok=True)
        return d

    def ref_meta(self, ref):
        d = self.ref_dir(ref, create=False)
        p = os.path.join(d, "meta.json") if d else ""
        return json.load(open(p, "r", encoding="utf-8")) if (p and os.path.isfile(p)) else {}

    def ref_meta_save(self, ref, meta):
        d = self.ref_dir(ref, create=True)
        if d:
            with open(os.path.join(d, "meta.json"), "w", encoding="utf-8") as f:
                json.dump(meta, f, ensure_ascii=False, indent=1)

    def cur_ref(self):
        it = self.tb_refs.item(self.tb_refs.currentRow(), 0)
        return it.text() if it else None

    def _load_ref_templates(self, ref):
        """讀取位號的主料／代料小圖與各模板專屬特徵點清單，回傳 (imgs, ref_feats_list)。"""
        d = self.ref_dir(ref, create=False)
        if not d or not os.path.isdir(d):
            return [], []
        meta = self.ref_meta(ref)
        imgs, feat_lists = [], []
        for f in sorted(os.listdir(d), key=lambda fn: (0 if fn == "main.png" else 1, fn)):
            if not f.lower().endswith(".png") or f.startswith("feat_") or f.startswith("alt_feat_"):
                continue
            im = imread_any(os.path.join(d, f))
            if im is None:
                continue
            imgs.append(im)
            m = meta.get(f, {})
            t_feats = []
            for item in m.get("features", []):
                ff = item.get("file", "")
                fp = os.path.join(d, ff) if ff else ""
                fim = imread_any(fp) if (fp and os.path.isfile(fp)) else None
                if fim is not None:
                    ent = dict(item)
                    ent["tpl"] = fim
                    t_feats.append(ent)
            feat_lists.append(t_feats)
        return imgs, feat_lists

    def _format_alt_display_name(self, meta_entry, ref=""):
        """取得代料的乾淨顯示名稱（隱藏內部指紋或時間戳後綴）。"""
        raw = str((meta_entry or {}).get("part_no") or "").strip()
        if not raw:
            raw = self._ref_spec_text(ref) or ref or "代料"
        # 移除技術性指紋或時間戳後綴，避免干擾操作者閱讀
        cleaned = re.sub(r"(?:_fp[0-9a-fA-F]{6,}|_[0-9]{14,17}(?:_[0-9a-fA-F]{6,})?)$", "", raw).strip()
        return cleaned or raw

    def fill_alts(self, ref):
        self.lst_alt.clear()
        if not self.golden or not ref:
            return
        d = self.ref_dir(ref, create=False)
        if not d or not os.path.isdir(d):
            return
        meta = self.ref_meta(ref)
        for f in sorted(os.listdir(d), key=lambda fn: (0 if fn == "main.png" else 1, fn)):
            if not f.lower().endswith(".png") or f.startswith("feat_") or f.startswith("alt_feat_"):
                continue
            im = imread_any(os.path.join(d, f))
            if im is None:
                continue
            m = meta.get(f, {})
            if f == "main.png":
                lbl = "主料"
            else:
                fs = m.get("features") or []
                if fs:
                    sr_f = fs[0].get("search_rect")
                    sr_tag = f" 搜框{sr_f[2]-sr_f[0]}×{sr_f[3]-sr_f[1]}" if (sr_f and len(sr_f) == 4) else ""
                    ftag = f"\n特徵:{fs[0].get('name','PIN1')}≥{float(fs[0].get('min_score',0.7)):.2f}{sr_tag}"
                else:
                    ftag = ""
                lbl = f"代料 {self._format_alt_display_name(m, ref=ref)}{ftag}"
            it = QListWidgetItem(QIcon(np2pix(im).scaled(80, 80, Qt.KeepAspectRatio)), lbl)
            it.setData(Qt.UserRole, f)
            self.lst_alt.addItem(it)
        if hasattr(self, "crop_win") and self.crop_win.isVisible() and self.crop_win._ref == ref:
            self.crop_win._refresh_existing_alts()

    def _reload_ref(self, ref):
        imgs, feat_lists = self._load_ref_templates(ref)
        self.golden["refs"][ref] = imgs
        self.golden.setdefault("ref_feats", {})[ref] = feat_lists
        self._save_golden_pack()
        self.fill_refs()
        self.fill_alts(ref)
        self.fill_features(ref)

    def _focus_view_on_ref(self, ref, unit_no):
        """將右側大圖視窗聚焦並放大到指定片號與位號的橘框錨點。"""
        if self.img is None or not self.ensure_geo():
            return None
        urect = self.unit_rect_by_no(unit_no)
        if urect is None:
            return None
        for r, cx, cy, sw, sh in self.comp_px_list(urect):
            if r == ref:
                self.view.clear_overlay(keep_measure=True)
                self.view.add_rect(cx - sw / 2.0, cy - sh / 2.0, sw, sh, "#f97316", 2.5, f"{ref} 橘框範圍")
                self.view.add_cross(cx, cy, "#1a73e8", 12, f"錨點 {ref}")
                margin_w = max(sw * 2.4, 80.0)
                margin_h = max(sh * 2.4, 80.0)
                self.view.fitInView(
                    QRectF(cx - margin_w / 2.0, cy - margin_h / 2.0, margin_w, margin_h),
                    Qt.KeepAspectRatio,
                )
                return (cx, cy, sw, sh)
        return None

    def add_alt(self, ref, patch, part_no, src, unit_no=None, alt_feature=None, auto_named=False):
        if self._is_program_locked(self.bd()):
            self.notify("error", f"🔒 程式「{self.bd()}」正在主比對視窗掃檢使用中，禁止於程式建立視窗修改！")
            return False
        clean_part = (part_no or "").strip()
        if not clean_part:
            if auto_named:
                clean_part = self._ref_spec_text(ref) or ref
            else:
                target_ed = self.ed_ov_partno if (hasattr(self, "ed_ov_partno") and self.ed_ov_partno.isVisible()) else (
                    self.ed_partno if (hasattr(self, "ed_partno") and self.ed_partno.isVisible()) else None
                )
                if target_ed is not None and hasattr(self, "callout_tip"):
                    self.callout_tip.show_pointing_to(target_ed, "請先在此輸入代料料號！")
                else:
                    self.notify("warn", "加入代料必須填寫料號")
                return False
        d = self.ref_dir(ref, create=True)
        if not d:
            self.notify("warn", "請先設定公用槽與程式名稱")
            return False
        ts = now_ms_stamp()
        fp = hashlib.sha1(patch.tobytes() + f"{ts}_{ref}".encode("utf-8")).hexdigest()[:8]
        fn = f"alt_{ts}_{fp}.png"
        imwrite_any(os.path.join(d, fn), patch)
        meta = self.ref_meta(ref)
        entry = {
            "part_no": clean_part,
            "fingerprint": fp,
            "auto_named": bool(auto_named),
            "by": self.ed_machine.text().strip(),
            "t": time.strftime("%Y-%m-%d %H:%M:%S"),
            "src": src,
        }
        feat_desc = ""
        if alt_feature and alt_feature.get("img") is not None and alt_feature["img"].size > 0:
            ffn = f"alt_feat_{ts}.png"
            imwrite_any(os.path.join(d, ffn), alt_feature["img"])
            feat_entry = {
                "id": f"alt_feat_{ts}",
                "name": alt_feature.get("name") or "PIN1",
                "rect": [int(v) for v in alt_feature["rect"]],
                "min_score": float(alt_feature.get("min_score", 0.70)),
                "file": ffn,
            }
            sr = alt_feature.get("search_rect")
            sr_desc = ""
            if sr and len(sr) == 4 and (int(sr[2]) - int(sr[0])) >= 3 and (int(sr[3]) - int(sr[1])) >= 3:
                feat_entry["search_rect"] = [int(v) for v in sr]
                sr_desc = f" 搜框{feat_entry['search_rect'][2]-feat_entry['search_rect'][0]}×{feat_entry['search_rect'][3]-feat_entry['search_rect'][1]}px"
            entry["features"] = [feat_entry]
            feat_desc = f"｜特徵 {feat_entry['name']}≥{feat_entry['min_score']:.2f}{sr_desc}"
        meta[fn] = entry
        self.ref_meta_save(ref, meta)
        self._mark_refs_processed([ref], save=False)
        self._reload_ref(ref)
        u_tag = f"第{unit_no}片 / {ref}" if unit_no is not None else ref
        self.record_audit("加入代料", u_tag, f"品名 {clean_part}{feat_desc}（{src}）")
        self.notify("ok", f"替代料已加入：{ref}（{clean_part}）{feat_desc}")
        return True

    def remove_ref_alt(self, ref, filename):
        """從標準件移除指定代料參考圖（同步清理其特徵小圖、更新 meta.json 與 golden_pack.zip）。"""
        if self._is_program_locked(self.bd()):
            self.notify("error", f"🔒 程式「{self.bd()}」正在主比對視窗掃檢使用中，禁止於程式建立視窗修改！")
            return False
        if not ref or not filename or filename == "main.png":
            self.notify("warn", "主料不可移除")
            return False
        d = self.ref_dir(ref, create=False)
        if not d or not os.path.isdir(d):
            return False
        meta = self.ref_meta(ref)
        entry = meta.pop(filename, {})
        fpath = os.path.join(d, filename)
        if os.path.isfile(fpath):
            try:
                os.remove(fpath)
            except Exception:
                pass
        for fitem in entry.get("features") or []:
            ffn = fitem.get("file", "")
            ffp = os.path.join(d, ffn) if ffn else ""
            if ffp and os.path.isfile(ffp):
                try:
                    os.remove(ffp)
                except Exception:
                    pass
        self.ref_meta_save(ref, meta)
        self._reload_ref(ref)
        clean_part = self._format_alt_display_name(entry, ref=ref)
        self.record_audit("刪除代料", ref, f"移除代料 {clean_part}（{filename}）")
        self.notify("ok", f"已移除 {ref} 的替代料（{clean_part}）")
        if self.results:
            self._offer_refilter_prompt(f"移除替代料 {clean_part}（{ref}）")
        return True

    def _ref_search_mm(self, ref):
        ref_map = self.recipe.get("compare", {}).get("ref_search_mm", {})
        if ref in ref_map:
            return float(ref_map[ref])
        return float(self.sp_search.value())

    def _ref_sync_groups(self, ref):
        """依「完全相同品名（SMD Component Spec）」與封裝建立安全的橘框同步範圍選項，並標註旋轉角自動換算。"""
        row_map = {
            r.get("ref", ""): r
            for r in self.recipe.get("coords", {}).get("rows", [])
            if r.get("ref")
        }
        cur_rot = float(row_map.get(ref, {}).get("rot", 0.0) or 0.0)
        opts = [(f"僅此位號 ({ref})", [ref], f"僅更新 {ref}（旋轉角 {cur_rot:g}°）")]
        if not ref:
            return opts
        all_refs = list(self.golden["refs"].keys()) if self.golden else list(row_map.keys())
        if ref not in all_refs:
            all_refs = [ref] + all_refs
        smd_map = self._active_smd_ref_map()

        def _spec_of(rf):
            info = smd_map.get(rf) if smd_map else None
            sp = (info.get("spec") or "").strip() if info else ""
            if not sp:
                rr = row_map.get(rf) or {}
                sp = (rr.get("spec") or rr.get("smd_spec") or "").strip()
            return sp

        def _ang_summary(refs_list):
            angs = sorted(set(round(float(row_map.get(rf, {}).get("rot", 0.0) or 0.0) % 360.0, 1) for rf in refs_list))
            ang_str = "/".join(f"{a:g}°" for a in angs) if angs else "0°"
            return (f"含旋轉角 {ang_str} 自動適配" if len(angs) > 1 else f"旋轉角 {ang_str}")

        cur_spec = _spec_of(ref)
        cur_pkg = extract_smd_package_key(cur_spec) if cur_spec else ""
        if cur_spec:
            same_spec = [rf for rf in all_refs if _spec_of(rf) == cur_spec]
            if len(same_spec) > 1:
                short_sp = cur_spec if len(cur_spec) <= 22 else cur_spec[:19] + "..."
                ang_hint = _ang_summary(same_spec)
                opts.append((
                    f"完全相同品名：{short_sp}（共 {len(same_spec)} 顆｜{ang_hint}）",
                    same_spec,
                    f"完全相同品名覆蓋：{cur_spec}\n共 {len(same_spec)} 顆（{ang_hint}），旋轉 90°/270° 位號自動長寬互換",
                ))
            if cur_pkg and cur_pkg != cur_spec:
                same_pkg = [rf for rf in all_refs if extract_smd_package_key(_spec_of(rf)) == cur_pkg]
                if len(same_pkg) > len(same_spec):
                    ang_hint_p = _ang_summary(same_pkg)
                    opts.append((
                        f"同封裝 {cur_pkg}（共 {len(same_pkg)} 顆｜{ang_hint_p}）",
                        same_pkg,
                        f"同封裝 {cur_pkg}（共 {len(same_pkg)} 顆｜{ang_hint_p}），旋轉位號自動適配長寬",
                    ))
        else:
            # 未匯入 SMD BOM 時：以「相同前綴＋相近原切圖面積／長短邊」分組，不覆蓋異尺寸元件
            m_pre = re.match(r"([A-Za-z]+)", str(ref).upper())
            pre = m_pre.group(1) if m_pre else ""
            if pre:
                b_rot90 = bool(self.recipe.get("coords", {}).get("rot90", False))
                cw0, ch0 = crop_size_xy_mm(ref, self.recipe["crop_mm"], rot_deg=cur_rot, board_rot90=b_rot90)
                lo0, hi0 = min(cw0, ch0), max(cw0, ch0)
                same_sz = []
                for rf in all_refs:
                    mm = re.match(r"([A-Za-z]+)", str(rf).upper())
                    if not (mm and mm.group(1) == pre):
                        continue
                    rw, rh = crop_size_xy_mm(rf, self.recipe["crop_mm"], rot_deg=row_map.get(rf, {}).get("rot", 0.0), board_rot90=b_rot90)
                    if abs(min(rw, rh) - lo0) <= 0.15 and abs(max(rw, rh) - hi0) <= 0.15:
                        same_sz.append(rf)
                if len(same_sz) > 1:
                    ang_hint_s = _ang_summary(same_sz)
                    opts.append((
                        f"同類同尺寸 {pre}*（共 {len(same_sz)} 顆｜{ang_hint_s}）",
                        same_sz,
                        f"同前綴 {pre}* 同尺寸元件共 {len(same_sz)} 顆（{ang_hint_s}）",
                    ))
        return opts

    def update_ref_orange_box(
        self, ref, new_w_mm, new_h_mm, new_search_mm=None,
        apply_group=False, unit_no=None, reopen_win=True,
        sync_refs=None, center_shift_mm=None, pin1_feature=None,
        sync_center_shift=False, auto_snap_body=True,
    ):
        """從加代料介面直接修改橘框位置與大小：
        1. 精準保留所框中心（ref_offset_mm），不跑回舊中心；可選擇是否依各顆旋轉角 Δθ 同步偏移至群組。
        2. 群組覆蓋（完全相同品名／同封裝）自動依各顆位號的 CAD 旋轉角 Δθ 換算寬高（0°/180° 維持，90°/270° 長寬互換，任意角計算外接框）。
        3. 群組其他元件開啟 auto_snap_body 時，自動在各顆 CAD 座標附近以「CIE Lab 色差圖塊＋旋轉主料外型」鎖定元件本體正中心並寫入 ref_offset_mm，杜絕裁到一半形狀的元件。
        4. 程式建立模式由完整 FOV 大圖重建主料；比對模式則安全取用程式內建標準 FOV 原圖或 golden/unit.png，絕不誤用偏移待測板污染標準件。
        5. 橘框縮放／移動後自動平移既有 PIN1／特徵點座標（rect 與 search_rect），確保既有 PIN1 不跑位。
        6. 若同時已框選 PIN1／特徵點與 PIN1 搜尋框，一併依各顆旋轉角換算並同步寫入整個群組！
        """
        if not ref or not self.golden:
            return False
        if self._is_program_locked(self.bd()):
            self.notify("error", f"🔒 程式「{self.bd()}」正在主比對視窗掃檢使用中，禁止於程式建立視窗修改標準件！")
            return False
        if sync_refs is not None:
            affected_refs = [r for r in sync_refs if r in self.golden["refs"]]
            if ref in self.golden["refs"] and ref not in affected_refs:
                affected_refs.insert(0, ref)
            if not affected_refs:
                affected_refs = [ref]
        elif apply_group:
            # 向下相容舊參數：優先使用「完全相同品名／同封裝」分組，絕不無差別覆蓋異尺寸元件
            grps = self._ref_sync_groups(ref)
            affected_refs = [r for r in (grps[1][1] if len(grps) > 1 else [ref]) if r in self.golden["refs"]]
            if ref in self.golden["refs"] and ref not in affected_refs:
                affected_refs.insert(0, ref)
        else:
            affected_refs = [ref]

        # 確保來源位號 ref 最先重建，以便擷取最新完整主料作為群組其他位號的旋轉本體參考
        affected_refs = ([ref] if ref in affected_refs else []) + [r for r in affected_refs if r != ref]

        c_cfg = self.recipe["coords"]
        row_map = {r["ref"]: r for r in c_cfg.get("rows", []) if r.get("ref")}
        src_rot = float(row_map.get(ref, {}).get("rot", 0.0) or 0.0)

        # 記錄重建前各顆主料尺寸，以便重建後精準平移既有 PIN1／特徵點座標
        old_shapes = {}
        for ar in affected_refs:
            cur_m = self.golden["refs"].get(ar, [])
            if cur_m and cur_m[0] is not None and cur_m[0].size > 0:
                old_shapes[ar] = cur_m[0].shape[:2]

        # 逐顆依旋轉角差 Δθ 換算並寫入橘框尺寸（絕不覆蓋前綴通配鍵，避免異尺寸與旋轉元件錯位）
        rotated_cnt = 0
        for ar in affected_refs:
            tgt_rot = float(row_map.get(ar, {}).get("rot", 0.0) or 0.0)
            aw_mm, ah_mm = adapt_box_size_for_rotation(new_w_mm, new_h_mm, src_rot, tgt_rot)
            if ar != ref and (abs(aw_mm - new_w_mm) > 1e-3 or abs(ah_mm - new_h_mm) > 1e-3):
                rotated_cnt += 1
            ar_val = round(aw_mm, 3) if abs(aw_mm - ah_mm) < 1e-3 else [round(aw_mm, 3), round(ah_mm, 3)]
            self.recipe["crop_mm"][ar] = ar_val

        # 精準累加中心微調偏移（預設僅套用本顆；勾選 sync_center_shift 時依各顆旋轉角 Δθ 旋轉後同步套用群組）
        off_map = c_cfg.setdefault("ref_offset_mm", {})
        applied_shifts_mm = {}
        if center_shift_mm is not None:
            sdx, sdy = float(center_shift_mm[0]), float(center_shift_mm[1])
            if abs(sdx) > 1e-4 or abs(sdy) > 1e-4:
                shift_targets = affected_refs if sync_center_shift else [ref]
                for ar in shift_targets:
                    if ar == ref:
                        adx, ady = sdx, sdy
                    else:
                        tgt_rot = float(row_map.get(ar, {}).get("rot", 0.0) or 0.0)
                        adx, ady = rotate_offset_mm(sdx, sdy, src_rot, tgt_rot, coord_cfg=c_cfg)
                    old_dx, old_dy = off_map.get(ar, (0.0, 0.0))
                    off_map[ar] = [round(float(old_dx) + adx, 4), round(float(old_dy) + ady, 4)]
                    applied_shifts_mm[ar] = (adx, ady)

        # 同步基底 Recipe 的切圖尺寸欄位與元件搜尋框設定
        self.ed_crop.setText(format_crop_mm_table(self.recipe["crop_mm"]))
        if new_search_mm is not None:
            rsm = self.recipe.setdefault("compare", {}).setdefault("ref_search_mm", {})
            for ar in affected_refs:
                rsm[ar] = round(float(new_search_mm), 2)

        # 連動重建標準件主料 main.png：
        # 程式建立模式由目前標準 FOV 大圖裁切；比對模式絕不可誤裁偏移待測板 self.img，改由程式內建標準 FOV 原圖或 golden/unit.png 重建！
        gu = self.golden.get("unit")
        g_px, g_py = float(self.golden["ppm_x"]), float(self.golden["ppm_y"])
        k_unit = UNIT_TO_MM[c_cfg["unit"]]
        b_rot90 = bool(c_cfg.get("rot90", False))

        src_fov_img = None
        live_comp_map = None
        gold_meta_urect = None
        is_compare_img = (getattr(self, "_img_loaded_from", "") == "compare")
        if is_compare_img:
            bdir_g = self.bd_dir(create=False)
            fov_p = self._find_program_fov_image(bdir_g, self.recipe) if bdir_g else ""
            gold_fov = imread_any(fov_p) if fov_p else None
            if gold_fov is not None:
                m_ur = self.golden.get("meta", {}).get("urect")
                if isinstance(m_ur, (list, tuple)) and len(m_ur) == 4:
                    src_fov_img = gold_fov
                    gold_meta_urect = tuple(float(v) for v in m_ur)
                elif self.ensure_geo(quiet=True):
                    g_unit_no = int(self.golden.get("meta", {}).get("unit", 1) or 1)
                    g_urect = self.unit_rect_by_no(g_unit_no)
                    if g_urect is not None:
                        ux_c, uy_c, uw_c, uh_c = g_urect
                        if 0 <= ux_c < gold_fov.shape[1] and 0 <= uy_c < gold_fov.shape[0]:
                            cand_u = self.to_golden_res(safe_crop(gold_fov, ux_c + uw_c / 2.0, uy_c + uh_c / 2.0, uw_c, uh_c))
                            ok_fov = True
                            if gu is not None and cand_u.size > 0:
                                cg = to_gray(cv2.resize(cand_u, (96, 96), interpolation=cv2.INTER_AREA))
                                gg = to_gray(cv2.resize(gu, (96, 96), interpolation=cv2.INTER_AREA))
                                if float(np.std(cg)) > 2.0 and float(np.std(gg)) > 2.0:
                                    corr = float(cv2.matchTemplate(cg, gg, cv2.TM_CCOEFF_NORMED)[0, 0])
                                    ok_fov = np.isfinite(corr) and corr >= 0.80
                            if ok_fov:
                                src_fov_img = gold_fov
                                live_comp_map = {r_k: (cx, cy, sw, sh) for r_k, cx, cy, sw, sh in self.comp_px_list(g_urect)}
        elif self.img is not None and self.ensure_geo(quiet=True):
            g_unit_no = int(self.golden.get("meta", {}).get("unit", 1) or 1)
            g_urect = self.unit_rect_by_no(g_unit_no) or (self.unit_rect_by_no(unit_no) if unit_no else None)
            if g_urect is not None:
                src_fov_img = self.img
                live_comp_map = {r_k: (cx, cy, sw, sh) for r_k, cx, cy, sw, sh in self.comp_px_list(g_urect)}

        ref_main_tpl = None
        body_snapped_cnt = 0
        geo_px = float(self.geo.ppm_x) if (self.geo is not None and self.geo.ppm_x > 0) else g_px
        geo_py = float(self.geo.ppm_y) if (self.geo is not None and self.geo.ppm_y > 0) else g_py
        for ar in affected_refs:
            new_main = None
            crop_src = None
            lcx = lcy = cw_px = ch_px = 0.0
            s_px, s_py = g_px, g_py
            need_to_gold = False
            if src_fov_img is not None and gold_meta_urect is not None and ar in row_map:
                r_row = row_map[ar]
                lcx, lcy = comp_center_px(gold_meta_urect, r_row["x"] * k_unit, r_row["y"] * k_unit, g_px, g_py, c_cfg)
                odx, ody = off_map.get(ar, (0.0, 0.0))
                lcx += float(odx) * g_px
                lcy += float(ody) * g_py
                aw_mm, ah_mm = crop_size_xy_mm(ar, self.recipe["crop_mm"], rot_deg=r_row.get("rot", 0.0), board_rot90=b_rot90)
                cw_px, ch_px = aw_mm * g_px, ah_mm * g_py
                crop_src = src_fov_img
            elif src_fov_img is not None and live_comp_map and ar in live_comp_map:
                lcx, lcy, cw_px, ch_px = live_comp_map[ar]
                s_px, s_py = geo_px, geo_py
                crop_src = src_fov_img
                need_to_gold = True
            elif gu is not None and ar in row_map:
                h_u, w_u = gu.shape[:2]
                r_row = row_map[ar]
                lcx, lcy = comp_center_px((0.0, 0.0, float(w_u), float(h_u)), r_row["x"] * k_unit, r_row["y"] * k_unit, g_px, g_py, c_cfg)
                odx, ody = off_map.get(ar, (0.0, 0.0))
                lcx += float(odx) * g_px
                lcy += float(ody) * g_py
                aw_mm, ah_mm = crop_size_xy_mm(ar, self.recipe["crop_mm"], rot_deg=r_row.get("rot", 0.0), board_rot90=b_rot90)
                cw_px, ch_px = aw_mm * g_px, ah_mm * g_py
                crop_src = gu

            if crop_src is not None:
                # 群組同步其他位號時，自動以「CIE Lab 色差圖塊（或已綁定彩虹色差通道）＋旋轉參考外型」追回元件正中心，杜絕半截元件！
                if ar != ref and auto_snap_body and not sync_center_shift:
                    tgt_rot = float(row_map.get(ar, {}).get("rot", 0.0) or 0.0)
                    phi_deg = coord_visual_rot_sign(c_cfg) * ((tgt_rot - src_rot) % 360.0)
                    rot_tpl = rotate_patch_for_angle(ref_main_tpl, phi_deg) if ref_main_tpl is not None else None
                    _, ar_body_ch, _ = self._get_spec_channels(ar)
                    sdx_p, sdy_p, _bsc, snap_tag = _snap_component_body_near_coord(
                        crop_src, lcx, lcy, cw_px, ch_px, ppm_x=s_px, ppm_y=s_py,
                        ref_tpl=rot_tpl, min_blob_gain=0.11, body_channel=ar_body_ch,
                    )
                    if snap_tag != "none" and math.hypot(sdx_p, sdy_p) >= 1.5:
                        lcx += sdx_p
                        lcy += sdy_p
                        add_dx_mm = sdx_p / max(s_px, 1e-6)
                        add_dy_mm = sdy_p / max(s_py, 1e-6)
                        old_ox, old_oy = off_map.get(ar, (0.0, 0.0))
                        off_map[ar] = [round(float(old_ox) + add_dx_mm, 4), round(float(old_oy) + add_dy_mm, 4)]
                        prev_a = applied_shifts_mm.get(ar, (0.0, 0.0))
                        applied_shifts_mm[ar] = (prev_a[0] + add_dx_mm, prev_a[1] + add_dy_mm)
                        body_snapped_cnt += 1
                raw_crop = safe_crop(crop_src, lcx, lcy, cw_px, ch_px)
                new_main = self.to_golden_res(raw_crop) if need_to_gold else raw_crop

            if new_main is not None and new_main.size > 0:
                if ar == ref:
                    ref_main_tpl = new_main.copy()
                d = self.ref_dir(ar, create=True)
                if d:
                    imwrite_any(os.path.join(d, "main.png"), new_main)
                imgs_ar, feat_lists_ar = self._load_ref_templates(ar)
                self.golden["refs"][ar] = imgs_ar
                self.golden.setdefault("ref_feats", {})[ar] = feat_lists_ar

                # 自動平移既有 PIN1／特徵點座標，維持在實體元件上的精準位置不因橘框縮放或偏移而跑位
                if ar in old_shapes:
                    old_h, old_w = old_shapes[ar]
                    new_h, new_w = new_main.shape[:2]
                    adx_mm, ady_mm = applied_shifts_mm.get(ar, (0.0, 0.0))
                    dx_f = (new_w - old_w) / 2.0 - adx_mm * g_px
                    dy_f = (new_h - old_h) / 2.0 - ady_mm * g_py
                    flist = self.golden.get("features", {}).get(ar)
                    if flist and (abs(dx_f) >= 0.5 or abs(dy_f) >= 0.5):
                        changed_f = False
                        for fi in flist:
                            fr = fi.get("rect")
                            if fr and len(fr) == 4:
                                fw = max(3, int(round(fr[2] - fr[0])))
                                fh = max(3, int(round(fr[3] - fr[1])))
                                nx0 = max(0, min(max(0, new_w - fw), int(round(fr[0] + dx_f))))
                                ny0 = max(0, min(max(0, new_h - fh), int(round(fr[1] + dy_f))))
                                nx1 = min(new_w, max(nx0 + 3, nx0 + fw))
                                ny1 = min(new_h, max(ny0 + 3, ny0 + fh))
                                fi["rect"] = [nx0, ny0, nx1, ny1]
                                changed_f = True
                                fsr = fi.get("search_rect")
                                if fsr and len(fsr) == 4:
                                    nsx0 = max(0, min(nx0, int(round(fsr[0] + dx_f))))
                                    nsy0 = max(0, min(ny0, int(round(fsr[1] + dy_f))))
                                    nsx1 = min(new_w, max(nx1, int(round(fsr[2] + dx_f))))
                                    nsy1 = min(new_h, max(ny1, int(round(fsr[3] + dy_f))))
                                    fi["search_rect"] = [nsx0, nsy0, nsx1, nsy1]
                        if changed_f:
                            self._save_ref_features_meta(ar, flist)

        # 若同時框選了 PIN1／特徵點，依各顆旋轉角換算並批次套用至所有受影響元件！
        pin1_sync_cnt = 0
        if pin1_feature and pin1_feature.get("rect") and pin1_feature.get("img") is not None:
            pin1_sync_cnt = self.add_ref_feature_group(
                ref=ref,
                name=pin1_feature.get("name") or "PIN1",
                rect=pin1_feature["rect"],
                crop_bgr=pin1_feature["img"],
                min_score=float(pin1_feature.get("min_score", 0.70)),
                search_rect=pin1_feature.get("search_rect"),
                sync_refs=affected_refs,
                src_shape=pin1_feature.get("src_shape"),
                replace_same_name=True,
                quiet=True,
            )

        # 標記所有本次調整與群組同步的位號為已處理，再同步寫入 golden_pack.zip
        self._mark_refs_processed(affected_refs, save=False)
        self._save_golden_pack()
        self.fill_refs()
        self.fill_alts(ref)
        self.fill_features(ref)

        # 若該程式已存於公用槽，同步回寫基底 recipe.json
        bdir = self.bd_dir(create=False)
        if bdir and os.path.isfile(os.path.join(bdir, "recipe.json")):
            self.ui_to_recipe()
            with open(os.path.join(bdir, "recipe.json"), "w", encoding="utf-8") as f:
                json.dump(self.recipe, f, ensure_ascii=False, indent=1)

        shift_note = f"＋同步旋轉中心偏移 {len(applied_shifts_mm)} 顆" if (sync_center_shift and len(applied_shifts_mm) > 1) else ""
        snap_note = f"＋色差圖塊鎖中 {body_snapped_cnt} 顆" if body_snapped_cnt > 0 else ""
        rot_note = f"（含 {rotated_cnt} 顆旋轉適配{shift_note}{snap_note}）" if (rotated_cnt > 0 or shift_note or snap_note) else ""
        pin_note = f"＋同步套用「{pin1_feature.get('name', 'PIN1')}」至 {pin1_sync_cnt} 顆" if pin1_sync_cnt > 0 else ""
        scope_txt = f"同品名／封裝群組（共 {len(affected_refs)} 顆）" if len(affected_refs) > 1 else f"位號 {ref}"
        self.record_audit("橘框調整", scope_txt, f"新橘框 {new_w_mm:.2f}×{new_h_mm:.2f} mm{rot_note}{pin_note}｜搜尋框 {new_search_mm if new_search_mm is not None else self.sp_search.value():.2f} mm（主料已連動更新）")
        self.notify("ok", f"已更新 {scope_txt} 橘框為 {new_w_mm:.2f}×{new_h_mm:.2f} mm{rot_note}{pin_note}")
        if self.results:
            self._offer_refilter_prompt(f"更新 {scope_txt} 橘框{pin_note}")

        if self.img is not None and self.ensure_geo():
            if reopen_win:
                self._open_alt_window_for_ref(ref, unit_no or self.sp_alt_unit.value())
            else:
                self._focus_view_on_ref(ref, unit_no or self.sp_alt_unit.value())
        return True

    def _open_alt_window_for_ref(self, ref, unit_no):
        found = self._focus_view_on_ref(ref, unit_no)
        if found is None:
            self.notify("warn", f"在第 {unit_no} 片找不到位號 {ref}")
            return False
        cx, cy, sw, sh = found
        # 裁切 2.4 倍寬廣環境圖，讓橘框可以自由往外放大或往內縮小
        ctx_w, ctx_h = max(sw * 2.4, sw + 40.0), max(sh * 2.4, sh + 40.0)
        ctx_img = self.to_golden_res(safe_crop(self.img, cx, cy, ctx_w, ctx_h))
        g_px, g_py = self.golden["ppm_x"], self.golden["ppm_y"]
        c_cfg = self.recipe["coords"]
        r_row = next((r for r in c_cfg.get("rows", []) if r.get("ref") == ref), {})
        rot_deg = float(r_row.get("rot", 0.0) or 0.0)
        cur_w_mm, cur_h_mm = crop_size_xy_mm(ref, self.recipe["crop_mm"], rot_deg=rot_deg, board_rot90=bool(c_cfg.get("rot90", False)))
        ch, cw = ctx_img.shape[:2]
        ow_px, oh_px = cur_w_mm * g_px, cur_h_mm * g_py
        ox0 = max(1, int(round(cw / 2.0 - ow_px / 2.0)))
        oy0 = max(1, int(round(ch / 2.0 - oh_px / 2.0)))
        ox1 = min(cw - 1, int(round(cw / 2.0 + ow_px / 2.0)))
        oy1 = min(ch - 1, int(round(ch / 2.0 + oh_px / 2.0)))
        src_label = f"{os.path.basename(self.img_path)} 第{unit_no}片"
        self.crop_win.open_for_alt(
            ref, ctx_img, part_no=self.ed_partno.text().strip(),
            src_label=src_label, unit_no=unit_no,
            orange_rect=(ox0, oy0, max(ox0 + 2, ox1), max(oy0 + 2, oy1)),
            cur_w_mm=cur_w_mm, cur_h_mm=cur_h_mm,
            ppm_x=g_px, ppm_y=g_py,
            search_mm=self._ref_search_mm(ref),
            rot_deg=rot_deg,
        )
        return True

    def alt_from_image(self):
        ref = self.cur_ref()
        if not ref:
            self.notify("warn", "請先點選上方位號清單中的目標位號")
            return
        if not self.golden or not self.ensure_geo():
            self.notify("warn", "請先載入標準件、大圖並完成比例尺／定位")
            return
        unit_no = self.sp_alt_unit.value()
        if self._open_alt_window_for_ref(ref, unit_no):
            self.notify("info", f"已聚焦至第 {unit_no} 片 {ref} 錨點，可於浮動視窗放大／縮小橘框或直接框選代料圖案")

    def alt_from_file(self):
        ref = self.cur_ref()
        if not ref or not self.golden:
            return
        p, _ = QFileDialog.getOpenFileName(self, "代料小圖", "", "影像 (*.png *.jpg *.bmp)")
        if not p:
            return
        im = imread_any(p)
        if im is None:
            return
        g = self.golden["refs"].get(ref, [None])[0]
        if g is not None and im.shape[:2] != g.shape[:2]:
            im = cv2.resize(im, (g.shape[1], g.shape[0]), interpolation=cv2.INTER_AREA)
        part_no = self.ed_partno.text().strip() or self._ref_spec_text(ref) or ref
        self.add_alt(ref, im, part_no, os.path.basename(p), auto_named=not bool(self.ed_partno.text().strip()))

    def alt_delete(self):
        ref = self.cur_ref()
        it = self.lst_alt.currentItem()
        if not ref or not it:
            return
        f = it.data(Qt.UserRole)
        if f == "main.png":
            self.notify("warn", "主料不可刪除")
            return
        self.banner.ask_confirm(f"確定刪除 {ref} 的 {it.text()}？", lambda: self.remove_ref_alt(ref, f), "確認刪除")

    # ---------- 特徵點 / PIN1 學習與管理 ----------
    def ref_feat_dir(self, ref, create=True):
        d = self.ref_dir(ref, create=create)
        if not d:
            return ""
        fd = os.path.join(d, "features")
        if create:
            os.makedirs(fd, exist_ok=True)
        return fd

    def load_ref_features(self, ref):
        fd = self.ref_feat_dir(ref, create=False)
        fp = os.path.join(fd, "features.json") if fd else ""
        if not fp or not os.path.isfile(fp):
            return []
        try:
            with open(fp, "r", encoding="utf-8") as f:
                raw = json.load(f)
        except Exception:
            return []
        out = []
        for item in raw:
            fn = item.get("file", "")
            im = imread_any(os.path.join(fd, fn)) if fn else None
            if im is None:
                continue
            entry = dict(item)
            entry["tpl"] = im
            out.append(entry)
        return out

    def _save_ref_features_meta(self, ref, feats):
        fd = self.ref_feat_dir(ref, create=True)
        if not fd:
            return
        serial = [{k: v for k, v in it.items() if k != "tpl"} for it in feats]
        with open(os.path.join(fd, "features.json"), "w", encoding="utf-8") as f:
            json.dump(serial, f, ensure_ascii=False, indent=1)

    def open_feature_editor(self):
        ref = self.cur_ref()
        if not ref:
            self.notify("warn", "請先點選上方位號清單中的目標位號")
            return
        if not self.golden:
            self.notify("warn", "請先建立或載入標準件")
            return
        refs = self.golden["refs"].get(ref, [])
        if not refs:
            self.notify("warn", f"找不到位號 {ref} 的主料影像")
            return
        if self.img is not None and self.geo is not None:
            self._focus_view_on_ref(ref, self.golden.get("meta", {}).get("unit", 1))
        r_row = next((r for r in self.recipe.get("coords", {}).get("rows", []) if r.get("ref") == ref), {})
        rot_deg = float(r_row.get("rot", 0.0) or 0.0)
        self.crop_win.open_for_feature(ref, refs[0], rot_deg=rot_deg)
        self.notify("info", f"請於浮動視窗中拖曳框選 {ref} 的 PIN1 點或特徵區域（可選擇群組一次批次套用）")

    def _save_single_ref_feature(self, ref, name, rect, crop_bgr, min_score=0.70, search_rect=None, replace_same_name=False, uid_suffix=""):
        """將單一特徵點／PIN1 寫入指定位號的 features/ 資料夾與記憶體（不重刷 UI，供單顆與群組共用）。"""
        if not self.golden or not ref or crop_bgr is None or crop_bgr.size == 0:
            return False
        fd = self.ref_feat_dir(ref, create=True)
        if not fd:
            return False
        fid = f"feat_{now_ms_stamp()}{uid_suffix}"
        fn = fid + ".png"
        imwrite_any(os.path.join(fd, fn), crop_bgr)
        old_feats = list(self.golden.setdefault("features", {}).get(ref, []))
        feats = []
        if replace_same_name:
            for old_it in old_feats:
                if str(old_it.get("name", "")).strip() == str(name).strip():
                    ofp = os.path.join(fd, old_it.get("file", "")) if old_it.get("file") else ""
                    if ofp and os.path.isfile(ofp):
                        try:
                            os.remove(ofp)
                        except Exception:
                            pass
                else:
                    feats.append(old_it)
        else:
            feats = old_feats
        feat_item = {
            "id": fid,
            "name": name,
            "rect": [int(rect[0]), int(rect[1]), int(rect[2]), int(rect[3])],
            "min_score": float(min_score),
            "file": fn,
            "by": self.ed_machine.text().strip(),
            "t": time.strftime("%Y-%m-%d %H:%M:%S"),
            "tpl": crop_bgr.copy(),
        }
        if search_rect and len(search_rect) == 4 and (int(search_rect[2]) - int(search_rect[0])) >= 3 and (int(search_rect[3]) - int(search_rect[1])) >= 3:
            feat_item["search_rect"] = [int(v) for v in search_rect]
        feats.append(feat_item)
        self.golden["features"][ref] = feats
        self._save_ref_features_meta(ref, feats)
        return True

    def add_ref_feature(self, ref, name, rect, crop_bgr, min_score=0.70, search_rect=None, replace_same_name=False):
        if self._is_program_locked(self.bd()):
            self.notify("error", f"🔒 程式「{self.bd()}」正在主比對視窗掃檢使用中，禁止於程式建立視窗修改特徵點！")
            return False
        if not self.golden or not ref or crop_bgr is None or crop_bgr.size == 0:
            return False
        if not self.ref_feat_dir(ref, create=True):
            self.notify("warn", "請先設定公用槽與程式名稱")
            return False
        if not self._save_single_ref_feature(ref, name, rect, crop_bgr, min_score, search_rect=search_rect, replace_same_name=replace_same_name):
            return False
        sr_txt = ""
        if search_rect and len(search_rect) == 4 and (int(search_rect[2]) - int(search_rect[0])) >= 3 and (int(search_rect[3]) - int(search_rect[1])) >= 3:
            sr_txt = f"｜PIN1搜尋框 {int(search_rect[2])-int(search_rect[0])}×{int(search_rect[3])-int(search_rect[1])}px"
        self._mark_refs_processed([ref], save=False)
        self._save_golden_pack()
        self.fill_refs()
        self.fill_features(ref)
        self.record_audit("加入特徵點", ref, f"{name}（門檻 {min_score:.2f}，區間 {list(rect)}{sr_txt}）")
        self.notify("ok", f"已加入 {ref} 的特徵點／PIN1：{name}（門檻 {min_score:.2f}{sr_txt}）")
        return True

    def add_ref_feature_group(
        self, ref, name, rect, crop_bgr, min_score=0.70, search_rect=None,
        sync_refs=None, src_shape=None, replace_same_name=True, quiet=False,
    ):
        """將已框選的 PIN1／特徵點與 PIN1 專屬搜尋框，依各顆位號的 CAD 旋轉角 Δθ 自動幾何旋轉並微對齊，
        批次同步套用至整個群組（完全相同品名／同封裝），無需逐顆重複框選。回傳成功寫入的顆數。"""
        if self._is_program_locked(self.bd()):
            if not quiet:
                self.notify("error", f"🔒 程式「{self.bd()}」正在主比對視窗掃檢使用中，禁止於程式建立視窗修改特徵點！")
            return 0
        if not self.golden or not ref or crop_bgr is None or crop_bgr.size == 0:
            return 0
        if not self.ref_feat_dir(ref, create=True):
            if not quiet:
                self.notify("warn", "請先設定公用槽與程式名稱")
            return 0

        targets = [r for r in (sync_refs or [ref]) if r in self.golden["refs"]]
        if ref in self.golden["refs"] and ref not in targets:
            targets.insert(0, ref)
        if not targets:
            targets = [ref]

        c_cfg = self.recipe["coords"]
        row_map = {r["ref"]: r for r in c_cfg.get("rows", []) if r.get("ref")}
        src_rot = float(row_map.get(ref, {}).get("rot", 0.0) or 0.0)
        g_px = float(self.golden.get("ppm_x", 10.0) or 10.0)
        g_py = float(self.golden.get("ppm_y", 10.0) or 10.0)
        ref_mains = self.golden["refs"].get(ref, [])
        if src_shape is None:
            src_shape = ref_mains[0].shape[:2] if ref_mains else crop_bgr.shape[:2]

        applied = 0
        applied_refs = []
        rotated_cnt = 0
        for idx_t, ar in enumerate(targets):
            ar_mains = self.golden["refs"].get(ar, [])
            if not ar_mains or ar_mains[0] is None or ar_mains[0].size == 0:
                continue
            ar_main = ar_mains[0]
            th, tw = ar_main.shape[:2]
            tgt_rot = float(row_map.get(ar, {}).get("rot", 0.0) or 0.0)

            if ar == ref:
                # 來源位號保留使用者精準框選範圍（若 rebuild 後尺寸差 ±1px 則安全夾限）
                sx_r = tw / max(float(src_shape[1]), 1.0)
                sy_r = th / max(float(src_shape[0]), 1.0)
                tx0 = max(0, min(tw - 3, int(round(rect[0] * sx_r))))
                ty0 = max(0, min(th - 3, int(round(rect[1] * sy_r))))
                tx1 = max(tx0 + 3, min(tw, int(round(rect[2] * sx_r))))
                ty1 = max(ty0 + 3, min(th, int(round(rect[3] * sy_r))))
                t_rect = (tx0, ty0, tx1, ty1)
                t_srect = None
                if search_rect and len(search_rect) == 4:
                    rsx0 = max(0, min(tx0, int(round(search_rect[0] * sx_r))))
                    rsy0 = max(0, min(ty0, int(round(search_rect[1] * sy_r))))
                    rsx1 = min(tw, max(tx1, int(round(search_rect[2] * sx_r))))
                    rsy1 = min(th, max(ty1, int(round(search_rect[3] * sy_r))))
                    if (rsx1 - rsx0) >= 3 and (rsy1 - rsy0) >= 3:
                        t_srect = (rsx0, rsy0, rsx1, rsy1)
                ar_crop = ar_main[ty0:ty1, tx0:tx1].copy()
            else:
                t_rect, phi_deg = transform_rect_for_rotation(
                    rect, src_shape, (th, tw), src_rot, tgt_rot,
                    ppm_x=g_px, ppm_y=g_py, coord_cfg=c_cfg,
                )
                if abs(phi_deg % 360.0) > 1.0:
                    rotated_cnt += 1
                t_srect = None
                if search_rect and len(search_rect) == 4:
                    t_srect, _ = transform_rect_for_rotation(
                        search_rect, src_shape, (th, tw), src_rot, tgt_rot,
                        ppm_x=g_px, ppm_y=g_py, coord_cfg=c_cfg,
                    )

                # 在目標元件內以「色彩＋灰度＋梯度」聯合吸附（含同極性半邊安全救援與 t_srect 同步平移）
                rot_tpl = rotate_patch_for_angle(crop_bgr, phi_deg)
                t_rect, t_srect, ar_crop, _snap_sc = _snap_feature_in_target(
                    ar_main, rot_tpl, t_rect, t_srect=t_srect, g_px=g_px, g_py=g_py,
                )

            if ar_crop.size > 0 and self._save_single_ref_feature(
                ar, name, t_rect, ar_crop, min_score,
                search_rect=t_srect, replace_same_name=replace_same_name,
                uid_suffix=f"_{idx_t:02d}",
            ):
                applied += 1
                applied_refs.append(ar)

        if applied_refs:
            self._mark_refs_processed(applied_refs, save=False)
        if applied > 0 and not quiet:
            self._save_golden_pack()
            self.fill_refs()
            self.fill_features(ref)
            rot_txt = f"（含 {rotated_cnt} 顆自動旋轉適配）" if rotated_cnt > 0 else ""
            sr_txt = "＋PIN1專屬搜尋框" if search_rect else ""
            scope_txt = f"群組 {ref} 等共 {applied} 顆" if applied > 1 else ref
            self.record_audit("加入特徵點", scope_txt, f"{name}（門檻 {min_score:.2f}{sr_txt}{rot_txt}）")
            self.notify("ok", f"已同步加入「{name}」至 {applied} 顆元件{rot_txt}{sr_txt}")
        return applied

    def fill_features(self, ref):
        self.lst_feat.clear()
        if not self.golden or not ref:
            return
        feats = self.golden.get("features", {}).get(ref, [])
        for it in feats:
            tpl = it.get("tpl")
            icon = QIcon(np2pix(tpl).scaled(64, 64, Qt.KeepAspectRatio)) if tpl is not None else QIcon()
            sr = it.get("search_rect")
            sr_tag = f"\n搜框{sr[2]-sr[0]}×{sr[3]-sr[1]}" if (sr and len(sr) == 4) else ""
            label = f"{it.get('name', 'PIN1')}\n≥{it.get('min_score', 0.7):.2f}{sr_tag}"
            item = QListWidgetItem(icon, label)
            item.setData(Qt.UserRole, it.get("id", ""))
            self.lst_feat.addItem(item)

    def delete_ref_feature(self):
        ref = self.cur_ref()
        it = self.lst_feat.currentItem()
        if not ref or not it or not self.golden:
            self.notify("warn", "請先選取要刪除的特徵點 / PIN1")
            return
        fid = it.data(Qt.UserRole)

        def do_del():
            feats = list(self.golden.get("features", {}).get(ref, []))
            kept, removed = [], None
            for f_item in feats:
                if f_item.get("id") == fid and removed is None:
                    removed = f_item
                else:
                    kept.append(f_item)
            if removed is not None:
                fd = self.ref_feat_dir(ref, create=False)
                fp = os.path.join(fd, removed.get("file", "")) if fd else ""
                if fp and os.path.isfile(fp):
                    try:
                        os.remove(fp)
                    except Exception:
                        pass
                self.golden.setdefault("features", {})[ref] = kept
                self._save_ref_features_meta(ref, kept)
                self._save_golden_pack()
                self.fill_refs()
                self.fill_features(ref)
                self.record_audit("刪除特徵點", ref, f"刪除 {removed.get('name', 'PIN1')}")
                self.notify("ok", f"已刪除 {ref} 的特徵點：{removed.get('name', 'PIN1')}")

        self.banner.ask_confirm(f"確定刪除 {ref} 的特徵點「{it.text().splitlines()[0]}」？", do_del, "確認刪除")

    def request_build_golden(self):
        if not self.bd_dir(create=False) or not self.ensure_geo() or not self.recipe["coords"]["rows"]:
            self.notify("warn", "請先設定公用槽、程式名稱、座標檔與陣列定位")
            return
        gdir = self.golden_dir(create=False)
        if gdir and os.path.isfile(os.path.join(gdir, "golden.json")):
            self.banner.ask_confirm("此程式已有標準件，重建將覆蓋，是否繼續？", self.build_golden, "確認重建")
            return
        self.build_golden()

    def _save_golden_pack(self, gdir=None):
        """將記憶體中的標準件（unit.png + 全部位號主料／代料／特徵點）打包為單一無壓縮 golden_pack.zip，
        讓下次從 NAS 開啟程式時僅需 1 次網路讀取（取代原本 1,000+ 次小檔 SMB 往返），大幅加速開啟。"""
        if not self.golden:
            return False
        gdir = gdir or self.golden_dir(create=False)
        if not gdir or not os.path.isdir(gdir):
            return False
        try:
            buf = io.BytesIO()
            manifest = {"ver": 1, "meta": dict(self.golden.get("meta") or {}), "refs": {}, "features": {}}
            with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as zf:
                u_im = self.golden.get("unit")
                if u_im is not None and u_im.size > 0:
                    ok_u, enc_u = cv2.imencode(".png", u_im)
                    if ok_u:
                        zf.writestr("unit.png", enc_u.tobytes())
                ref_feats_all = self.golden.get("ref_feats") or {}
                for rf, imgs in (self.golden.get("refs") or {}).items():
                    fl_list = ref_feats_all.get(rf) or []
                    r_entries = []
                    for i_im, im in enumerate(imgs):
                        if im is None or im.size == 0:
                            continue
                        ok_i, enc_i = cv2.imencode(".png", im)
                        if not ok_i:
                            continue
                        fn_z = f"r/{rf}/{i_im}.png"
                        zf.writestr(fn_z, enc_i.tobytes())
                        sub_feats = []
                        if i_im < len(fl_list) and fl_list[i_im]:
                            for j_f, af in enumerate(fl_list[i_im]):
                                fim = af.get("tpl")
                                if fim is None or fim.size == 0:
                                    continue
                                ok_f, enc_f = cv2.imencode(".png", fim)
                                if not ok_f:
                                    continue
                                fz = f"r/{rf}/af_{i_im}_{j_f}.png"
                                zf.writestr(fz, enc_f.tobytes())
                                ent = {k: v for k, v in af.items() if k != "tpl"}
                                ent["_zfile"] = fz
                                sub_feats.append(ent)
                        r_entries.append({"file": fn_z, "feats": sub_feats})
                    if r_entries:
                        manifest["refs"][rf] = r_entries

                for rf, flist in (self.golden.get("features") or {}).items():
                    f_entries = []
                    for j_f, fi in enumerate(flist):
                        fim = fi.get("tpl")
                        if fim is None or fim.size == 0:
                            continue
                        ok_f, enc_f = cv2.imencode(".png", fim)
                        if not ok_f:
                            continue
                        fz = f"f/{rf}/{j_f}.png"
                        zf.writestr(fz, enc_f.tobytes())
                        ent = {k: v for k, v in fi.items() if k != "tpl"}
                        ent["_zfile"] = fz
                        f_entries.append(ent)
                    if f_entries:
                        manifest["features"][rf] = f_entries

                zf.writestr("_manifest.json", json.dumps(manifest, ensure_ascii=False).encode("utf-8"))

            pack_path = os.path.join(gdir, "golden_pack.zip")
            tmp_path = os.path.join(gdir, f".golden_pack_{now_ms_stamp()}.tmp")
            with open(tmp_path, "wb") as f:
                f.write(buf.getvalue())
            os.replace(tmp_path, pack_path)
            return True
        except Exception:
            return False

    @staticmethod
    def _decode_zip_img(zf, name):
        try:
            raw = zf.read(name)
            if not raw:
                return None
            return cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
        except Exception:
            return None

    def _load_golden_pack(self, gdir):
        pack_path = os.path.join(gdir, "golden_pack.zip")
        raw = read_bytes_cached(pack_path, min_cache_bytes=65536)
        if not raw:
            return None
        try:
            with zipfile.ZipFile(io.BytesIO(raw), "r") as zf:
                manifest = json.loads(zf.read("_manifest.json").decode("utf-8"))
                meta = manifest.get("meta") or {}
                unit_img = self._decode_zip_img(zf, "unit.png")
                if unit_img is None:
                    return None
                refs, ref_feats, features = {}, {}, {}
                for rf, entries in (manifest.get("refs") or {}).items():
                    imgs, fl_list = [], []
                    for ent in entries:
                        im = self._decode_zip_img(zf, ent.get("file", ""))
                        if im is None:
                            continue
                        imgs.append(im)
                        t_feats = []
                        for af in (ent.get("feats") or []):
                            fim = self._decode_zip_img(zf, af.get("_zfile", ""))
                            if fim is not None:
                                f_obj = {k: v for k, v in af.items() if k != "_zfile"}
                                f_obj["tpl"] = fim
                                t_feats.append(f_obj)
                        fl_list.append(t_feats)
                    if imgs:
                        refs[rf] = imgs
                        ref_feats[rf] = fl_list
                for rf, entries in (manifest.get("features") or {}).items():
                    flist = []
                    for fi in entries:
                        fim = self._decode_zip_img(zf, fi.get("_zfile", ""))
                        if fim is not None:
                            f_obj = {k: v for k, v in fi.items() if k != "_zfile"}
                            f_obj["tpl"] = fim
                            flist.append(f_obj)
                    if flist:
                        features[rf] = flist
                return meta, unit_img, refs, ref_feats, features
        except Exception:
            return None

    @staticmethod
    def _load_ref_dir_fast(ref_name, ref_path):
        """單次 os.scandir 讀取單顆位號的主料／代料／特徵點，免去重複 golden_dir/isfile SMB 網路往返。"""
        try:
            entries = list(os.scandir(ref_path))
        except Exception:
            return ref_name, [], [], []
        file_names = {e.name for e in entries if e.is_file()}
        has_feat_dir = any(e.name == "features" and e.is_dir() for e in entries)

        meta = {}
        if "meta.json" in file_names:
            try:
                with open(os.path.join(ref_path, "meta.json"), "r", encoding="utf-8") as f:
                    meta = json.load(f)
            except Exception:
                meta = {}

        pngs = sorted(
            (fn for fn in file_names if fn.lower().endswith(".png") and not fn.startswith("feat_") and not fn.startswith("alt_feat_")),
            key=lambda fn: (0 if fn == "main.png" else 1, fn),
        )
        imgs, fl_list = [], []
        for fn in pngs:
            im = imread_any(os.path.join(ref_path, fn))
            if im is None:
                continue
            imgs.append(im)
            m = meta.get(fn) or {}
            t_feats = []
            for item in m.get("features", []):
                ff = item.get("file", "")
                if ff and ff in file_names:
                    fim = imread_any(os.path.join(ref_path, ff))
                    if fim is not None:
                        ent = dict(item)
                        ent["tpl"] = fim
                        t_feats.append(ent)
            fl_list.append(t_feats)

        flist = []
        if has_feat_dir:
            fd = os.path.join(ref_path, "features")
            fp = os.path.join(fd, "features.json")
            try:
                with open(fp, "r", encoding="utf-8") as f:
                    raw_f = json.load(f)
                for item in raw_f:
                    fn_f = item.get("file", "")
                    fim = imread_any(os.path.join(fd, fn_f)) if fn_f else None
                    if fim is not None:
                        ent = dict(item)
                        ent["tpl"] = fim
                        flist.append(ent)
            except Exception:
                pass
        return ref_name, imgs, fl_list, flist

    def build_golden(self):
        if not self.ensure_geo() or not self.recipe["coords"]["rows"]:
            return
        if self._is_program_locked(self.bd()):
            self.notify("error", f"🔒 程式「{self.bd()}」正在主比對視窗掃檢使用中，禁止重建標準件！請改存其他名稱。")
            return
        n = self.sp_gold_unit.value()
        urect = self.unit_rect_by_no(n)
        if urect is None:
            return
        gdir = self.golden_dir(create=True)
        self._save_program_fov_image(os.path.dirname(gdir))
        rdir = os.path.join(gdir, "refs")
        if os.path.isdir(rdir):
            shutil.rmtree(rdir)
        os.makedirs(rdir, exist_ok=True)
        x, y, w, h = urect
        unit_img = safe_crop(self.img, x + w / 2.0, y + h / 2.0, w, h)
        imwrite_any(os.path.join(gdir, "unit.png"), unit_img)
        want_blob_snap = bool(getattr(self, "ck_auto_blob_snap", None) and self.ck_auto_blob_snap.isChecked())
        off_map = self.recipe["coords"].setdefault("ref_offset_mm", {})
        snapped_cnt = 0
        refs = {}
        tasks = []
        for ref, cx, cy, sw, sh in self.comp_px_list(urect):
            if want_blob_snap and ref not in off_map:
                _, rf_body_ch, _ = self._get_spec_channels(ref)
                sdx, sdy, _bsc, stag = _snap_component_body_near_coord(
                    self.img, cx, cy, sw, sh,
                    ppm_x=self.geo.ppm_x, ppm_y=self.geo.ppm_y,
                    ref_tpl=None, min_blob_gain=0.14, body_channel=rf_body_ch,
                )
                if stag != "none" and math.hypot(sdx, sdy) >= 2.0:
                    cx += sdx
                    cy += sdy
                    off_map[ref] = [round(sdx / max(self.geo.ppm_x, 1e-6), 4), round(sdy / max(self.geo.ppm_y, 1e-6), 4)]
                    snapped_cnt += 1
            patch = safe_crop(self.img, cx, cy, sw, sh)
            refs[ref] = [patch]
            tasks.append((ref, patch))

        def _write_one(item):
            rf, pt = item
            d = os.path.join(rdir, rf)
            os.makedirs(d, exist_ok=True)
            imwrite_any(os.path.join(d, "main.png"), pt)

        if len(tasks) > 8:
            with ThreadPoolExecutor(max_workers=min(12, len(tasks))) as ex:
                list(ex.map(_write_one, tasks))
        else:
            for item in tasks:
                _write_one(item)

        meta = {
            "unit": n, "ppm": self.geo.ppm, "ppm_x": self.geo.ppm_x, "ppm_y": self.geo.ppm_y,
            "urect": [round(float(x), 3), round(float(y), 3), round(float(w), 3), round(float(h), 3)],
            "image": os.path.basename(self.img_path), "build": APP_BUILD, "t": time.strftime("%Y-%m-%d %H:%M:%S"),
            "machine": self.ed_machine.text().strip(),
            "processed_refs": [],
        }
        with open(os.path.join(gdir, "golden.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=1)
        self.golden = {
            "unit": unit_img, "ppm": self.geo.ppm, "ppm_x": self.geo.ppm_x, "ppm_y": self.geo.ppm_y,
            "refs": refs, "ref_feats": {r: [[]] for r in refs}, "features": {}, "meta": meta,
        }
        self._save_golden_pack(gdir)
        # 若有自動色差圖塊鎖中並更新 ref_offset_mm，同步回寫基底 recipe.json
        bdir = self.bd_dir(create=False)
        if snapped_cnt > 0 and bdir and os.path.isfile(os.path.join(bdir, "recipe.json")):
            self.ui_to_recipe()
            with open(os.path.join(bdir, "recipe.json"), "w", encoding="utf-8") as f:
                json.dump(self.recipe, f, ensure_ascii=False, indent=1)
        snap_note = f"（自動色差圖塊拉正 {snapped_cnt} 顆半截元件）" if snapped_cnt > 0 else ""
        self.lb_goldinfo.setText(f"標準件（程式下 golden/）：第 {n} 片，{len(refs)} 顆，X {1000/self.geo.ppm_x:.2f} / Y {1000/self.geo.ppm_y:.2f} um/px")
        self.fill_refs()
        self.notify("ok", f"標準件已建立於 {gdir}（共 {len(refs)} 顆{snap_note}，可點上方「前往第一顆未處理」或「元件庫」快速套用）")

    def auto_snap_all_golden_blobs(self, refs_subset=None, quiet=False):
        """對目前已載入標準件的所有元件（或指定子集）於座標附近掃描 CIE Lab 色差圖塊，
        自動將裁到一半形狀的元件拉回正中心、回寫 ref_offset_mm、重建主料並同步平移既有 PIN1 座標。回傳拉正顆數。"""
        if not self.golden or not self.recipe.get("coords", {}).get("rows"):
            if not quiet:
                self.notify("warn", "請先建立或載入標準件")
            return 0
        if self._is_program_locked(self.bd()):
            if not quiet:
                self.notify("error", f"🔒 程式「{self.bd()}」正在主比對視窗掃檢使用中，禁止修改標準件！")
            return 0
        c_cfg = self.recipe["coords"]
        row_map = {r["ref"]: r for r in c_cfg.get("rows", []) if r.get("ref")}
        off_map = c_cfg.setdefault("ref_offset_mm", {})
        g_px, g_py = float(self.golden["ppm_x"]), float(self.golden["ppm_y"])
        k_unit = UNIT_TO_MM[c_cfg["unit"]]
        b_rot90 = bool(c_cfg.get("rot90", False))

        # 優先取用標準 FOV 大圖（含 meta urect 或目前非比對大圖），否則退回 golden["unit"]
        src_img = None
        urect_use = None
        s_px, s_py = g_px, g_py
        need_to_gold = False
        bdir = self.bd_dir(create=False)
        m_ur = self.golden.get("meta", {}).get("urect")
        if getattr(self, "_img_loaded_from", "") != "compare" and self.img is not None and self.ensure_geo(quiet=True):
            g_unit_no = int(self.golden.get("meta", {}).get("unit", 1) or 1)
            ur = self.unit_rect_by_no(g_unit_no)
            if ur is not None:
                src_img, urect_use = self.img, ur
                s_px, s_py = float(self.geo.ppm_x), float(self.geo.ppm_y)
                need_to_gold = True
        if src_img is None and bdir:
            fov_p = self._find_program_fov_image(bdir, self.recipe)
            gfov = imread_any(fov_p) if fov_p else None
            if gfov is not None and isinstance(m_ur, (list, tuple)) and len(m_ur) == 4:
                src_img, urect_use = gfov, tuple(float(v) for v in m_ur)
        if src_img is None and self.golden.get("unit") is not None:
            gu = self.golden["unit"]
            src_img = gu
            urect_use = (0.0, 0.0, float(gu.shape[1]), float(gu.shape[0]))
        if src_img is None or urect_use is None:
            return 0

        targets = [r for r in (refs_subset or list(self.golden["refs"].keys())) if r in row_map]
        snapped_refs = []
        for ar in targets:
            r_row = row_map[ar]
            lcx, lcy = comp_center_px(urect_use, r_row["x"] * k_unit, r_row["y"] * k_unit, s_px, s_py, c_cfg)
            odx, ody = off_map.get(ar, (0.0, 0.0))
            lcx += float(odx) * s_px
            lcy += float(ody) * s_py
            aw_mm, ah_mm = crop_size_xy_mm(ar, self.recipe["crop_mm"], rot_deg=r_row.get("rot", 0.0), board_rot90=b_rot90)
            cw_px, ch_px = aw_mm * s_px, ah_mm * s_py
            _, ar_body_ch, _ = self._get_spec_channels(ar)
            sdx, sdy, _bsc, stag = _snap_component_body_near_coord(
                src_img, lcx, lcy, cw_px, ch_px, ppm_x=s_px, ppm_y=s_py, ref_tpl=None, min_blob_gain=0.12, body_channel=ar_body_ch,
            )
            if stag == "none" or math.hypot(sdx, sdy) < 2.0:
                continue
            add_dx_mm = sdx / max(s_px, 1e-6)
            add_dy_mm = sdy / max(s_py, 1e-6)
            off_map[ar] = [round(float(odx) + add_dx_mm, 4), round(float(ody) + add_dy_mm, 4)]
            cur_m = self.golden["refs"].get(ar, [])
            old_hw = cur_m[0].shape[:2] if (cur_m and cur_m[0] is not None and cur_m[0].size > 0) else None
            raw_crop = safe_crop(src_img, lcx + sdx, lcy + sdy, cw_px, ch_px)
            new_main = self.to_golden_res(raw_crop) if need_to_gold else raw_crop
            if new_main is None or new_main.size == 0:
                continue
            d = self.ref_dir(ar, create=True)
            if d:
                imwrite_any(os.path.join(d, "main.png"), new_main)
            imgs_ar, feat_lists_ar = self._load_ref_templates(ar)
            self.golden["refs"][ar] = imgs_ar
            self.golden.setdefault("ref_feats", {})[ar] = feat_lists_ar
            # 同步平移既有 PIN1 座標
            flist = self.golden.get("features", {}).get(ar)
            if flist and old_hw is not None:
                old_h, old_w = old_hw
                new_h, new_w = new_main.shape[:2]
                dx_f = (new_w - old_w) / 2.0 - add_dx_mm * g_px
                dy_f = (new_h - old_h) / 2.0 - add_dy_mm * g_py
                if abs(dx_f) >= 0.5 or abs(dy_f) >= 0.5:
                    for fi in flist:
                        fr = fi.get("rect")
                        if fr and len(fr) == 4:
                            fw, fh = max(3, int(round(fr[2] - fr[0]))), max(3, int(round(fr[3] - fr[1])))
                            nx0 = max(0, min(max(0, new_w - fw), int(round(fr[0] + dx_f))))
                            ny0 = max(0, min(max(0, new_h - fh), int(round(fr[1] + dy_f))))
                            nx1, ny1 = min(new_w, max(nx0 + 3, nx0 + fw)), min(new_h, max(ny0 + 3, ny0 + fh))
                            fi["rect"] = [nx0, ny0, nx1, ny1]
                            fsr = fi.get("search_rect")
                            if fsr and len(fsr) == 4:
                                fi["search_rect"] = [
                                    max(0, min(nx0, int(round(fsr[0] + dx_f)))),
                                    max(0, min(ny0, int(round(fsr[1] + dy_f)))),
                                    min(new_w, max(nx1, int(round(fsr[2] + dx_f)))),
                                    min(new_h, max(ny1, int(round(fsr[3] + dy_f)))),
                                ]
                    self._save_ref_features_meta(ar, flist)
            snapped_refs.append(ar)

        if snapped_refs:
            self._save_golden_pack()
            if bdir and os.path.isfile(os.path.join(bdir, "recipe.json")):
                self.ui_to_recipe()
                with open(os.path.join(bdir, "recipe.json"), "w", encoding="utf-8") as f:
                    json.dump(self.recipe, f, ensure_ascii=False, indent=1)
            self.fill_refs()
            cur = self.cur_ref()
            if cur:
                self.fill_alts(cur)
                self.fill_features(cur)
            if not quiet:
                self.record_audit("色差圖塊對中", f"共 {len(snapped_refs)} 顆", f"自動拉正半截元件：{', '.join(snapped_refs[:10])}")
                self.notify("ok", f"✓ 一鍵色差圖塊對中完成：已拉正 {len(snapped_refs)} 顆偏位／半截元件並更新標準主料")
        elif not quiet:
            self.notify("info", "全部元件已對齊色差圖塊正中心，無需調整")
        return len(snapped_refs)

    def load_golden(self, silent=False, force_rescan=False, preloaded_pack=None):
        gdir = self.golden_dir(create=False)
        if not gdir:
            if not silent:
                self.notify("warn", "此程式尚無標準件")
            return
        loaded_from_pack = False
        if force_rescan:
            packed = None
        elif preloaded_pack is not None:
            packed = preloaded_pack
        else:
            packed = self._load_golden_pack(gdir)
        if packed is not None:
            meta, unit_img, refs, ref_feats, features = packed
            loaded_from_pack = True
        else:
            mp = os.path.join(gdir, "golden.json")
            try:
                with open(mp, "r", encoding="utf-8") as f:
                    meta = json.load(f)
            except Exception:
                if not silent:
                    self.notify("warn", "此程式尚無標準件")
                return
            unit_img = imread_any(os.path.join(gdir, "unit.png"))
            if unit_img is None:
                return
            refs = {}
            ref_feats = {}
            features = {}
            rdir = os.path.join(gdir, "refs")
            ref_dirs = []
            try:
                ref_dirs = sorted(
                    ((e.name, e.path) for e in os.scandir(rdir) if e.is_dir()),
                    key=lambda kv: kv[0],
                )
            except Exception:
                ref_dirs = []
            if len(ref_dirs) > 4:
                with ThreadPoolExecutor(max_workers=min(16, len(ref_dirs))) as ex:
                    results = list(ex.map(lambda kv: self._load_ref_dir_fast(kv[0], kv[1]), ref_dirs))
            else:
                results = [self._load_ref_dir_fast(rn, rp) for rn, rp in ref_dirs]
            for rn, imgs, fl_list, flist in results:
                if imgs:
                    refs[rn] = imgs
                    ref_feats[rn] = fl_list
                    if flist:
                        features[rn] = flist

        ppm_x, ppm_y = float(meta.get("ppm_x", meta["ppm"])), float(meta.get("ppm_y", meta["ppm"]))
        self.golden = {
            "unit": unit_img, "ppm": (ppm_x + ppm_y) / 2.0, "ppm_x": ppm_x, "ppm_y": ppm_y,
            "refs": refs, "ref_feats": ref_feats, "features": features, "meta": meta,
        }
        # 舊程式初次透過併發資料夾載入後，自動補寫單檔 golden_pack.zip，下次開啟瞬間完成！
        if not loaded_from_pack:
            self._save_golden_pack(gdir)

        alt_feat_cnt = sum(len(fl) for fls in ref_feats.values() for fl in fls)
        feat_cnt = sum(len(v) for v in features.values()) + alt_feat_cnt
        fast_tag = "［極速快取包］" if loaded_from_pack else ""
        self.lb_goldinfo.setText(f"已載入標準件{fast_tag}：第 {meta['unit']} 片，{len(refs)} 顆，特徵/PIN1 {feat_cnt} 個（{gdir}）")
        self.fill_refs()
        if not silent:
            self.notify("ok", f"標準件已載入{fast_tag}：{len(refs)} 顆（含 {feat_cnt} 個特徵/PIN1）")

    def _ref_bom_map(self):
        bom_map = dict(self._active_smd_ref_map())
        for row in (self.recipe.get("coords", {}).get("rows") or []):
            rf = row.get("ref")
            if rf and rf not in bom_map and (row.get("spec") or row.get("smd_spec") or row.get("pin1_pn") or row.get("need_pin1")):
                bom_map[rf] = {
                    "spec": row.get("spec") or row.get("smd_spec") or "",
                    "pin1_pn": row.get("pin1_pn", ""),
                    "need_pin1": bool(row.get("need_pin1", False)),
                }
        return bom_map

    def _ref_spec_text(self, ref):
        if not ref:
            return ""
        meta = self._ref_bom_map().get(ref) or {}
        return str(meta.get("spec") or "").strip()

    def _ref_process_state(self, ref, bom_map=None):
        """判斷單顆標準件元件的處理狀態：
        - ('need_pin1', '⚠ 缺PIN1'): BOM 標記必設 PIN1 但目前尚未建立任何特徵點
        - ('done', '✓ 已處理'): 已於本流程處理過（調橘框／加代料／加特徵／元件庫套用／手動標記），或已有代料／特徵點
        - ('pending', '⚠ 未處理'): 尚未被處理過，需示警並由引導按鈕帶往確認
        """
        if not self.golden or ref not in self.golden.get("refs", {}):
            return ("pending", "⚠ 未處理")
        bmap = bom_map if bom_map is not None else self._ref_bom_map()
        meta_b = bmap.get(ref) or {}
        need_pin1 = bool(meta_b.get("need_pin1", False))
        imgs = self.golden.get("refs", {}).get(ref, [])
        fc = len(self.golden.get("features", {}).get(ref, []))
        alt_fc = sum(len(fl) for fl in self.golden.get("ref_feats", {}).get(ref, []))
        total_fc = fc + alt_fc
        if need_pin1 and total_fc == 0:
            return ("need_pin1", "⚠ 缺PIN1")
        proc_set = set((self.golden.get("meta") or {}).get("processed_refs") or [])
        if ref in proc_set or len(imgs) > 1 or total_fc > 0:
            return ("done", "✓ 已處理")
        return ("pending", "⚠ 未處理")

    def _mark_refs_processed(self, refs_list, save=True):
        if not self.golden:
            return
        valid_refs = self.golden.get("refs", {})
        meta = self.golden.setdefault("meta", {})
        proc_set = set(meta.get("processed_refs") or [])
        changed = False
        for rf in (refs_list or []):
            if rf in valid_refs and rf not in proc_set:
                proc_set.add(rf)
                changed = True
        if changed or "processed_refs" not in meta:
            meta["processed_refs"] = sorted(proc_set)
            gdir = self.golden_dir(create=False)
            if gdir and os.path.isdir(gdir):
                try:
                    with open(os.path.join(gdir, "golden.json"), "w", encoding="utf-8") as f:
                        json.dump(meta, f, ensure_ascii=False, indent=1)
                except Exception:
                    pass
            if save:
                self._save_golden_pack(gdir)

    def _update_golden_progress_banner(self, bom_map=None):
        if not hasattr(self, "lb_gold_progress"):
            return
        if not self.golden or not self.golden.get("refs"):
            self.w_gold_progress.setStyleSheet(
                "QWidget#GoldProgressCard { background:#f8f9fa; border:1px solid #dadce0; border-radius:6px; }"
            )
            self.lb_gold_progress.setStyleSheet(
                "border:none;background:transparent;font-weight:700;font-size:13px;color:#5f6368;"
            )
            self.lb_gold_progress.setText("尚未建立或載入標準件（建立後請逐顆確認或透過元件庫套用）")
            self.btn_goto_unprocessed.setEnabled(False)
            self.btn_goto_unprocessed.setText("前往第一顆未處理（從最上列）")
            return

        bmap = bom_map if bom_map is not None else self._ref_bom_map()
        total = len(self.golden["refs"])
        done_cnt = 0
        need_pin1_cnt = 0
        for ref in self.golden["refs"]:
            st, _ = self._ref_process_state(ref, bmap)
            if st == "done":
                done_cnt += 1
            elif st == "need_pin1":
                need_pin1_cnt += 1
        unproc_cnt = total - done_cnt

        if unproc_cnt > 0:
            if need_pin1_cnt > 0:
                self.w_gold_progress.setStyleSheet(
                    "QWidget#GoldProgressCard { background:#fce8e6; border:1px solid #f28b82; border-radius:6px; }"
                )
                txt_col = "#c5221f"
                pin_note = f"（含 {need_pin1_cnt} 顆必設 PIN1 尚未框選）"
            else:
                self.w_gold_progress.setStyleSheet(
                    "QWidget#GoldProgressCard { background:#fef7e0; border:1px solid #f9ab00; border-radius:6px; }"
                )
                txt_col = "#b06000"
                pin_note = ""
            self.lb_gold_progress.setStyleSheet(
                f"border:none;background:transparent;font-weight:700;font-size:13px;color:{txt_col};"
            )
            self.lb_gold_progress.setText(
                f"⚠ 尚未完成標準件設定：已處理 {done_cnt} 顆｜未處理 {unproc_cnt} 顆（共 {total} 顆）{pin_note}"
            )
            self.btn_goto_unprocessed.setEnabled(True)
            self.btn_goto_unprocessed.setText(f"前往未處理（剩 {unproc_cnt} 顆，從最上列）")
        else:
            self.w_gold_progress.setStyleSheet(
                "QWidget#GoldProgressCard { background:#e6f4ea; border:1px solid #81c995; border-radius:6px; }"
            )
            self.lb_gold_progress.setStyleSheet(
                "border:none;background:transparent;font-weight:700;font-size:13px;color:#137333;"
            )
            self.lb_gold_progress.setText(
                f"✓ 標準件已全部處理完成：已處理 {done_cnt} 顆｜未處理 0 顆（共 {total} 顆）"
            )
            self.btn_goto_unprocessed.setEnabled(False)
            self.btn_goto_unprocessed.setText("✓ 全部元件皆已處理")

    def fill_refs(self):
        cur = self.cur_ref()
        if not self.golden:
            self.tb_refs.setRowCount(0)
            self.lst_alt.clear()
            self.lst_feat.clear()
            self._update_golden_progress_banner()
            return
        bom_map = self._ref_bom_map()
        sorted_refs = sorted(self.golden["refs"].items())
        sel_row = -1
        bg_pending = QBrush(QColor("#fff4f2"))
        bg_pin1 = QBrush(QColor("#fff8e1"))
        bg_done = QBrush(QColor("#ffffff"))
        self.tb_refs.setUpdatesEnabled(False)
        try:
            self.tb_refs.setRowCount(len(sorted_refs))
            for r, (ref, imgs) in enumerate(sorted_refs):
                fc = len(self.golden.get("features", {}).get(ref, []))
                alt_fc = sum(len(fl) for fl in self.golden.get("ref_feats", {}).get(ref, []))
                total_fc = fc + alt_fc
                meta = bom_map.get(ref) or {}
                need_pin1 = bool(meta.get("need_pin1", False))
                spec = str(meta.get("spec") or "").strip()
                pin1_pn = str(meta.get("pin1_pn") or "").strip()
                st_code, st_label = self._ref_process_state(ref, bom_map)

                it_ref = QTableWidgetItem(ref)
                if need_pin1 or st_code != "done":
                    f_b = it_ref.font()
                    f_b.setBold(True)
                    it_ref.setFont(f_b)
                it_cnt = QTableWidgetItem(str(len(imgs)))

                if need_pin1:
                    if total_fc == 0:
                        it_pin = QTableWidgetItem("⚠ 必設PIN1")
                        it_pin.setForeground(QBrush(QColor("#d93025")))
                    else:
                        it_pin = QTableWidgetItem(f"✓ PIN1 ({total_fc})")
                        it_pin.setForeground(QBrush(QColor("#137333")))
                    f_p = it_pin.font()
                    f_p.setBold(True)
                    it_pin.setFont(f_p)
                else:
                    it_pin = QTableWidgetItem(str(total_fc) if total_fc else "—")

                if spec and pin1_pn:
                    col3 = f"{spec} [PN:{pin1_pn}]"
                elif spec:
                    col3 = spec
                elif pin1_pn:
                    col3 = f"PIN1 PN:{pin1_pn}｜golden/refs/{ref}/"
                else:
                    col3 = f"golden/refs/{ref}/"
                it_spec = QTableWidgetItem(col3)

                it_st = QTableWidgetItem(st_label)
                f_s = it_st.font()
                f_s.setBold(True)
                it_st.setFont(f_s)
                if st_code == "done":
                    it_st.setForeground(QBrush(QColor("#137333")))
                    row_bg = bg_done
                elif st_code == "need_pin1":
                    it_st.setForeground(QBrush(QColor("#c5221f")))
                    row_bg = bg_pin1
                else:
                    it_st.setForeground(QBrush(QColor("#d93025")))
                    row_bg = bg_pending

                for c_idx, cell in enumerate((it_ref, it_cnt, it_pin, it_spec, it_st)):
                    cell.setBackground(row_bg)
                    self.tb_refs.setItem(r, c_idx, cell)
                if ref == cur:
                    sel_row = r
        finally:
            self.tb_refs.setUpdatesEnabled(True)
        if sel_row >= 0:
            self.tb_refs.selectRow(sel_row)
        self._update_golden_progress_banner(bom_map)

    def show_ref(self, r, _c):
        if not self.golden:
            return
        it = self.tb_refs.item(r, 0)
        if it:
            self.fill_alts(it.text())
            self.fill_features(it.text())

    def goto_first_unprocessed_ref(self):
        """從標準件清單最上列（第 1 列）往下尋找第一顆尚未處理的元件，直接選取、捲動並聚焦右側大圖。"""
        if not self.golden or not self.golden.get("refs"):
            self.notify("warn", "尚未建立或載入標準件")
            return None
        bom_map = self._ref_bom_map()
        for r in range(self.tb_refs.rowCount()):
            it = self.tb_refs.item(r, 0)
            if not it:
                continue
            ref = it.text()
            st_code, st_label = self._ref_process_state(ref, bom_map)
            if st_code != "done":
                self.tb_refs.selectRow(r)
                self.tb_refs.setCurrentCell(r, 0)
                self.tb_refs.scrollToItem(it, QAbstractItemView.PositionAtCenter)
                self.show_ref(r, 0)
                g_unit = int(self.golden.get("meta", {}).get("unit", self.sp_gold_unit.value()) or 1)
                if self.img is not None and self.ensure_geo(quiet=True):
                    self._focus_view_on_ref(ref, g_unit)
                self.notify("info", f"已引導至最上方未處理元件（第 {r + 1} 列）：{ref}（{st_label}）")
                return ref
        self.notify("ok", "✓ 所有標準件元件皆已處理完成！")
        return None

    def mark_current_ref_processed(self):
        """手動確認目前選取元件的主料切圖已符合要求並標記為「已處理」（必設 PIN1 元件若無特徵點則不允許略過）。"""
        ref = self.cur_ref()
        if not self.golden or not ref:
            self.notify("warn", "請先在位號清單中選取目標元件")
            return False
        bom_map = self._ref_bom_map()
        st_code, _ = self._ref_process_state(ref, bom_map)
        if st_code == "need_pin1":
            self.notify("warn", f"⚠ {ref} 為必設 PIN1 元件，尚未設定特徵點／PIN1，請先框選特徵點或從元件庫套用！")
            return False
        self._mark_refs_processed([ref], save=True)
        self.fill_refs()
        self.record_audit("標準件確認", ref, "手動標記為已處理")
        self.notify("ok", f"✓ 已標記 {ref} 為已處理")
        return True

    def open_component_library(self):
        """開啟非模態跨程式元件庫視窗，抓取公用槽內其他程式相同品名的影像／橘框／PIN1。"""
        root_dir = self.ed_root.text().strip()
        if not root_dir or not os.path.isdir(root_dir):
            self.notify("warn", "請先設定有效的公用槽路徑，才能掃描其他程式的元件庫")
            return
        self.comp_lib_win.open_for_ref(self.cur_ref())

    def import_from_component_library(
        self, target_ref, lib_entry, mode="alt", img_indices=None,
        sync_refs=None, assets=None, quiet=False,
    ):
        """從跨程式元件庫抓取指定來源元件的影像（與選用之橘框尺寸／PIN1 特徵），
        自動依 CAD 旋轉角 Δθ 與兩支程式像素解析度 (ppm_x, ppm_y) 旋轉縮放後套用至本程式目標元件（或同品名群組）。
        mode='alt': 加入為代料；mode='main_and_pin1': 覆蓋主料＋更新橘框尺寸＋同步 PIN1 特徵點。
        回傳成功處理的目標元件顆數。
        """
        if not self.golden or not target_ref or not lib_entry:
            return 0
        if self._is_program_locked(self.bd()):
            if not quiet:
                self.notify("error", f"🔒 程式「{self.bd()}」正在主比對視窗掃檢使用中，禁止於程式建立視窗匯入覆蓋！")
            return 0
        if not self.golden_dir(create=False):
            if not quiet:
                self.notify("warn", "請先設定公用槽與程式名稱並建立標準件")
            return 0

        if assets is None:
            assets = load_component_library_ref_assets(lib_entry.get("gdir", ""), lib_entry.get("ref", ""))
        src_imgs = assets.get("imgs") or []
        src_ref_feats = assets.get("ref_feats") or []
        src_feats = assets.get("features") or []
        if not src_imgs:
            return 0

        if img_indices:
            sel_pairs = [(i, src_imgs[i]) for i in img_indices if 0 <= i < len(src_imgs)]
        else:
            sel_pairs = list(enumerate(src_imgs))
        if not sel_pairs:
            sel_pairs = [(0, src_imgs[0])]

        targets = [r for r in (sync_refs or [target_ref]) if r in self.golden["refs"]]
        if target_ref in self.golden["refs"] and target_ref not in targets:
            targets.insert(0, target_ref)
        if not targets:
            return 0

        c_cfg = self.recipe["coords"]
        row_map = {r["ref"]: r for r in (c_cfg.get("rows") or []) if r.get("ref")}
        g_px = float(self.golden.get("ppm_x", self.golden.get("ppm", 10.0)) or 10.0)
        g_py = float(self.golden.get("ppm_y", self.golden.get("ppm", 10.0)) or 10.0)

        src_prog = str(lib_entry.get("program") or "")
        src_ref = str(lib_entry.get("ref") or "")
        src_rot = float(lib_entry.get("rot", 0.0) or 0.0)
        src_w_mm = float(lib_entry.get("crop_w_mm", 0.0) or 0.0)
        src_h_mm = float(lib_entry.get("crop_h_mm", 0.0) or 0.0)
        src_ppm_x = float(assets.get("ppm_x", lib_entry.get("ppm_x", g_px)) or g_px)
        src_ppm_y = float(assets.get("ppm_y", lib_entry.get("ppm_y", g_py)) or g_py)
        src_main_shape = src_imgs[0].shape[:2]
        if src_w_mm <= 0.05 or src_h_mm <= 0.05:
            src_w_mm = src_main_shape[1] / max(src_ppm_x, 1e-6)
            src_h_mm = src_main_shape[0] / max(src_ppm_y, 1e-6)

        src_cfg = lib_entry.get("coord_cfg") or {}
        src_sign = coord_visual_rot_sign(src_cfg)
        tgt_sign = coord_visual_rot_sign(c_cfg)
        src_board_rot = coord_board_visual_rot_deg(src_cfg)
        tgt_board_rot = coord_board_visual_rot_deg(c_cfg)
        src_vis_rot = src_board_rot + src_sign * src_rot

        succeeded = []
        rotated_cnt = 0
        pin1_applied = 0
        ts_base = now_ms_stamp()

        for idx_a, ar in enumerate(targets):
            d_ar = self.ref_dir(ar, create=True)
            if not d_ar:
                continue
            tgt_rot = float(row_map.get(ar, {}).get("rot", 0.0) or 0.0)
            tgt_vis_rot = tgt_board_rot + tgt_sign * tgt_rot
            phi_deg = (tgt_vis_rot - src_vis_rot) % 360.0
            if abs(phi_deg) > 1.0 and abs(phi_deg - 360.0) > 1.0:
                rotated_cnt += 1

            if mode == "main_and_pin1":
                aw_mm, ah_mm = adapt_box_size_for_rotation(src_w_mm, src_h_mm, 0.0, phi_deg)
                ar_val = round(aw_mm, 3) if abs(aw_mm - ah_mm) < 1e-3 else [round(aw_mm, 3), round(ah_mm, 3)]
                self.recipe["crop_mm"][ar] = ar_val
                tw = max(8, int(round(aw_mm * g_px)))
                th = max(8, int(round(ah_mm * g_py)))

                # 第 1 張選取影像（預設為來源主料）旋轉縮放覆蓋本位號主料 main.png
                _, primary_im = sel_pairs[0]
                rot_main = rotate_patch_for_angle(primary_im, phi_deg)
                if rot_main is None or rot_main.size == 0:
                    continue
                if rot_main.shape[1] != tw or rot_main.shape[0] != th:
                    interp = cv2.INTER_AREA if (rot_main.shape[1] >= tw and rot_main.shape[0] >= th) else cv2.INTER_CUBIC
                    new_main = cv2.resize(rot_main, (tw, th), interpolation=interp)
                else:
                    new_main = rot_main.copy()
                imwrite_any(os.path.join(d_ar, "main.png"), new_main)

                # 若同時有多選額外代料影像，一併旋轉縮放加入本位號代料
                if len(sel_pairs) > 1:
                    meta_ar = self.ref_meta(ar)
                    for sub_i, (orig_idx, ex_im) in enumerate(sel_pairs[1:], start=1):
                        rot_ex = rotate_patch_for_angle(ex_im, phi_deg)
                        if rot_ex is None or rot_ex.size == 0:
                            continue
                        if rot_ex.shape[1] != tw or rot_ex.shape[0] != th:
                            interp = cv2.INTER_AREA if (rot_ex.shape[1] >= tw and rot_ex.shape[0] >= th) else cv2.INTER_CUBIC
                            rot_ex = cv2.resize(rot_ex, (tw, th), interpolation=interp)
                        fn_ex = f"alt_{ts_base}_{idx_a:02d}_{sub_i:02d}.png"
                        imwrite_any(os.path.join(d_ar, fn_ex), rot_ex)
                        meta_ar[fn_ex] = {
                            "part_no": f"LIB:{src_prog}/{src_ref}#{orig_idx}",
                            "by": self.ed_machine.text().strip(),
                            "t": time.strftime("%Y-%m-%d %H:%M:%S"),
                            "src": f"元件庫:{src_prog}/{src_ref}",
                        }
                    self.ref_meta_save(ar, meta_ar)

                # 同步轉換來源 PIN1／特徵點與 PIN1 搜尋框（同時涵蓋跨程式板面旋轉角差與解析度比例）
                for f_i, fi in enumerate(src_feats):
                    f_rect = fi.get("rect")
                    if not f_rect or len(f_rect) != 4:
                        continue
                    t_rect, _ = transform_rect_for_rotation(
                        f_rect, src_main_shape, (th, tw), 0.0, 0.0,
                        ppm_x=g_px, ppm_y=g_py, explicit_phi_deg=phi_deg,
                        src_ppm_x=src_ppm_x, src_ppm_y=src_ppm_y,
                    )
                    t_srect = None
                    if fi.get("search_rect") and len(fi["search_rect"]) == 4:
                        t_srect, _ = transform_rect_for_rotation(
                            fi["search_rect"], src_main_shape, (th, tw), 0.0, 0.0,
                            ppm_x=g_px, ppm_y=g_py, explicit_phi_deg=phi_deg,
                            src_ppm_x=src_ppm_x, src_ppm_y=src_ppm_y,
                        )
                        t_srect = (
                            max(0, min(t_srect[0], t_rect[0])),
                            max(0, min(t_srect[1], t_rect[1])),
                            min(tw, max(t_srect[2], t_rect[2])),
                            min(th, max(t_srect[3], t_rect[3])),
                        )
                    ar_crop = new_main[t_rect[1]:t_rect[3], t_rect[0]:t_rect[2]].copy()
                    if ar_crop.size == 0 and fi.get("tpl") is not None:
                        rt_f = rotate_patch_for_angle(fi["tpl"], phi_deg)
                        rw_f = max(3, t_rect[2] - t_rect[0])
                        rh_f = max(3, t_rect[3] - t_rect[1])
                        ar_crop = cv2.resize(rt_f, (rw_f, rh_f), interpolation=cv2.INTER_AREA)
                    if ar_crop is not None and ar_crop.size > 0:
                        if self._save_single_ref_feature(
                            ar, fi.get("name") or "PIN1", t_rect, ar_crop,
                            float(fi.get("min_score", 0.70)), search_rect=t_srect,
                            replace_same_name=True, uid_suffix=f"_lib_{idx_a:02d}_{f_i:02d}",
                        ):
                            pin1_applied += 1

                imgs_ar, feat_lists_ar = self._load_ref_templates(ar)
                self.golden["refs"][ar] = imgs_ar
                self.golden.setdefault("ref_feats", {})[ar] = feat_lists_ar
                succeeded.append(ar)
            else:
                # mode == "alt": 旋轉並縮放至目標位號現有主料尺寸後加入代料
                cur_mains = self.golden["refs"].get(ar, [])
                if cur_mains and cur_mains[0] is not None and cur_mains[0].size > 0:
                    th, tw = cur_mains[0].shape[:2]
                else:
                    aw_mm, ah_mm = adapt_box_size_for_rotation(src_w_mm, src_h_mm, 0.0, phi_deg)
                    tw = max(8, int(round(aw_mm * g_px)))
                    th = max(8, int(round(ah_mm * g_py)))

                meta_ar = self.ref_meta(ar)
                added_any = False
                for sub_i, (orig_idx, src_im) in enumerate(sel_pairs):
                    rot_im = rotate_patch_for_angle(src_im, phi_deg)
                    if rot_im is None or rot_im.size == 0:
                        continue
                    if rot_im.shape[1] != tw or rot_im.shape[0] != th:
                        interp = cv2.INTER_AREA if (rot_im.shape[1] >= tw and rot_im.shape[0] >= th) else cv2.INTER_CUBIC
                        patch_out = cv2.resize(rot_im, (tw, th), interpolation=interp)
                    else:
                        patch_out = rot_im.copy()
                    fn_alt = f"alt_{ts_base}_{idx_a:02d}_{sub_i:02d}.png"
                    imwrite_any(os.path.join(d_ar, fn_alt), patch_out)
                    tag_idx = f"#{orig_idx}" if len(sel_pairs) > 1 else ""
                    entry_m = {
                        "part_no": f"LIB:{src_prog}/{src_ref}{tag_idx}",
                        "by": self.ed_machine.text().strip(),
                        "t": time.strftime("%Y-%m-%d %H:%M:%S"),
                        "src": f"元件庫:{src_prog}/{src_ref}",
                    }
                    # 若該張來源影像帶有專屬代料特徵點，同步旋轉換算保留
                    if orig_idx < len(src_ref_feats) and src_ref_feats[orig_idx]:
                        af0 = src_ref_feats[orig_idx][0]
                        if af0.get("rect") and len(af0["rect"]) == 4:
                            at_rect, _ = transform_rect_for_rotation(
                                af0["rect"], src_im.shape[:2], (th, tw), 0.0, 0.0,
                                ppm_x=g_px, ppm_y=g_py, explicit_phi_deg=phi_deg,
                                src_ppm_x=src_ppm_x, src_ppm_y=src_ppm_y,
                            )
                            at_crop = patch_out[at_rect[1]:at_rect[3], at_rect[0]:at_rect[2]].copy()
                            if at_crop.size > 0:
                                ffn = f"alt_feat_{ts_base}_{idx_a:02d}_{sub_i:02d}.png"
                                imwrite_any(os.path.join(d_ar, ffn), at_crop)
                                fe = {
                                    "id": f"alt_feat_{ts_base}_{idx_a:02d}_{sub_i:02d}",
                                    "name": af0.get("name") or "PIN1",
                                    "rect": [int(v) for v in at_rect],
                                    "min_score": float(af0.get("min_score", 0.70)),
                                    "file": ffn,
                                }
                                if af0.get("search_rect") and len(af0["search_rect"]) == 4:
                                    at_sr, _ = transform_rect_for_rotation(
                                        af0["search_rect"], src_im.shape[:2], (th, tw), 0.0, 0.0,
                                        ppm_x=g_px, ppm_y=g_py, explicit_phi_deg=phi_deg,
                                        src_ppm_x=src_ppm_x, src_ppm_y=src_ppm_y,
                                    )
                                    fe["search_rect"] = [
                                        max(0, min(at_sr[0], at_rect[0])),
                                        max(0, min(at_sr[1], at_rect[1])),
                                        min(tw, max(at_sr[2], at_rect[2])),
                                        min(th, max(at_sr[3], at_rect[3])),
                                    ]
                                entry_m["features"] = [fe]
                    meta_ar[fn_alt] = entry_m
                    added_any = True
                if added_any:
                    self.ref_meta_save(ar, meta_ar)
                    imgs_ar, feat_lists_ar = self._load_ref_templates(ar)
                    self.golden["refs"][ar] = imgs_ar
                    self.golden.setdefault("ref_feats", {})[ar] = feat_lists_ar
                    succeeded.append(ar)

        if not succeeded:
            return 0

        self._mark_refs_processed(succeeded, save=False)
        if not quiet:
            if mode == "main_and_pin1":
                self.ed_crop.setText(format_crop_mm_table(self.recipe["crop_mm"]))
                bdir = self.bd_dir(create=False)
                if bdir and os.path.isfile(os.path.join(bdir, "recipe.json")):
                    self.ui_to_recipe()
                    with open(os.path.join(bdir, "recipe.json"), "w", encoding="utf-8") as f:
                        json.dump(self.recipe, f, ensure_ascii=False, indent=1)
            self._save_golden_pack()
            self.fill_refs()
            self.fill_alts(target_ref)
            self.fill_features(target_ref)
            act_txt = "覆蓋主料＋套用橘框與PIN1" if mode == "main_and_pin1" else "抓取影像加入代料"
            rot_note = f"（含 {rotated_cnt} 顆自動旋轉適配）" if rotated_cnt > 0 else ""
            pin_note = f"＋套用 {pin1_applied} 個特徵點" if pin1_applied > 0 else ""
            self.record_audit("元件庫抓取", f"{target_ref} 等 {len(succeeded)} 顆", f"來源 {src_prog}/{src_ref}｜{act_txt}{rot_note}{pin_note}")
            self.notify("ok", f"元件庫{act_txt}完成：{len(succeeded)} 顆{rot_note}{pin_note}")
        return len(succeeded)

    def batch_apply_component_library_to_unprocessed(self):
        """掃描公用槽內其他程式的相同品名元件，一鍵自動旋轉縮放套用至本程式所有「未處理」元件（含主料／橘框／PIN1）。
        回傳 (已自動套用顆數, 找不到他程式同品名的未處理顆數)。
        """
        if not self.golden or not self.golden.get("refs"):
            self.notify("warn", "請先建立或載入標準件")
            return (0, 0)
        root_dir = self.ed_root.text().strip()
        if not root_dir or not os.path.isdir(root_dir):
            self.notify("warn", "請先設定有效的公用槽路徑")
            return (0, 0)

        entries = scan_component_library_index(root_dir, exclude_program=self.bd())
        best_by_spec = {}
        for ent in entries:
            sp = ent.get("spec", "")
            if sp and sp not in best_by_spec:
                best_by_spec[sp] = ent

        bom_map = self._ref_bom_map()
        unproc_by_spec = {}
        unmatched_cnt = 0
        for ref in sorted(self.golden["refs"].keys()):
            st_code, _ = self._ref_process_state(ref, bom_map)
            if st_code == "done":
                continue
            sp = str((bom_map.get(ref) or {}).get("spec") or "").strip()
            if sp and sp in best_by_spec:
                unproc_by_spec.setdefault(sp, []).append(ref)
            else:
                unmatched_cnt += 1

        applied_total = 0
        for sp, refs_grp in unproc_by_spec.items():
            ent = best_by_spec[sp]
            cnt = self.import_from_component_library(
                refs_grp[0], ent, mode="main_and_pin1",
                sync_refs=refs_grp, quiet=True,
            )
            applied_total += cnt

        if applied_total > 0:
            self.ed_crop.setText(format_crop_mm_table(self.recipe["crop_mm"]))
            bdir = self.bd_dir(create=False)
            if bdir and os.path.isfile(os.path.join(bdir, "recipe.json")):
                self.ui_to_recipe()
                with open(os.path.join(bdir, "recipe.json"), "w", encoding="utf-8") as f:
                    json.dump(self.recipe, f, ensure_ascii=False, indent=1)
            self._save_golden_pack()
            self.fill_refs()
            cur = self.cur_ref()
            if cur:
                self.fill_alts(cur)
                self.fill_features(cur)
            self.record_audit("元件庫批次套用", f"共 {applied_total} 顆", f"自動配對 {len(unproc_by_spec)} 種同品名（未配對 {unmatched_cnt} 顆）")
            self.notify("ok", f"元件庫一鍵套用完成：已處理 {applied_total} 顆（剩餘未配對 {unmatched_cnt} 顆）")
        else:
            self.notify("info", f"其他程式中暫無可自動配對的相同品名（未配對 {unmatched_cnt} 顆）")
        return (applied_total, unmatched_cnt)

    def golden_comp_local(self):
        gu = self.golden["unit"]
        h, w = gu.shape[:2]
        ppm_x, ppm_y = self.golden["ppm_x"], self.golden["ppm_y"]
        c = self.recipe["coords"]
        k = UNIT_TO_MM[c["unit"]]
        off_map = c.get("ref_offset_mm") or {}
        b_rot90 = bool(c.get("rot90", False))
        out = []
        for r in c["rows"]:
            cx, cy = comp_center_px((0.0, 0.0, float(w), float(h)), r["x"] * k, r["y"] * k, ppm_x, ppm_y, c)
            odx, ody = off_map.get(r["ref"], (0.0, 0.0))
            cx += float(odx) * ppm_x
            cy += float(ody) * ppm_y
            cw_mm, ch_mm = crop_size_xy_mm(r["ref"], self.recipe["crop_mm"], rot_deg=r.get("rot", 0.0), board_rot90=b_rot90)
            out.append((r["ref"], cx, cy, cw_mm * ppm_x, ch_mm * ppm_y))
        return out

    # ======================================================================
    #  比對與覆判（自動寫入右側審核 Log 紀錄）
    # ======================================================================

    def scale_xy(self):
        return self.golden["ppm_x"] / self.geo.ppm_x, self.golden["ppm_y"] / self.geo.ppm_y

    def to_golden_res(self, img):
        sx, sy = self.scale_xy()
        if abs(sx - 1.0) < 1e-3 and abs(sy - 1.0) < 1e-3:
            return img
        return cv2.resize(img, (max(1, int(round(img.shape[1] * sx))), max(1, int(round(img.shape[0] * sy)))),
                          interpolation=cv2.INTER_AREA if (sx < 1.0 or sy < 1.0) else cv2.INTER_LINEAR)

    # ---------- 離線 ONNX 模型掛載 ＆ 多光源副圖管理 ----------
    def pick_onnx_model(self):
        start_dir = LOCAL_MODELS_DIR if os.path.isdir(LOCAL_MODELS_DIR) else get_app_dir()
        p, _ = QFileDialog.getOpenFileName(self, "選擇離線 ONNX 深度特徵模型", start_dir, "ONNX 模型 (*.onnx)")
        if p:
            self.load_onnx_model(p)

    def load_onnx_model(self, path):
        p = normalize_file_path(path)
        if not p or not os.path.isfile(p):
            self.notify("warn", f"找不到 ONNX 模型檔案：{path}")
            return False
        if not OFFLINE_ONNX_ENGINE.load_model(p):
            self.notify("error", f"ONNX 模型載入失敗：{OFFLINE_ONNX_ENGINE.last_error}")
            return False
        self.onnx_model_path = p
        idx = self.cb_vision_model.findData("onnx_hybrid")
        if idx >= 0:
            self.cb_vision_model.setCurrentIndex(idx)
        self._refresh_sec_light_label()
        self.notify("ok", f"已離線掛載 ONNX 深度特徵模型：{os.path.basename(p)}")
        return True

    def pick_secondary_light_images(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "選擇多光源副圖（可複選同軸光／低角光／側藍光大圖）", "", "影像 (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)")
        added = 0
        for p in paths:
            if self.add_secondary_light_image(p, silent=True):
                added += 1
        if added:
            self.notify("ok", f"已掛載 {added} 張副光源大圖（目前共 {len(self.sec_light_images)} 張）")

    def add_secondary_light_image(self, path, label="", silent=False):
        p = normalize_file_path(path)
        if not p or not os.path.isfile(p):
            if not silent:
                self.notify("warn", f"副光源圖檔不存在：{path}")
            return False
        im = imread_any(p)
        if im is None:
            if not silent:
                self.notify("error", f"副光源圖檔讀取失敗：{p}")
            return False
        tag = label.strip() if label else os.path.splitext(os.path.basename(p))[0]
        self.sec_light_images = [x for x in self.sec_light_images if x["path"] != p]
        self.sec_light_images.append({"label": tag, "path": p, "img": im})
        self._refresh_sec_light_label()
        if not silent:
            self.notify("ok", f"已加入副光源大圖：{tag}")
        return True

    def clear_secondary_light_images(self):
        self.sec_light_images = []
        self._refresh_sec_light_label()
        self.notify("info", "已清空副光源實拍大圖清單")

    def _refresh_sec_light_label(self):
        onnx_tag = f"｜ONNX: {os.path.basename(self.onnx_model_path)}" if self.onnx_model_path else ""
        if self.sec_light_images:
            names = ", ".join(x["label"] for x in self.sec_light_images[:4])
            if len(self.sec_light_images) > 4:
                names += f" 等{len(self.sec_light_images)}張"
            self.lb_sec_lights.setText(f"副光源實拍圖：{len(self.sec_light_images)} 張［{names}］{onnx_tag}")
        else:
            spec = f"已啟用單圖 {len(MULTI_LIGHT_CHANNELS)} 光源多光譜（CLAHE/R/G/B/去綠漆/偏光/暗場等）二次檢" if self.ck_spectral_recheck.isChecked() else "未啟用多光譜通道"
            self.lb_sec_lights.setText(f"副光源實拍圖：0 張（{spec}）{onnx_tag}")

    # ---------- 依元件品名（SMD Spec）綁定偏移 px 規格、特徵分數規格與彩虹色差通道 ----------
    def _get_spec_rule(self, ref):
        """回傳 (spec_key, max_offset_px, feat_min_score)；spec_key 優先為完整 SMD 品名，無品名則降級為位號。"""
        spec_key = self._ref_spec_text(ref) or str(ref or "").strip()
        rules = (self.recipe.get("compare") or {}).get("spec_rules") or {}
        rule = rules.get(spec_key) or rules.get(ref) or {}
        max_off = float(rule.get("max_offset_px", 0.0) or 0.0)
        feat_min = float(rule.get("feat_min_score", 0.0) or 0.0)
        return spec_key, max_off, feat_min

    def _get_spec_channels(self, ref):
        """回傳 (spec_key, body_channel, pin1_channel)；若尚未透過 16 宮格綁定則回傳空字串。"""
        spec_key = self._ref_spec_text(ref) or str(ref or "").strip()
        rules = (self.recipe.get("compare") or {}).get("spec_rules") or {}
        rule = rules.get(spec_key) or rules.get(ref) or {}
        body_ch = str(rule.get("body_channel") or "").strip()
        pin1_ch = str(rule.get("pin1_channel") or "").strip()
        if body_ch and body_ch not in RAINBOW_CHANNEL_LABELS:
            body_ch = ""
        if pin1_ch and pin1_ch not in RAINBOW_CHANNEL_LABELS:
            pin1_ch = ""
        return spec_key, body_ch, pin1_ch

    def _set_spec_channel(self, ref, kind, channel_key):
        """將 16 宮格所選彩虹色差通道綁定至元件品名規格（kind='body' 或 'pin1'），並同步回寫 recipe.json。"""
        spec_key = self._ref_spec_text(ref) or str(ref or "").strip()
        if not spec_key:
            return ""
        if self._is_program_locked(self.bd()):
            self.notify("error", f"🔒 程式「{self.bd()}」正在主比對視窗掃檢使用中，禁止修改品名色差規則！")
            return ""
        field = "body_channel" if kind == "body" else "pin1_channel"
        ch_clean = str(channel_key or "").strip()
        if ch_clean and ch_clean not in RAINBOW_CHANNEL_LABELS:
            return ""
        rules = self.recipe.setdefault("compare", {}).setdefault("spec_rules", {})
        cur = dict(rules.get(spec_key) or {})
        if ch_clean:
            cur[field] = ch_clean
        else:
            cur.pop(field, None)
        rules[spec_key] = cur
        bdir = self.bd_dir(create=False)
        if bdir and os.path.isfile(os.path.join(bdir, "recipe.json")):
            self.ui_to_recipe()
            with open(os.path.join(bdir, "recipe.json"), "w", encoding="utf-8") as f:
                json.dump(self.recipe, f, ensure_ascii=False, indent=1)
        return spec_key

    @staticmethod
    def _effective_features_for_ref(feats, spec_feat_min):
        if not feats:
            return []
        if spec_feat_min and float(spec_feat_min) > 0.0:
            s_min = float(spec_feat_min)
            return [dict(fi, min_score=s_min) for fi in feats]
        return list(feats)

    def _set_spec_rule(self, spec_key, max_offset_px, feat_min_score):
        """將偏移上限(px)與特徵允收分數規格綁定至指定元件品名（保留既有彩虹色差通道綁定），並同步寫入同品名特徵門檻與 recipe.json。"""
        if not spec_key:
            return False
        rules = self.recipe.setdefault("compare", {}).setdefault("spec_rules", {})
        max_off = max(0.0, round(float(max_offset_px or 0.0), 1))
        feat_min = max(0.0, min(0.99, round(float(feat_min_score or 0.0), 2)))
        cur = dict(rules.get(spec_key) or {})
        cur["max_offset_px"] = max_off
        cur["feat_min_score"] = feat_min
        rules[spec_key] = cur

        # 若指定了特徵分數規格 (>0)，同步更新該品名所有元件的標準件特徵門檻，確保與基底一致
        synced_feats = 0
        if feat_min > 0.0 and self.golden:
            bmap = self._ref_bom_map()
            for rf in list(self.golden.get("refs", {}).keys()):
                rf_key = str((bmap.get(rf) or {}).get("spec") or "").strip() or rf
                if rf_key != spec_key:
                    continue
                flist = self.golden.get("features", {}).get(rf) or []
                if flist:
                    for fi in flist:
                        fi["min_score"] = feat_min
                    self._save_ref_features_meta(rf, flist)
                    synced_feats += 1
            if synced_feats > 0:
                self._save_golden_pack()

        bdir = self.bd_dir(create=False)
        if bdir and os.path.isfile(os.path.join(bdir, "recipe.json")):
            self.ui_to_recipe()
            with open(os.path.join(bdir, "recipe.json"), "w", encoding="utf-8") as f:
                json.dump(self.recipe, f, ensure_ascii=False, indent=1)
        return True

    def _eval_single_component(
        self, u_no, ux, uy, dx, dy, ref, cx, cy, sw, sh,
        thr, sx, sy, model_mode, align_src="相位", extra_shift_px=(0.0, 0.0), lock_center=False,
    ):
        """單顆元件統一比對核心（初檢、差品重算過篩與大板單顆微調共用），完整記錄影像分數／偏移超標／特徵PIN1異常來源。
        lock_center=True 時直接鎖定於使用者手動指定中心評分，絕不被大範圍搜尋框拉回舊偏移位置。"""
        refs = self.golden["refs"].get(ref) if self.golden else None
        if not refs:
            return None
        ref_feats = self.golden.get("ref_feats", {}).get(ref, [])
        spec_key, max_off_px, spec_feat_min = self._get_spec_rule(ref)
        _, body_ch, pin1_ch = self._get_spec_channels(ref)
        ex_dx, ex_dy = float(extra_shift_px[0]), float(extra_shift_px[1])
        base_gx = ux + (cx + dx) / sx + ex_dx
        base_gy = uy + (cy + dy) / sy + ex_dy
        max_rw = max((float(rp.shape[1]) for rp in refs if rp is not None and rp.size > 0), default=float(sw))
        max_rh = max((float(rp.shape[0]) for rp in refs if rp is not None and rp.size > 0), default=float(sh))
        area_w = max(float(sw), max_rw)
        area_h = max(float(sh), max_rh)
        if lock_center:
            area = self.to_golden_res(safe_crop(self.img, base_gx, base_gy, area_w / sx, area_h / sy))
        else:
            r_smm = self._ref_search_mm(ref)
            r_spx_x, r_spx_y = r_smm * self.golden["ppm_x"], r_smm * self.golden["ppm_y"]
            area = self.to_golden_res(safe_crop(
                self.img,
                base_gx, base_gy,
                (area_w + 2.0 * r_spx_x) / sx, (area_h + 2.0 * r_spx_y) / sy,
            ))
        base_feats = self.golden.get("features", {}).get(ref, [])
        best = (-1.0, 0.0, 0.0, {}, 0)
        for idx_r, rp in enumerate(refs):
            f_for_r = ref_feats[idx_r] if (0 <= idx_r < len(ref_feats) and ref_feats[idx_r]) else base_feats
            sc, ox, oy, bdown = match_component_patch(
                rp, area, model_mode=model_mode, onnx_path=self.onnx_model_path,
                feature_list=f_for_r, body_channel=body_ch,
            )
            if lock_center:
                ox, oy = 0.0, 0.0
            if sc > best[0]:
                best = (sc, ox, oy, bdown, idx_r)

        best_sc, best_ox, best_oy, best_bdown, best_idx = best
        off_px = round(math.hypot(best_ox, best_oy), 1)
        off_ok = not (max_off_px > 0.0 and off_px > max_off_px)

        # 特徵點 / PIN1 逐一驗證（優先套用品名綁定之特徵分數規格與彩虹通道，並以實際配對模板 1:1 尺寸裁切避免縮放變形）
        feat_ok = True
        feat_note = ""
        if 0 <= best_idx < len(ref_feats) and ref_feats[best_idx]:
            raw_feats = ref_feats[best_idx]
            ref_tpl = refs[best_idx]
            feat_prefix = "代料特徵"
        else:
            raw_feats = base_feats
            ref_tpl = refs[0]
            feat_prefix = "特徵"
        active_feats = self._effective_features_for_ref(raw_feats, spec_feat_min)
        if active_feats:
            mp_w = float(ref_tpl.shape[1]) if (ref_tpl is not None and ref_tpl.size > 0) else float(sw)
            mp_h = float(ref_tpl.shape[0]) if (ref_tpl is not None and ref_tpl.size > 0) else float(sh)
            matched_patch = self.to_golden_res(safe_crop(
                self.img,
                base_gx + best_ox / sx, base_gy + best_oy / sy,
                mp_w / sx, mp_h / sy,
            ))
            if ref_tpl is not None and matched_patch.shape[:2] != ref_tpl.shape[:2]:
                matched_patch = cv2.resize(matched_patch, (ref_tpl.shape[1], ref_tpl.shape[0]), interpolation=cv2.INTER_AREA)
            feat_ok, feat_details = check_ref_features(
                matched_patch, active_feats, allow_polarity_band=True, prefer_channel=pin1_ch,
            )
            if feat_ok and ref_tpl is not None:
                excl = []
                for fd in feat_details:
                    if fd.get("shift_px", 0.0) >= 4.0 and fd.get("matched_rect"):
                        excl.append(fd.get("rect"))
                        excl.append(fd.get("matched_rect"))
                if excl:
                    bsc, bbd = _score_body_excluding_rects(
                        ref_tpl, matched_patch, excl, model_mode=model_mode, onnx_path=self.onnx_model_path,
                    )
                    if bsc is not None and bsc > best_sc:
                        best_sc, best_bdown = bsc, bbd
            if not feat_ok:
                bad = [f"{fd['name']}:{fd['score']:.2f}<{fd['min_score']:.2f}" for fd in feat_details if not fd["ok"]]
                feat_note = f"{feat_prefix}異常(" + ", ".join(bad) + ")"
            else:
                feat_note = f"{feat_prefix}OK(" + ", ".join(f"{fd['name']}:{fd['score']:.2f}" for fd in feat_details) + ")"

        ng_reasons = []
        if best_sc < thr:
            ng_reasons.append(f"影像相似度過低({best_sc:.2f}<{thr:.2f})")
        if not off_ok:
            ng_reasons.append(f"偏移超標({off_px:.1f}>{max_off_px:.1f}px)")
        if not feat_ok:
            ng_reasons.append(feat_note)

        status = "NG" if ng_reasons else "OK"
        gx, gy = base_gx + best_ox / sx, base_gy + best_oy / sy
        nat_sw, nat_sh = sw / sx, sh / sy
        return {
            "unit": u_no, "ref": ref, "spec_key": spec_key,
            "score": round(best_sc, 3), "primary_score": round(best_sc, 3),
            "sec_score": None, "off": off_px,
            "max_off_px": max_off_px, "spec_feat_min": spec_feat_min,
            "off_ok": off_ok,
            "status": status, "override": "", "gx": gx, "gy": gy,
            "s": (nat_sw + nat_sh) / 2.0, "sx": nat_sw, "sy": nat_sh,
            "cx_local": cx, "cy_local": cy, "sw_gold": sw, "sh_gold": sh,
            "best_idx": best_idx, "align_src": align_src,
            "feat_ok": feat_ok, "feat_note": feat_note,
            "ng_reasons": ng_reasons,
            "ng_reason": "；".join(ng_reasons) if ng_reasons else "",
            "breakdown": best_bdown, "light_tag": "", "recheck_note": "",
        }

    # ---------- 雙階段比對：初檢（離線多模態引擎）＋ 二次檢（多光源複檢） ----------
    def _set_compare_progress(self, val_permille, stage_text=None, force_events=False):
        """精細進度條更新（0~1000 對應 0%~100%）：999 仍顯示 99%，僅在全部算圖與繪圖完成後才設 1000（100%）。"""
        v = max(0, min(1000, int(val_permille)))
        if self.pb.maximum() != 1000 or self.pb.minimum() != 0:
            self.pb.setRange(0, 1000)
        self.pb.setValue(v)
        if stage_text is not None:
            self.lb_cmpsum.setText(stage_text)
        now = time.perf_counter()
        if force_events or (now - getattr(self, "_pb_last_flush", 0.0)) >= 0.05:
            self._pb_last_flush = now
            QApplication.processEvents()

    def run_compare(self):
        if not self.ensure_geo() or not self.golden:
            self.notify("warn", "請先開啟程式、載入標準件與待測大圖")
            return
        if getattr(self, "_compare_running", False):
            return
        self._compare_running = True
        if not self.builder_mode:
            self._sync_compare_lock_ui()
        if hasattr(self, "btn_run_compare"):
            self.btn_run_compare.setEnabled(False)
        if hasattr(self, "btn_run_recheck"):
            self.btn_run_recheck.setEnabled(False)
        self._refilter_pending = False
        self._refilter_reason = ""
        self._map_located_idx = -1
        cur_ctx = (self.bd(), os.path.normpath(self.img_path) if self.img_path else "")
        if getattr(self, "_unit_override_ctx", None) != cur_ctx:
            self._unit_comp_overrides = {}
            self._unit_override_ctx = cur_ctx
        try:
            self._pb_last_flush = 0.0
            self._set_compare_progress(0, "比對準備中：讀取參數並執行定位...", force_events=True)
            self.ui_to_recipe()
            thr = self.sp_thr.value()
            sx, sy = self.scale_xy()
            model_mode = self.cb_vision_model.currentData() or "hybrid_aoi"

            if model_mode == "onnx_hybrid" and not OFFLINE_ONNX_ENGINE.load_model(self.onnx_model_path):
                self.notify("info", "尚未偵測到本機 .onnx 檔案，已自動以「離線AOI多模態引擎 v6」執行")

            t0 = time.time()
            # 階段 1：大板／小板定位（0% ~ 5%）
            al_mode = self.recipe["alignment"].get("mode", "panel_first")
            panel_dx = panel_dy = 0.0
            panel_ok = False
            has_panel_tpls = any(t is not None for t in self.align_tpls["panel"])
            has_unit_tpls = any(t is not None for t in self.align_tpls["unit"])
            if al_mode in ("panel_first", "dual", "panel_only") and has_panel_tpls:
                self._set_compare_progress(10, "階段 1/4：執行大板對位點定位...", force_events=True)
                pcomb = self.align_test_all("panel", draw=False)
                if pcomb["ok"]:
                    panel_ok, panel_dx, panel_dy = True, pcomb["dx"], pcomb["dy"]
            self._set_compare_progress(25, "階段 1/4：執行小板逐片對位...", force_events=True)

            skip = set(self.recipe["panel"]["skip_units"])
            comps = self.golden_comp_local()
            active_comps = [item for item in comps if self.golden["refs"].get(item[0])]
            active_units = [(rc, n) for rc, n in sorted(self.numbering.items(), key=lambda kv: kv[1]) if n not in skip]
            self.results = []
            self._unit_align_cache = {}

            use_unit_align = bool(
                has_unit_tpls and (al_mode == "unit_only" or al_mode == "dual" or (al_mode == "panel_first" and not panel_ok))
            )
            bfs_unit_offsets = {}
            if use_unit_align:
                bdx = panel_dx if (panel_ok and al_mode in ("panel_first", "dual", "panel_only")) else 0.0
                bdy = panel_dy if (panel_ok and al_mode in ("panel_first", "dual", "panel_only")) else 0.0
                bfs_res = self.align_test_all_units_on_board(draw=False, base_dx=bdx, base_dy=bdy)
                if bfs_res:
                    bfs_unit_offsets = bfs_res.get("offsets", {})

            # 階段 2：逐片逐顆初檢算圖（若啟用自動多光源二次檢保留 75%~95% 給二次檢，否則跑到 95%）
            want_auto_recheck = bool(self.ck_multi_light.isChecked())
            s2_start = 50
            s2_end = 750 if want_auto_recheck else 950
            total_units = len(active_units)
            total_steps = max(1, total_units * max(1, len(active_comps)))
            comp_done = 0
            self._set_compare_progress(
                s2_start,
                f"階段 2/4：初檢算圖中（共 {total_units} 片、{total_units * len(active_comps)} 顆）...",
                force_events=True,
            )

            for u_idx, (rc, n) in enumerate(active_units, start=1):
                x, y, w, h = self.geo.unit_rect(*rc)
                ux = x + (panel_dx if panel_ok and al_mode in ("panel_first", "dual", "panel_only") else 0.0)
                uy = y + (panel_dy if panel_ok and al_mode in ("panel_first", "dual", "panel_only") else 0.0)
                unit_mark_ok = False
                if use_unit_align:
                    uoff = bfs_unit_offsets.get(int(n))
                    if uoff and uoff.get("ok"):
                        ux = x + float(uoff["dx"])
                        uy = y + float(uoff["dy"])
                        unit_mark_ok = True
                    else:
                        ucomb = self.align_test_all("unit", urect=(ux, uy, w, h), draw=False)
                        if ucomb["ok"]:
                            ux += ucomb["dx"]
                            uy += ucomb["dy"]
                            unit_mark_ok = True
                tu = self.to_golden_res(safe_crop(self.img, ux + w / 2.0, uy + h / 2.0, w, h))
                dx, dy = (0.0, 0.0) if (panel_ok or unit_mark_ok) else align_shift(self.golden["unit"], tu)[:2]
                self._unit_align_cache[n] = (ux, uy, w, h, dx, dy)
                align_src = "雙重" if (panel_ok and unit_mark_ok) else ("大板" if panel_ok else ("小板" if unit_mark_ok else "相位"))

                if not active_comps:
                    comp_done += 1
                    cur_v = s2_start + int((s2_end - s2_start) * comp_done / total_steps)
                    self._set_compare_progress(cur_v, f"階段 2/4：第 {u_idx}/{total_units} 片（#{n}）完成（{cur_v // 10}%）", force_events=True)
                    continue

                for ref, cx, cy, sw, sh in active_comps:
                    has_ov = (n, ref) in self._unit_comp_overrides
                    ex_shift = self._unit_comp_overrides.get((n, ref), (0.0, 0.0))
                    rec = self._eval_single_component(
                        u_no=n, ux=ux, uy=uy, dx=dx, dy=dy,
                        ref=ref, cx=cx, cy=cy, sw=sw, sh=sh,
                        thr=thr, sx=sx, sy=sy, model_mode=model_mode,
                        align_src=align_src,
                        extra_shift_px=ex_shift,
                        lock_center=has_ov,
                    )
                    if rec is not None:
                        self.results.append(rec)
                    # 嚴格於「算完該顆元件之後」才推進進度條，絕不提前跳滿！
                    comp_done += 1
                    cur_v = s2_start + int((s2_end - s2_start) * comp_done / total_steps)
                    self._set_compare_progress(
                        cur_v,
                        f"階段 2/4：初檢算圖中 第 {u_idx}/{total_units} 片（#{n}）｜{comp_done}/{total_steps} 顆（{cur_v // 10}%）",
                    )
                # 每片算完強制刷新一次 UI，確保畫面流暢同步
                cur_v = s2_start + int((s2_end - s2_start) * comp_done / total_steps)
                self._set_compare_progress(
                    cur_v,
                    f"階段 2/4：已完成第 {u_idx}/{total_units} 片（#{n}）｜{comp_done}/{total_steps} 顆（{cur_v // 10}%）",
                    force_events=True,
                )

            # 階段 3：多光源二次檢（75% ~ 95%，逐顆更新進度條）
            rescued_cnt = 0
            ng_first_cnt = sum(1 for r in self.results if r["status"] == "NG")
            if want_auto_recheck and ng_first_cnt > 0:
                self._set_compare_progress(
                    750,
                    f"階段 3/4：多光源二次檢複檢中（待複檢 {ng_first_cnt} 顆）...",
                    force_events=True,
                )
                rescued_cnt = self.run_secondary_recheck(manual=False, pb_range=(750, 950))
            else:
                self._set_compare_progress(950, "階段 4/4：算圖完成，正在整理結果清單...", force_events=True)

            # 階段 4：繪製異常清單與大板紅叉地圖（95% ~ 99%），全部完成最後一刻才到 100%！
            ng_items = [r for r in self.results if r["status"] == "NG"]
            sec_tag = f"，多光源二次檢救回 {rescued_cnt} 顆" if (want_auto_recheck or rescued_cnt) else ""
            skip_tag = f"（跳過 {len(skip)} 片）" if skip else ""
            self._set_compare_progress(960, "階段 4/4：正在填入異常清單...", force_events=True)
            self.fill_results()
            self._set_compare_progress(980, "階段 4/4：正在繪製大板紅叉地圖...", force_events=True)
            self.draw_compare_board_map()
            self._set_compare_progress(990, "階段 4/4：正在載入首筆復判小圖...", force_events=True)
            if self.tb_res.rowCount() > 0:
                self.tb_res.selectRow(0)
                self.show_result(0, 0)
            if ng_items:
                refs_str = ", ".join(
                    f"第{r['unit']}片:{r['ref']}({r.get('ng_reason') or ('%.2f' % r['score'])})"
                    for r in ng_items[:12]
                )
                if len(ng_items) > 12:
                    refs_str += f" 等共 {len(ng_items)} 顆"
                self.record_audit("比對異常", f"共 {len(ng_items)} 顆真異常", refs_str)

            summary = f"比對 {len(self.numbering) - len(skip)} 片{skip_tag} {len(self.results)} 顆｜真異常 {len(ng_items)} 顆{sec_tag}｜耗時 {time.time() - t0:.1f} 秒"
            self._set_compare_progress(1000, summary, force_events=True)
            self.notify("warn" if ng_items else "ok", summary)
        finally:
            self._compare_running = False
            if hasattr(self, "btn_run_compare"):
                self.btn_run_compare.setEnabled(True)
            if hasattr(self, "btn_run_recheck"):
                self.btn_run_recheck.setEnabled(True)

    def _on_cmp_skip_edited(self, text):
        if hasattr(self, "ed_skip") and self.ed_skip.text() != text:
            self.ed_skip.blockSignals(True)
            self.ed_skip.setText(text)
            self.ed_skip.blockSignals(False)

    def _on_recipe_skip_edited(self, text):
        if hasattr(self, "ed_cmp_skip") and self.ed_cmp_skip.text() != text:
            self.ed_cmp_skip.blockSignals(True)
            self.ed_cmp_skip.setText(text)
            self.ed_cmp_skip.blockSignals(False)

    def set_skip_units(self, unit_list):
        txt = ",".join(str(int(x)) for x in sorted(set(unit_list)))
        self.recipe["panel"]["skip_units"] = [int(x) for x in sorted(set(unit_list))]
        for ed in (getattr(self, "ed_cmp_skip", None), getattr(self, "ed_skip", None)):
            if ed is not None:
                ed.blockSignals(True)
                ed.setText(txt)
                ed.blockSignals(False)
        if self.results:
            self.draw_compare_board_map()
        self.notify("info", f"已設定不比對 Board (Unit)：{txt}" if txt else "已清空不比對片號（全部 Board 皆比對）")

    def open_skip_unit_selector(self):
        self.ui_to_recipe()
        p = self.recipe["panel"]
        rows = int(p["rows"])
        bcols = normalize_block_cols(p["cols"], p["blocks"], p.get("block_cols"))
        cols = sum(bcols)
        numbering = unit_numbering(
            rows, cols, len(bcols), p["start_corner"],
            p["col_first"], p["serpentine"], p["mirror"], p["block_continuous"],
            block_cols=bcols,
        )
        cur_skip = [int(x) for x in re.findall(r"\d+", self.ed_cmp_skip.text())]
        self.skip_win.open_selector(rows, cols, numbering, cur_skip, block_cols=bcols)

    def draw_compare_board_map(self, keep_view=False):
        """於「① 大板異常總覽（紅叉地圖）」整板大圖上以超小紅叉 × 標記錯誤元件、超小綠叉標記已覆判 OK、灰虛線標記不比 Board。"""
        if not hasattr(self, "cmp_board_view") or self.img is None:
            return
        if self.cmp_board_view.pix_item is None:
            self.cmp_board_view.set_image(np2pix(self.img))
        self.cmp_board_view.clear_overlay(keep_measure=False)

        skip = set(int(x) for x in re.findall(r"\d+", self.ed_cmp_skip.text())) if hasattr(self, "ed_cmp_skip") else set()
        if self.geo is not None and self.numbering:
            for rc, u_no in self.numbering.items():
                if u_no in skip:
                    ux, uy, uw, uh = self.geo.unit_rect(*rc)
                    self.cmp_board_view.add_rect(ux, uy, uw, uh, "#80868b", 2.0, f"#{u_no} 不比", 10, dashed=True)

        ng_active = [r for r in self.results if r["status"] == "NG" and not r["override"].startswith("OK")]
        ov_ok = [r for r in self.results if r["override"].startswith("OK")]
        show_lbl = (len(ng_active) <= 30)
        for r in ov_ok:
            self.cmp_board_view.add_x_mark(r["gx"], r["gy"], size=2.3, color="#137333", width=1.3)
        for r in ng_active:
            lbl = f"#{r['unit']}:{r['ref']}" if show_lbl else ""
            self.cmp_board_view.add_x_mark(r["gx"], r["gy"], size=2.8, color="#d93025", width=1.4, label=lbl, fontsize=8)

        # 若目前有定位中的單顆元件，同步保留其藍色定位框
        loc_idx = getattr(self, "_map_located_idx", -1)
        if 0 <= loc_idx < len(self.results):
            lr = self.results[loc_idx]
            sw, sh = lr.get("sx", lr["s"]), lr.get("sy", lr["s"])
            self.cmp_board_view.add_rect(
                lr["gx"] - sw / 2.0, lr["gy"] - sh / 2.0, sw, sh,
                "#1a73e8", 2.2, f"定位 #{lr['unit']}:{lr['ref']}", 10,
            )

        self.lb_map_legend.setText(
            f"✕ 真異常紅叉：{len(ng_active)} 顆（點擊紅叉直接復判／加代料）｜✕ 已覆判 OK：{len(ov_ok)} 顆｜⬜ 不比片數：{len(skip)} 片"
        )
        if hasattr(self, "cmp_tabs"):
            self.cmp_tabs.setTabText(0, f"① 大板異常總覽（紅叉 {len(ng_active)} 顆）")
            self.cmp_tabs.setTabText(1, f"② 異常復判（待復判 {len(ng_active)} 顆）")
        if not keep_view:
            self.cmp_board_view.fitInView(self.cmp_board_view.scene_.sceneRect(), Qt.KeepAspectRatio)
        self._refresh_map_single_panel()

    def _refresh_map_single_panel(self):
        if not hasattr(self, "w_map_single_adj"):
            return
        loc_idx = getattr(self, "_map_located_idx", -1)
        if not (0 <= loc_idx < len(self.results)):
            self.w_map_single_adj.setVisible(False)
            return
        r = self.results[loc_idx]
        reason = r.get("ng_reason") or (r["override"] or r["status"])
        self.lb_map_target.setText(
            f"單顆定位：#{r['unit']} : {r['ref']}｜分數 {r['score']:.3f}｜偏移 {r['off']:.1f}px｜狀態 {r['status']} {r['override']}（{reason}）"
        )
        self.w_map_single_adj.setVisible(True)

    def _select_result_index(self, res_idx):
        if not (0 <= res_idx < len(self.results)):
            return
        for row in range(self.tb_res.rowCount()):
            it = self.tb_res.item(row, 0)
            if it and it.data(Qt.UserRole) == res_idx:
                self.tb_res.selectRow(row)
                self.show_result(row, 0)
                return
        self.ck_only_ng.setChecked(False)
        for row in range(self.tb_res.rowCount()):
            it = self.tb_res.item(row, 0)
            if it and it.data(Qt.UserRole) == res_idx:
                self.tb_res.selectRow(row)
                self.show_result(row, 0)
                return

    def on_compare_map_clicked(self, x, y):
        """點擊大板地圖上的異常紅叉，自動跳至「② 異常復判」並顯示該元件小圖。"""
        if getattr(self, "_map_adj_mode", False):
            return
        if not self.results or self.img is None:
            return
        candidates = [
            (i, r) for i, r in enumerate(self.results)
            if r["status"] == "NG" or r["override"]
        ]
        if not candidates:
            return
        tol = max(35.0, max(self.img.shape[:2]) * 0.03)
        best_i, best_d = -1, tol
        for i, r in candidates:
            d = math.hypot(r["gx"] - x, r["gy"] - y)
            if d < best_d:
                best_d, best_i = d, i
        if best_i < 0:
            return
        self._map_located_idx = best_i
        self.cmp_tabs.setCurrentIndex(1)
        self._select_result_index(best_i)

    def locate_current_ng_on_map(self):
        it = self.tb_res.item(self.tb_res.currentRow(), 0)
        if not it or not hasattr(self, "cmp_board_view") or self.img is None:
            self.notify("warn", "請先於左側異常清單點選一顆元件")
            return
        idx = int(it.data(Qt.UserRole))
        if not (0 <= idx < len(self.results)):
            return
        self._map_located_idx = idx
        self._map_adj_mode = False
        if hasattr(self, "btn_map_drag_adj"):
            self.btn_map_drag_adj.blockSignals(True)
            self.btn_map_drag_adj.setChecked(False)
            self.btn_map_drag_adj.blockSignals(False)
        self.cmp_board_view.pick_mode = False
        self.cmp_board_view.setDragMode(QGraphicsView.ScrollHandDrag)
        self.cmp_board_view.hide_hud()

        r = self.results[idx]
        self.draw_compare_board_map(keep_view=True)
        sw, sh = r.get("sx", r["s"]), r.get("sy", r["s"])
        span = max(sw * 6.0, sh * 6.0, 260.0)
        self.cmp_tabs.setCurrentIndex(0)
        self.cmp_board_view.fitInView(QRectF(r["gx"] - span / 2.0, r["gy"] - span / 2.0, span, span), Qt.KeepAspectRatio)

    def _reeval_single_result_record(self, res_idx, extra_shift_px=(0.0, 0.0), use_direct_center=None, lock_center=False):
        """單顆定位微調後，以新中心即時重算該顆元件分數、偏移與特徵驗證並回寫 results[res_idx]。
        lock_center=True 時直接鎖定於使用者拖曳／微調的新中心，絕不被搜尋框拉回舊偏移位置。"""
        if not (0 <= res_idx < len(self.results)) or not self.golden or self.img is None:
            return None
        old_r = self.results[res_idx]
        u_no = old_r["unit"]
        ref = old_r["ref"]
        sx, sy = self.scale_xy()
        thr = self.sp_thr.value()
        model_mode = self.cb_vision_model.currentData() or "hybrid_aoi"

        cache = getattr(self, "_unit_align_cache", {}).get(u_no)
        if cache is not None:
            ux, uy, w, h, dx, dy = cache
        else:
            ur = self.unit_rect_by_no(u_no)
            if ur is None:
                return None
            ux, uy, w, h = ur
            dx, dy = 0.0, 0.0

        # 取最新的該位號金樣座標與尺寸（已包含最新 ref_offset_mm 與 crop_mm）
        comp_map = {c[0]: c for c in self.golden_comp_local()}
        if ref in comp_map:
            _, cx, cy, sw, sh = comp_map[ref]
        else:
            cx, cy, sw, sh = old_r["cx_local"], old_r["cy_local"], old_r["sw_gold"], old_r["sh_gold"]

        if use_direct_center is not None:
            base_gx = ux + (cx + dx) / sx
            base_gy = uy + (cy + dy) / sy
            ex = (float(use_direct_center[0]) - base_gx, float(use_direct_center[1]) - base_gy)
        else:
            ex = extra_shift_px

        new_r = self._eval_single_component(
            u_no=u_no, ux=ux, uy=uy, dx=dx, dy=dy,
            ref=ref, cx=cx, cy=cy, sw=sw, sh=sh,
            thr=thr, sx=sx, sy=sy, model_mode=model_mode,
            align_src=old_r.get("align_src", "相位"),
            extra_shift_px=ex,
            lock_center=lock_center,
        )
        if new_r is None:
            return None
        new_r["override"] = old_r.get("override", "")
        if new_r["status"] == "OK" and old_r["status"] == "NG":
            new_r["light_tag"] = "單顆微調通過"
        self.results[res_idx] = new_r
        return new_r

    def _apply_map_single_target(self, target_gx, target_gy, disp_dx=0.0, disp_dy=0.0):
        """於大板定位確認畫面將目標元件藍框直接移動並鎖定至 (target_gx, target_gy)，立即重算該位置的相似度與 PIN1。"""
        loc_idx = getattr(self, "_map_located_idx", -1)
        if not (0 <= loc_idx < len(self.results)) or not self.golden:
            self.notify("warn", "請先定位一顆元件後再進行單顆微調")
            return None
        r = self.results[loc_idx]
        u_no = r["unit"]
        ref = r["ref"]
        scope = self.cb_map_adj_scope.currentData() if hasattr(self, "cb_map_adj_scope") else "single"
        target_gx = float(target_gx)
        target_gy = float(target_gy)

        sx, sy = self.scale_xy()
        cache = getattr(self, "_unit_align_cache", {}).get(u_no)
        comp_map = {c[0]: c for c in self.golden_comp_local()}
        cx_cur = comp_map[ref][1] if ref in comp_map else r["cx_local"]
        cy_cur = comp_map[ref][2] if ref in comp_map else r["cy_local"]
        if cache is not None:
            ux, uy, _w, _h, dx, dy = cache
            nom_gx = ux + (cx_cur + dx) / sx
            nom_gy = uy + (cy_cur + dy) / sy
        else:
            nom_gx, nom_gy = float(r["gx"]), float(r["gy"])
        shift_from_nom = (target_gx - nom_gx, target_gy - nom_gy)

        if scope == "ref_all":
            # 回寫該位號基底偏移 ref_offset_mm，讓全板同位號皆受惠並可一鍵重算過篩
            g_px = max(float(self.golden.get("ppm_x", 10.0) or 10.0), 1e-6)
            g_py = max(float(self.golden.get("ppm_y", 10.0) or 10.0), 1e-6)
            d_mm_x = (shift_from_nom[0] * sx) / g_px
            d_mm_y = (shift_from_nom[1] * sy) / g_py
            off_map = self.recipe["coords"].setdefault("ref_offset_mm", {})
            old_ox, old_oy = off_map.get(ref, (0.0, 0.0))
            off_map[ref] = [round(float(old_ox) + d_mm_x, 4), round(float(old_oy) + d_mm_y, 4)]
            self._unit_comp_overrides.pop((u_no, ref), None)
            bdir = self.bd_dir(create=False)
            if bdir and os.path.isfile(os.path.join(bdir, "recipe.json")):
                self.ui_to_recipe()
                with open(os.path.join(bdir, "recipe.json"), "w", encoding="utf-8") as f:
                    json.dump(self.recipe, f, ensure_ascii=False, indent=1)
            updated = self._reeval_single_result_record(
                loc_idx, use_direct_center=(target_gx, target_gy), lock_center=True,
            )
            scope_note = f"同位號全板 {ref} 基底偏移"
        else:
            # 僅調整此顆 (unit, ref)，直接鎖定於使用者拖曳／微調的新位置（保留供後續反應差品／重算沿用）
            self._unit_override_ctx = (self.bd(), os.path.normpath(self.img_path) if self.img_path else "")
            self._unit_comp_overrides[(u_no, ref)] = shift_from_nom
            updated = self._reeval_single_result_record(
                loc_idx, use_direct_center=(target_gx, target_gy), lock_center=True,
            )
            scope_note = f"單顆 #{u_no}:{ref}"

        if updated is None:
            return None
        self.fill_results()
        self._select_result_index(loc_idx)
        self.draw_compare_board_map(keep_view=True)
        self.record_audit(
            "大板單顆微調",
            f"第{u_no}片 / {ref}",
            f"{scope_note} 移至 ({target_gx:.1f}, {target_gy:.1f})［Δ=({disp_dx:+.1f}, {disp_dy:+.1f})px］→ 新分 {updated['score']:.3f}｜判定 {updated['status']}",
        )
        self.notify(
            "ok" if updated["status"] == "OK" else "info",
            f"已移動{scope_note}（ΔX={disp_dx:+.1f}, ΔY={disp_dy:+.1f} px）→ 分數 {updated['score']:.3f}，偏移 {updated['off']:.1f}px，判定 {updated['status']}",
        )
        if scope == "ref_all":
            self._offer_refilter_prompt(f"調整 {ref} 全板定位偏移")
        return updated

    def nudge_map_located_comp(self, dx_sign, dy_sign):
        loc_idx = getattr(self, "_map_located_idx", -1)
        if not (0 <= loc_idx < len(self.results)):
            self.notify("warn", "請先定位一顆元件後再微調")
            return None
        r = self.results[loc_idx]
        step = float(self.sp_map_step_px.value()) if hasattr(self, "sp_map_step_px") else 2.0
        ddx = float(dx_sign) * step
        ddy = float(dy_sign) * step
        return self._apply_map_single_target(float(r["gx"]) + ddx, float(r["gy"]) + ddy, disp_dx=ddx, disp_dy=ddy)

    def toggle_map_single_adjust(self, checked=None):
        loc_idx = getattr(self, "_map_located_idx", -1)
        if not (0 <= loc_idx < len(self.results)):
            self._map_adj_mode = False
            if hasattr(self, "btn_map_drag_adj"):
                self.btn_map_drag_adj.setChecked(False)
            self.notify("warn", "請先點選一顆元件定位於大板地圖")
            return
        enable = bool(self.btn_map_drag_adj.isChecked()) if checked is None else bool(checked)
        self._map_adj_mode = enable
        if enable:
            r = self.results[loc_idx]
            self.cmp_board_view.start_pick(target="map_single")
            self.cmp_board_view.show_hud(
                f"單顆調整模式：按住左鍵直接拖曳框出 #{r['unit']}:{r['ref']} 的正確位置後放開即可定位（右鍵取消）",
                "#1a73e8",
            )
            self.notify("info", f"請按住左鍵直接拖曳框出 #{r['unit']}:{r['ref']} 的正確位置後放開")
        else:
            self._cancel_map_single_adjust()

    def _cancel_map_single_adjust(self):
        self._map_adj_mode = False
        if hasattr(self, "btn_map_drag_adj"):
            self.btn_map_drag_adj.blockSignals(True)
            self.btn_map_drag_adj.setChecked(False)
            self.btn_map_drag_adj.blockSignals(False)
        self.cmp_board_view.pick_mode = False
        self.cmp_board_view.setDragMode(QGraphicsView.ScrollHandDrag)
        self.cmp_board_view.hide_hud()

    def on_compare_map_box_picked(self, x0, y0, x1, y1):
        if not getattr(self, "_map_adj_mode", False):
            return
        self._map_adj_mode = False
        if hasattr(self, "btn_map_drag_adj"):
            self.btn_map_drag_adj.blockSignals(True)
            self.btn_map_drag_adj.setChecked(False)
            self.btn_map_drag_adj.blockSignals(False)
        self.cmp_board_view.pick_mode = False
        self.cmp_board_view.setDragMode(QGraphicsView.ScrollHandDrag)
        self.cmp_board_view.hide_hud()

        loc_idx = getattr(self, "_map_located_idx", -1)
        if not (0 <= loc_idx < len(self.results)):
            return
        r = self.results[loc_idx]
        ncx = (float(x0) + float(x1)) / 2.0
        ncy = (float(y0) + float(y1)) / 2.0
        self._apply_map_single_target(ncx, ncy, disp_dx=ncx - float(r["gx"]), disp_dy=ncy - float(r["gy"]))

    def map_located_open_alt_win(self):
        loc_idx = getattr(self, "_map_located_idx", -1)
        if 0 <= loc_idx < len(self.results):
            self._select_result_index(loc_idx)
            self.review_open_alt_window()

    def map_located_override_ok(self):
        loc_idx = getattr(self, "_map_located_idx", -1)
        if 0 <= loc_idx < len(self.results):
            self._select_result_index(loc_idx)
            self.override("OK")
            self.draw_compare_board_map(keep_view=True)

    def _step_result(self, delta):
        n = self.tb_res.rowCount()
        if n <= 0:
            return
        cur = self.tb_res.currentRow()
        step = -1 if int(delta) < 0 else 1

        # 優先於「未復判差品 (NG)」之間直接跳躍（略過所有 OK / OK(二次檢) / OK(人判) / OK(已學)）
        ng_rows = []
        for row in range(n):
            it = self.tb_res.item(row, 0)
            if it is None:
                continue
            ridx = it.data(Qt.UserRole)
            if 0 <= ridx < len(self.results):
                rr = self.results[ridx]
                if rr["status"] == "NG" and not rr["override"].startswith("OK"):
                    ng_rows.append(row)

        if ng_rows:
            if cur < 0:
                nxt = ng_rows[0] if step > 0 else ng_rows[-1]
            elif step > 0:
                nxt = next((r for r in ng_rows if r > cur), ng_rows[0])
            else:
                nxt = next((r for r in reversed(ng_rows) if r < cur), ng_rows[-1])
        else:
            nxt = 0 if cur < 0 else (cur + step) % n

        self.tb_res.selectRow(nxt)
        it_nxt = self.tb_res.item(nxt, 0)
        if it_nxt is not None:
            self.tb_res.scrollToItem(it_nxt)
        self.show_result(nxt, 0)

    def _remaining_ng_count(self):
        return sum(1 for r in self.results if r["status"] == "NG" and not r["override"].startswith("OK"))

    def _select_next_unreviewed_ng(self, after_res_idx=None):
        """自動跳轉至下一顆尚未復判的 NG 元件；若已全部復判完回傳 False。"""
        n = self.tb_res.rowCount()
        if n <= 0:
            return False
        start_row = 0
        if after_res_idx is not None:
            for row in range(n):
                it = self.tb_res.item(row, 0)
                if it is not None and it.data(Qt.UserRole) == after_res_idx:
                    start_row = (row + 1) % n
                    break
        else:
            cur = self.tb_res.currentRow()
            if cur >= 0:
                start_row = (cur + 1) % n
        for step in range(n):
            row = (start_row + step) % n
            it = self.tb_res.item(row, 0)
            if it is None:
                continue
            r = self.results[it.data(Qt.UserRole)]
            if r["status"] == "NG" and not r["override"].startswith("OK"):
                self.tb_res.selectRow(row)
                self.show_result(row, 0)
                return True
        return False

    def _update_review_action_buttons(self):
        """同步大 PASS 按鈕、右側「反應差品」按鈕與「匯出 NAS」的狀態與樣式。"""
        has_res = bool(self.results)
        rem_ng = self._remaining_ng_count() if has_res else 0

        if hasattr(self, "btn_rev_pass"):
            if not has_res:
                self.btn_rev_pass.setText("PASS")
                self.btn_rev_pass.setStyleSheet(
                    "QPushButton { background:#e8f5e9; color:#5f6368; border:1px solid #c8e6c9;"
                    " border-radius:8px; font-size:20px; font-weight:800; }"
                )
            elif rem_ng > 0:
                self.btn_rev_pass.setText(f"PASS\n（剩 {rem_ng} 顆）")
                self.btn_rev_pass.setStyleSheet(
                    "QPushButton { background:#188038; color:#ffffff; border:1px solid #137333;"
                    " border-radius:8px; font-size:20px; font-weight:800; }"
                    "QPushButton:hover { background:#137333; }"
                    "QPushButton:pressed { background:#0d652d; }"
                )
            else:
                self.btn_rev_pass.setText("PASS ＆ 輸出結果\n（全部已復判完成）")
                self.btn_rev_pass.setStyleSheet(
                    "QPushButton { background:#1a73e8; color:#ffffff; border:1px solid #1557b0;"
                    " border-radius:8px; font-size:17px; font-weight:800; }"
                    "QPushButton:hover { background:#1557b0; }"
                    "QPushButton:pressed { background:#174ea6; }"
                )

        if hasattr(self, "btn_rev_refilter"):
            if not has_res or rem_ng <= 0:
                self._refilter_pending = False
                self.btn_rev_refilter.setText("反應差品")
                self.btn_rev_refilter.setEnabled(False)
                self.btn_rev_refilter.setStyleSheet(
                    "QPushButton { background:#f1f3f4; color:#9aa0a6; border:1px solid #dadce0;"
                    " border-radius:6px; font-weight:700; }"
                )
            elif getattr(self, "_refilter_pending", False):
                self.btn_rev_refilter.setText(f"反應差品（剩 {rem_ng} 顆）")
                self.btn_rev_refilter.setEnabled(True)
                self.btn_rev_refilter.setToolTip(
                    f"已套用［{getattr(self, '_refilter_reason', '修改')}］，點擊立即對剩餘 {rem_ng} 顆差品重算過篩"
                )
                self.btn_rev_refilter.setStyleSheet(
                    "QPushButton { background:#1a73e8; color:#ffffff; border:1px solid #1557b0;"
                    " border-radius:6px; font-weight:800; font-size:13px; }"
                    "QPushButton:hover { background:#1557b0; }"
                )
            else:
                self.btn_rev_refilter.setText(f"反應差品（剩 {rem_ng} 顆）")
                self.btn_rev_refilter.setEnabled(True)
                self.btn_rev_refilter.setToolTip("將最新替代料、橘框或品名規格套用到剩餘差品並重新過篩")
                self.btn_rev_refilter.setStyleSheet(
                    "QPushButton { background:#e8f0fe; color:#174ea6; border:1px solid #8ab4f8;"
                    " border-radius:6px; font-weight:700; }"
                    "QPushButton:hover { background:#d2e3fc; }"
                )

        if hasattr(self, "btn_export_results"):
            can_export = has_res and rem_ng == 0
            self.btn_export_results.setEnabled(can_export)
            if not has_res:
                self.btn_export_results.setToolTip("請先執行整板比對")
            elif rem_ng > 0:
                self.btn_export_results.setToolTip(f"尚有 {rem_ng} 顆異常尚未復判完成，全部復判完成後才可輸出結果")
            else:
                self.btn_export_results.setToolTip("所有異常已復判完成，點擊即可輸出比對結果至 NAS")

    def on_review_pass_clicked(self):
        """大 PASS 按鈕：尚有未復判異常時覆判目前顆為 OK 並自動跳下一顆；全部復判完成後再按即直接輸出結果。"""
        if not self.results:
            self.notify("warn", "尚無比對結果")
            return False
        rem_ng = self._remaining_ng_count()
        if rem_ng <= 0:
            return self.export_results()

        it = self.tb_res.item(self.tb_res.currentRow(), 0)
        cur_idx = it.data(Qt.UserRole) if it is not None else None
        r = self.results[cur_idx] if cur_idx is not None else None
        if r is None or not (r["status"] == "NG" and not r["override"].startswith("OK")):
            if not self._select_next_unreviewed_ng():
                return self.export_results()
            it = self.tb_res.item(self.tb_res.currentRow(), 0)
            cur_idx = it.data(Qt.UserRole) if it is not None else None
            r = self.results[cur_idx] if cur_idx is not None else None
        if r is None:
            return False

        r["override"] = "OK"
        self.record_audit("覆判OK", f"第{r['unit']}片 / {r['ref']}", f"PASS 覆判 OK（原分 {r['score']:.3f}）")
        self.fill_results()
        self.draw_compare_board_map(keep_view=(self.cmp_tabs.currentIndex() == 0))
        if not self._select_next_unreviewed_ng(after_res_idx=cur_idx):
            self.show_result(self.tb_res.currentRow(), 0)
            self.notify("ok", "所有異常已全部復判完成！再按一次 PASS 即可直接輸出結果")
        else:
            self.notify("ok", f"第 {r['unit']} 片 {r['ref']} 已 PASS，已自動跳至下一顆異常")
        self._update_review_action_buttons()
        return True

    def review_add_alt_auto(self):
        """加替代料：自動帶入既有位號品名並隱藏後綴／指紋，寫入替代料後覆判 OK、亮起「反應差品」並自動跳下一顆。"""
        if not self.results or self.img is None or not self.golden:
            self.notify("warn", "尚無可加入替代料的比對結果")
            return False
        it = self.tb_res.item(self.tb_res.currentRow(), 0)
        cur_idx = it.data(Qt.UserRole) if it is not None else None
        r = self.results[cur_idx] if cur_idx is not None else None
        if r is None:
            if not self._select_next_unreviewed_ng():
                self.notify("warn", "請先在左側清單點選一顆元件")
                return False
            it = self.tb_res.item(self.tb_res.currentRow(), 0)
            cur_idx = it.data(Qt.UserRole) if it is not None else None
            r = self.results[cur_idx] if cur_idx is not None else None
        if r is None:
            return False

        base_name = self._ref_spec_text(r["ref"]) or r["ref"]
        sw, sh = r.get("sx", r["s"]), r.get("sy", r["s"])
        patch = self.to_golden_res(safe_crop(self.img, r["gx"], r["gy"], sw, sh))
        g = self.golden["refs"].get(r["ref"], [None])[0] if self.golden else None
        if g is not None and patch.shape[:2] != g.shape[:2]:
            patch = cv2.resize(patch, (g.shape[1], g.shape[0]), interpolation=cv2.INTER_AREA)
        if not self.add_alt(
            r["ref"], patch, base_name,
            f"{os.path.basename(self.img_path)} 第{r['unit']}片 復判",
            unit_no=r["unit"], auto_named=True,
        ):
            return False
        r["override"] = "OK(已學)"
        self.record_audit("覆判OK", f"第{r['unit']}片 / {r['ref']}", f"加替代料並覆判 OK（品名 {base_name}，原分 {r['score']:.3f}）")
        self.fill_results()
        self.draw_compare_board_map(keep_view=(self.cmp_tabs.currentIndex() == 0))
        self._offer_refilter_prompt(f"加替代料 {base_name}（{r['ref']}）")
        self._select_next_unreviewed_ng(after_res_idx=cur_idx)
        self._update_review_action_buttons()
        return True

    def review_open_alt_window(self):
        """開啟元件編輯／加影像浮動視窗（檢視與移除主料下方代料小圖、設定品名規格、微調橘框／PIN1）。"""
        r = self.cur_result()
        if not r or self.img is None or not self.golden:
            self.notify("warn", "請先在左側異常清單點選一顆元件")
            return
        it = self.tb_res.item(self.tb_res.currentRow(), 0)
        cur_idx = it.data(Qt.UserRole) if it is not None else None
        sw, sh = r.get("sx", r["s"]), r.get("sy", r["s"])
        ctx_w, ctx_h = max(sw * 2.4, sw + 40.0), max(sh * 2.4, sh + 40.0)
        ctx_img = self.to_golden_res(safe_crop(self.img, r["gx"], r["gy"], ctx_w, ctx_h))
        g_px, g_py = self.golden["ppm_x"], self.golden["ppm_y"]
        c_cfg = self.recipe["coords"]
        r_row = next((row for row in c_cfg.get("rows", []) if row.get("ref") == r["ref"]), {})
        rot_deg = float(r_row.get("rot", 0.0) or 0.0)
        cur_w_mm, cur_h_mm = crop_size_xy_mm(r["ref"], self.recipe["crop_mm"], rot_deg=rot_deg, board_rot90=bool(c_cfg.get("rot90", False)))
        ch, cw = ctx_img.shape[:2]
        ow_px, oh_px = cur_w_mm * g_px, cur_h_mm * g_py
        ox0 = max(1, int(round(cw / 2.0 - ow_px / 2.0)))
        oy0 = max(1, int(round(ch / 2.0 - oh_px / 2.0)))
        ox1 = min(cw - 1, int(round(cw / 2.0 + ow_px / 2.0)))
        oy1 = min(ch - 1, int(round(ch / 2.0 + oh_px / 2.0)))

        def _after_added(part_no):
            r["override"] = "OK(已學)"
            self.ed_ov_partno.setText(part_no)
            self.record_audit("覆判OK", f"第{r['unit']}片 / {r['ref']}", f"復判加入代料並覆判 OK（品名 {part_no}，原分 {r['score']:.3f}）")
            self.fill_results()
            self.draw_compare_board_map(keep_view=(self.cmp_tabs.currentIndex() == 0))
            self._offer_refilter_prompt(f"加入代料 {part_no}（{r['ref']}）")
            self._select_next_unreviewed_ng(after_res_idx=cur_idx)
            self._update_review_action_buttons()

        sx, sy = self.scale_xy()
        u_no = r["unit"]
        cache = getattr(self, "_unit_align_cache", {}).get(u_no)
        comp_map = {c[0]: c for c in self.golden_comp_local()}
        cx_cur = comp_map[r["ref"]][1] if r["ref"] in comp_map else r["cx_local"]
        cy_cur = comp_map[r["ref"]][2] if r["ref"] in comp_map else r["cy_local"]
        if cache is not None:
            ux, uy, _w, _h, dx, dy = cache
            nom_gx = ux + (cx_cur + dx) / sx
            nom_gy = uy + (cy_cur + dy) / sy
        else:
            nom_gx, nom_gy = float(r["gx"]), float(r["gy"])
        ctx_base_offset_mm = (
            (float(r["gx"]) - nom_gx) * sx / max(float(g_px), 1e-6),
            (float(r["gy"]) - nom_gy) * sy / max(float(g_py), 1e-6),
        )

        default_part = self.ed_ov_partno.text().strip() or self._ref_spec_text(r["ref"]) or r["ref"]
        self.crop_win.open_for_alt(
            r["ref"], ctx_img,
            part_no=default_part,
            src_label=f"{os.path.basename(self.img_path)} 第{r['unit']}片 復判",
            unit_no=r["unit"],
            orange_rect=(ox0, oy0, max(ox0 + 2, ox1), max(oy0 + 2, oy1)),
            cur_w_mm=cur_w_mm, cur_h_mm=cur_h_mm,
            ppm_x=g_px, ppm_y=g_py,
            search_mm=self._ref_search_mm(r["ref"]),
            on_alt_added=_after_added,
            rot_deg=rot_deg,
            ctx_base_offset_mm=ctx_base_offset_mm,
        )

    def _apply_spec_rule_for_ref(self, ref, max_off, feat_min):
        """將「偏移上限(px)」與「特徵分數規格」綁定存至指定位號的品名（SMD Spec），同步更新資訊欄並亮起「反應差品」。"""
        if not ref:
            return False
        spec_key = self._ref_spec_text(ref) or ref
        self._set_spec_rule(spec_key, float(max_off), float(feat_min))
        off_txt = f"≤{float(max_off):.1f}px" if float(max_off) > 0 else "不限"
        feat_txt = f"≥{float(feat_min):.2f}" if float(feat_min) > 0 else "依預設"
        self.record_audit("品名規格設定", spec_key, f"偏移上限 {off_txt}｜特徵分數規格 {feat_txt}")
        self.notify("ok", f"已將規格綁定至品名「{spec_key}」：偏移 {off_txt}、特徵分數 {feat_txt}")
        if self.tb_res.currentRow() >= 0:
            self.show_result(self.tb_res.currentRow(), 0)
        if self.results:
            self._offer_refilter_prompt(f"更新品名「{spec_key}」規格（偏移 {off_txt}／特徵 {feat_txt}）")
        return True

    def apply_spec_rules_from_review(self):
        """相容入口：將品名規格套用至目前選取元件。"""
        r = self.cur_result()
        if not r:
            self.notify("warn", "請先在左側異常清單選取一顆元件")
            return
        self._apply_spec_rule_for_ref(r["ref"], float(self.sp_spec_max_off.value()), float(self.sp_spec_feat_min.value()))

    def _offer_refilter_prompt(self, reason_text):
        """復判區任一修改完成後亮起 PASS 右側的「反應差品」藍色按鈕，提醒操作者可隨時對剩餘差品重算過篩。"""
        if not self.results:
            return
        rem_ng = self._remaining_ng_count()
        self._refilter_pending = (rem_ng > 0)
        self._refilter_reason = reason_text if rem_ng > 0 else ""
        self._update_review_action_buttons()

    def refilter_ng_results(self):
        """僅針對目前剩餘未覆判的差品（NG）以最新代料／橘框／品名偏移與特徵分數規格重新算圖過篩，進度條嚴格同步零脫離。"""
        if not self.results or not self.golden or not self.ensure_geo():
            self.notify("warn", "尚無可重算過篩的比對結果")
            return (0, 0)
        if getattr(self, "_compare_running", False):
            return (0, 0)
        ng_indices = [
            i for i, r in enumerate(self.results)
            if r["status"] == "NG" and not r["override"].startswith("OK")
        ]
        if not ng_indices:
            self._refilter_pending = False
            self._update_review_action_buttons()
            self.notify("info", "目前沒有剩餘未覆判的差品需要重算過篩")
            return (0, 0)

        self._compare_running = True
        self._refilter_pending = False
        if hasattr(self, "btn_run_compare"):
            self.btn_run_compare.setEnabled(False)
        if hasattr(self, "btn_run_recheck"):
            self.btn_run_recheck.setEnabled(False)
        if hasattr(self, "btn_rev_refilter"):
            self.btn_rev_refilter.setEnabled(False)

        t0 = time.time()
        passed_cnt = 0
        try:
            self._pb_last_flush = 0.0
            self.ui_to_recipe()
            thr = self.sp_thr.value()
            sx, sy = self.scale_xy()
            model_mode = self.cb_vision_model.currentData() or "hybrid_aoi"
            want_recheck = bool(self.ck_multi_light.isChecked())
            p1_end = 750 if want_recheck else 950
            comp_map = {c[0]: c for c in self.golden_comp_local()}

            self._set_compare_progress(0, f"差品重算過篩中：共 {len(ng_indices)} 顆待過篩...", force_events=True)
            total_n = max(1, len(ng_indices))
            still_ng_recs = []
            for idx_k, res_i in enumerate(ng_indices, start=1):
                old_r = self.results[res_i]
                u_no = old_r["unit"]
                ref = old_r["ref"]
                cache = getattr(self, "_unit_align_cache", {}).get(u_no)
                if cache is not None:
                    ux, uy, w, h, dx, dy = cache
                else:
                    ur = self.unit_rect_by_no(u_no)
                    if ur is None:
                        continue
                    ux, uy, w, h = ur
                    dx, dy = 0.0, 0.0
                if ref in comp_map:
                    _, cx, cy, sw, sh = comp_map[ref]
                else:
                    cx, cy, sw, sh = old_r["cx_local"], old_r["cy_local"], old_r["sw_gold"], old_r["sh_gold"]
                has_ov = (u_no, ref) in self._unit_comp_overrides
                ex_shift = self._unit_comp_overrides.get((u_no, ref), (0.0, 0.0))
                new_r = self._eval_single_component(
                    u_no=u_no, ux=ux, uy=uy, dx=dx, dy=dy,
                    ref=ref, cx=cx, cy=cy, sw=sw, sh=sh,
                    thr=thr, sx=sx, sy=sy, model_mode=model_mode,
                    align_src=old_r.get("align_src", "相位"),
                    extra_shift_px=ex_shift,
                    lock_center=has_ov,
                )
                if new_r is not None:
                    if new_r["status"] == "OK":
                        new_r["status"] = "OK(過篩)"
                        new_r["light_tag"] = "過篩通過"
                        passed_cnt += 1
                    else:
                        still_ng_recs.append(new_r)
                    self.results[res_i] = new_r

                cur_v = int(p1_end * idx_k / total_n)
                self._set_compare_progress(cur_v, f"差品重算過篩中：{idx_k}/{len(ng_indices)} 顆（已過篩通過 {passed_cnt} 顆，{cur_v // 10}%）")

            if want_recheck and still_ng_recs:
                rescued_sec = self.run_secondary_recheck(manual=False, pb_range=(750, 950))
                passed_cnt += rescued_sec

            rem_ng = sum(1 for r in self.results if r["status"] == "NG" and not r["override"].startswith("OK"))
            self._set_compare_progress(965, "過篩算圖完成，正在更新異常清單...", force_events=True)
            self.fill_results()
            self._set_compare_progress(985, "正在更新大板紅叉地圖...", force_events=True)
            self.draw_compare_board_map(keep_view=(self.cmp_tabs.currentIndex() == 0))
            if self.tb_res.rowCount() > 0:
                self.show_result(self.tb_res.currentRow(), 0)
            msg = f"差品重算過篩完成（{time.time() - t0:.1f}s）：複算 {len(ng_indices)} 顆 → 過篩通過 {passed_cnt} 顆，剩餘真異常 {rem_ng} 顆"
            self._set_compare_progress(1000, msg, force_events=True)
            self.record_audit("差品重算過篩", f"過篩通過 {passed_cnt} 顆", f"複算 {len(ng_indices)} 顆，剩餘真異常 {rem_ng} 顆")
            self.notify("ok" if rem_ng == 0 else "info", msg)
            return (passed_cnt, rem_ng)
        finally:
            self._compare_running = False
            if hasattr(self, "btn_run_compare"):
                self.btn_run_compare.setEnabled(True)
            if hasattr(self, "btn_run_recheck"):
                self.btn_run_recheck.setEnabled(True)
            self._update_review_action_buttons()

    def run_secondary_recheck(self, manual=True, pb_range=None):
        """針對目前初檢判定為 NG（且尚未人工覆判）的元件執行多光源二次檢，嚴格遵守品名偏移 px 與特徵分數規格，每顆算完後即時推進進度條。"""
        if not self.results or not self.golden or not self.ensure_geo():
            if manual:
                self.notify("warn", "請先執行整板初檢後再進行多光源二次檢")
            return 0
        targets = [r for r in self.results if r["status"] == "NG" and not r["override"]]
        if not targets:
            if manual:
                self.notify("info", "目前沒有待複檢的 NG 元件")
            return 0

        sec_thr = self.sp_sec_thr.value()
        search_mm = self.sp_search.value()
        search_px_x, search_px_y = search_mm * self.golden["ppm_x"], search_mm * self.golden["ppm_y"]
        sx, sy = self.scale_xy()
        model_mode = self.cb_vision_model.currentData() or "hybrid_aoi"
        enable_spec = self.ck_spectral_recheck.isChecked()

        if not self.sec_light_images and not enable_spec:
            if manual:
                self.notify("warn", "請至少勾選「多光譜(CLAHE/R/G/B)」或加入至少 1 張副光源實拍大圖")
            return 0

        if manual:
            if getattr(self, "_compare_running", False):
                return 0
            self._compare_running = True
            if hasattr(self, "btn_run_compare"):
                self.btn_run_compare.setEnabled(False)
            if hasattr(self, "btn_run_recheck"):
                self.btn_run_recheck.setEnabled(False)

        p_start, p_end = pb_range if pb_range is not None else ((0, 950) if manual else (750, 950))
        total_targets = max(1, len(targets))
        re_done = 0
        rescued_items = []
        try:
            if manual:
                self._pb_last_flush = 0.0
                self._set_compare_progress(p_start, f"多光源二次檢準備中（待複檢 {len(targets)} 顆）...", force_events=True)

            by_unit = {}
            for rec in targets:
                by_unit.setdefault(rec["unit"], []).append(rec)

            for u_no, u_recs in sorted(by_unit.items()):
                cache = getattr(self, "_unit_align_cache", {}).get(u_no)
                if cache is not None:
                    ux, uy, w, h, dx, dy = cache
                else:
                    ur = self.unit_rect_by_no(u_no)
                    if ur is None:
                        re_done += len(u_recs)
                        continue
                    ux, uy, w, h = ur
                    tu_tmp = self.to_golden_res(safe_crop(self.img, ux + w / 2.0, uy + h / 2.0, w, h))
                    dx, dy = align_shift(self.golden["unit"], tu_tmp)[:2]

                # 預留外擴邊界（同時涵蓋人工單顆調整位移），避免靠邊或已移位元件在二次檢時被 Unit 邊界裁切
                max_ex_x = max([0.0] + [abs(self._unit_comp_overrides.get((u_no, rc_i["ref"]), (0.0, 0.0))[0]) for rc_i in u_recs])
                max_ex_y = max([0.0] + [abs(self._unit_comp_overrides.get((u_no, rc_i["ref"]), (0.0, 0.0))[1]) for rc_i in u_recs])
                pad_x = max(32.0, 2.0 * max(search_px_x / max(sx, 1e-3), w * 0.04)) + max_ex_x
                pad_y = max(32.0, 2.0 * max(search_px_y / max(sy, 1e-3), h * 0.04)) + max_ex_y
                primary_tu = self.to_golden_res(safe_crop(self.img, ux + w / 2.0, uy + h / 2.0, w + 2.0 * pad_x, h + 2.0 * pad_y))
                pad_gx = (primary_tu.shape[1] - w * sx) / 2.0
                pad_gy = (primary_tu.shape[0] - h * sy) / 2.0

                # 準備所有實拍副光源在同一 Unit 的對位小圖（同步帶外擴邊界）
                sec_unit_tuples = []
                for s_entry in self.sec_light_images:
                    s_im = s_entry["img"]
                    s_tu_tight = self.to_golden_res(safe_crop(s_im, ux + w / 2.0, uy + h / 2.0, w, h))
                    sdx, sdy = align_shift(self.golden["unit"], s_tu_tight)[:2]
                    s_tu_pad = self.to_golden_res(safe_crop(s_im, ux + w / 2.0, uy + h / 2.0, w + 2.0 * pad_x, h + 2.0 * pad_y))
                    sec_unit_tuples.append((s_entry["label"], s_tu_pad, sdx, sdy))

                for rec in u_recs:
                    ref = rec["ref"]
                    refs = self.golden["refs"].get(ref, [])
                    _, max_off_px, spec_feat_min = self._get_spec_rule(ref)
                    _, body_ch, pin1_ch = self._get_spec_channels(ref)
                    raw_ref_feats = self.golden.get("ref_feats", {}).get(ref, [])
                    ref_feats = [self._effective_features_for_ref(fl, spec_feat_min) for fl in raw_ref_feats]
                    feats = self._effective_features_for_ref(self.golden.get("features", {}).get(ref, []), spec_feat_min)
                    has_ov = (u_no, ref) in self._unit_comp_overrides
                    ex_dx, ex_dy = self._unit_comp_overrides.get((u_no, ref), (0.0, 0.0))
                    cx = rec["cx_local"] + dx + ex_dx * sx
                    cy = rec["cy_local"] + dy + ex_dy * sy
                    sw, sh = rec["sw_gold"], rec["sh_gold"]
                    sec_tuples_adj = [(lbl, stu, sdx - dx, sdy - dy) for lbl, stu, sdx, sdy in sec_unit_tuples]
                    r_smm = self._ref_search_mm(ref)
                    r_spx_x = 0.0 if has_ov else (r_smm * self.golden["ppm_x"])
                    r_spx_y = 0.0 if has_ov else (r_smm * self.golden["ppm_y"])
                    re_res = multi_light_recheck_component(
                        refs=refs, feats=feats, primary_tu=primary_tu, sec_unit_tuples=sec_tuples_adj,
                        cx=cx + pad_gx, cy=cy + pad_gy, sw=sw, sh=sh,
                        search_px_x=r_spx_x, search_px_y=r_spx_y, sec_thr=sec_thr,
                        enable_spectral=enable_spec, model_mode=model_mode, onnx_path=self.onnx_model_path,
                        ref_feats=ref_feats, body_channel=body_ch, pin1_channel=pin1_ch,
                    )
                    rec["sec_score"] = round(re_res["best_score"], 3) if re_res["best_score"] >= 0 else None
                    rec["recheck_note"] = re_res["note"]
                    eff_ox = 0.0 if has_ov else re_res.get("ox", 0.0)
                    eff_oy = 0.0 if has_ov else re_res.get("oy", 0.0)
                    sec_off_px = round(math.hypot(eff_ox, eff_oy), 1)
                    off_pass = (max_off_px <= 0.0) or (sec_off_px <= max_off_px)
                    if re_res["rescued"] and off_pass:
                        rec["status"] = "OK(二次檢)"
                        rec["light_tag"] = re_res["light_tag"]
                        rec["score"] = round(re_res["best_score"], 3)
                        rec["off"] = sec_off_px
                        rec["off_ok"] = True
                        rec["feat_ok"] = True
                        rec["ng_reasons"] = []
                        rec["ng_reason"] = ""
                        if feats or any(ref_feats):
                            rec["feat_note"] = "特徵OK(二次檢光源同步驗證通過)"
                        rec["gx"] = ux + (cx + eff_ox) / sx
                        rec["gy"] = uy + (cy + eff_oy) / sy
                        rescued_items.append(rec)
                    else:
                        rec["light_tag"] = "二次檢未過"
                        if re_res["rescued"] and not off_pass:
                            rs = list(rec.get("ng_reasons") or [])
                            off_msg = f"偏移超標({sec_off_px:.1f}>{max_off_px:.1f}px)"
                            if not any("偏移超標" in x for x in rs):
                                rs.append(off_msg)
                            rec["ng_reasons"] = rs
                            rec["ng_reason"] = "；".join(rs)

                    # 嚴格於每顆二次檢算完後才推進進度條
                    re_done += 1
                    cur_v = p_start + int((p_end - p_start) * re_done / total_targets)
                    stage_prefix = "多光源二次檢中" if manual else "階段 3/4：多光源二次檢中"
                    self._set_compare_progress(
                        cur_v,
                        f"{stage_prefix} {re_done}/{len(targets)} 顆（第 {u_no} 片 {ref}，{cur_v // 10}%）",
                    )

            self._set_compare_progress(p_end, f"多光源二次檢算圖完成（{len(targets)} 顆）...", force_events=True)

            if rescued_items:
                detail = ", ".join(f"第{r['unit']}片:{r['ref']}({r['light_tag']}={r['score']:.2f})" for r in rescued_items[:10])
                if len(rescued_items) > 10:
                    detail += f" 等共 {len(rescued_items)} 顆"
                self.record_audit("多光源二次檢", f"救回 {len(rescued_items)} 顆假性NG", detail)

            if manual:
                rem_ng = sum(1 for r in self.results if r["status"] == "NG")
                msg = f"多光源二次檢完成：複檢 {len(targets)} 顆 → 救回 {len(rescued_items)} 顆，剩餘真異常 {rem_ng} 顆"
                self._set_compare_progress(965, "正在更新異常清單...", force_events=True)
                self.fill_results()
                self._set_compare_progress(985, "正在更新大板紅叉地圖...", force_events=True)
                self.draw_compare_board_map()
                self._set_compare_progress(1000, msg, force_events=True)
                self.notify("ok" if rem_ng == 0 else "info", msg)
            return len(rescued_items)
        finally:
            if manual:
                self._compare_running = False
                if hasattr(self, "btn_run_compare"):
                    self.btn_run_compare.setEnabled(True)
                if hasattr(self, "btn_run_recheck"):
                    self.btn_run_recheck.setEnabled(True)

    def fill_results(self):
        cur_row = self.tb_res.currentRow()
        only = self.ck_only_ng.isChecked()
        # 勾選「只列差品 (NG)」時隱藏所有自動通過項（OK / OK(二次檢) / OK(過篩)），僅留待復判 NG 與已覆判項
        vis = [
            (i, r) for i, r in enumerate(self.results)
            if not (only and r["status"] != "NG" and not r["override"])
        ]
        self.tb_res.setUpdatesEnabled(False)
        try:
            self.tb_res.setRowCount(len(vis))
            for row, (i, r) in enumerate(vis):
                reason_txt = r.get("ng_reason") or ("—" if r["status"] != "NG" else "影像異常")
                col6 = r["override"] or r.get("light_tag", "")
                vals = [str(r["unit"]), r["ref"], "%.3f" % r["score"], "%.1f" % r["off"], r["status"], reason_txt, col6]
                for c, v in enumerate(vals):
                    it = QTableWidgetItem(v)
                    it.setData(Qt.UserRole, i)
                    if c == 4:
                        if v == "NG":
                            it.setForeground(QBrush(QColor("#c5221f")))
                        elif v in ("OK(二次檢)", "OK(過篩)"):
                            it.setForeground(QBrush(QColor("#1a73e8")))
                        else:
                            it.setForeground(QBrush(QColor("#137333")))
                    elif c == 5 and r["status"] == "NG":
                        it.setForeground(QBrush(QColor("#c5221f")))
                        f_r = it.font()
                        f_r.setBold(True)
                        it.setFont(f_r)
                    elif c == 6 and (v.startswith("OK") or "通過" in v):
                        it.setForeground(QBrush(QColor("#137333")))
                    self.tb_res.setItem(row, c, it)
        finally:
            self.tb_res.setUpdatesEnabled(True)
        ng_rem = self._remaining_ng_count()
        if hasattr(self, "lb_ng_cnt"):
            self.lb_ng_cnt.setText(f"異常元件清單（待復判 {ng_rem} 顆／列示 {self.tb_res.rowCount()} 筆）")
        if self.tb_res.rowCount() > 0:
            target_r = min(max(0, cur_row), self.tb_res.rowCount() - 1) if cur_row >= 0 else 0
            self.tb_res.selectRow(target_r)
        self._update_review_action_buttons()

    def cur_result(self):
        it = self.tb_res.item(self.tb_res.currentRow(), 0)
        return self.results[it.data(Qt.UserRole)] if it else None

    def show_result(self, _row, _col):
        r = self.cur_result()
        if not r or self.img is None:
            return
        sw, sh = r.get("sx", r["s"]), r.get("sy", r["s"])
        src_img = self.img
        if r.get("light_tag", "").startswith("副光源:"):
            lbl = r["light_tag"].split(":", 1)[1]
            for s_entry in self.sec_light_images:
                if s_entry["label"] == lbl:
                    src_img = s_entry["img"]
                    break
        refs = self.golden["refs"].get(r["ref"], []) if self.golden else []
        g_im = None
        if refs:
            bidx = r.get("best_idx", 0)
            g_im = refs[bidx] if (0 <= bidx < len(refs)) else refs[0]

        # 兩側小圖嚴格 1:1 同倍率同解析度對照（修正舊版實測圖硬乘 1.6x 造成實機視覺縮小且長寬比偏移的問題）
        has_scale = bool(self.golden and self.geo is not None and self.geo.ppm_x > 0 and self.geo.ppm_y > 0)
        sx, sy = self.scale_xy() if has_scale else (1.0, 1.0)
        if g_im is not None and g_im.size > 0:
            crop_w = float(g_im.shape[1]) / max(sx, 1e-6)
            crop_h = float(g_im.shape[0]) / max(sy, 1e-6)
        else:
            crop_w, crop_h = float(sw), float(sh)
        tgt_raw = safe_crop(src_img, r["gx"], r["gy"], crop_w, crop_h)
        tgt = self.to_golden_res(tgt_raw) if has_scale else tgt_raw
        if g_im is not None and g_im.size > 0 and tgt.shape[:2] != g_im.shape[:2]:
            tgt = cv2.resize(tgt, (g_im.shape[1], g_im.shape[0]), interpolation=cv2.INTER_AREA)

        thumb_lim = max(120, min(self.lb_gold.width(), self.lb_gold.height()) - 6)
        self.lb_tgt.setPixmap(np2pix(tgt).scaled(thumb_lim, thumb_lim, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        if g_im is not None and g_im.size > 0:
            self.lb_gold.setPixmap(np2pix(g_im).scaled(thumb_lim, thumb_lim, Qt.KeepAspectRatio, Qt.SmoothTransformation))

        # 醒目顯示「來自於哪個異常」
        if hasattr(self, "lb_ng_reason"):
            ng_reason = r.get("ng_reason") or ""
            if r["status"] == "NG" and not r["override"].startswith("OK"):
                self.lb_ng_reason.setStyleSheet(
                    "background:#fce8e6; border:1px solid #f28b82; border-radius:6px;"
                    "padding:6px 10px; font-weight:700; font-size:13px; color:#c5221f;"
                )
                self.lb_ng_reason.setText(f"⚠ 異常來源：{ng_reason or '影像相似度低於門檻'}")
            else:
                ok_tag = r["override"] or r.get("light_tag") or r["status"]
                self.lb_ng_reason.setStyleSheet(
                    "background:#e6f4ea; border:1px solid #81c995; border-radius:6px;"
                    "padding:6px 10px; font-weight:700; font-size:13px; color:#137333;"
                )
                self.lb_ng_reason.setText(f"✓ 狀態正常：{ok_tag}" + (f"（原異常：{ng_reason}）" if ng_reason else ""))

        # 靜默同步編輯視窗內的品名規格數值（主復判頁僅於上方資訊欄唯讀呈現結果）
        spec_key, max_off_px, spec_feat_min = self._get_spec_rule(r["ref"])
        if hasattr(self, "crop_win"):
            self.crop_win._sync_spec_rule_widgets(r["ref"])

        bdown = r.get("breakdown") or {}
        bd_str = "｜".join(f"{k}:{v:.2f}" for k, v in bdown.items()) if bdown else ""
        bd_line = f"\n模態分數：{bd_str}" if bd_str else ""
        re_line = f"\n{r['recheck_note']}" if r.get("recheck_note") else ""
        feat_line = f"\n{r['feat_note']}" if r.get("feat_note") else ""
        off_lim_txt = f"≤ {max_off_px:.1f} px" if max_off_px > 0 else "不限"
        feat_lim_txt = f"≥ {spec_feat_min:.2f}" if spec_feat_min > 0 else "依預設"
        alt_cnt = max(0, len(refs) - 1)
        p_sc = r.get("primary_score", r["score"])
        self.lb_cmpinfo.setText(
            f"第 {r['unit']} 片｜位號 {r['ref']}｜品名 {spec_key}（已登錄代料 {alt_cnt} 張）\n"
            f"初檢：{p_sc:.3f}（門檻 {self.sp_thr.value():.2f}）｜最終：{r['score']:.3f}｜判定：{r['status']} {r['override']}\n"
            f"偏移：{r['off']:.1f} px（規格 {off_lim_txt}）｜特徵規格：{feat_lim_txt}｜對位：{r.get('align_src', '相位')}"
            f"{bd_line}{re_line}{feat_line}"
        )

    def override(self, key):
        r = self.cur_result()
        if not r:
            self.notify("warn", "請先點選比對表格中的一筆結果")
            return
        added_alt = False
        part_no = ""
        if key == "OK+REF":
            explicit_part = self.ed_ov_partno.text().strip() or self.ed_partno.text().strip()
            part_no = explicit_part or self._ref_spec_text(r["ref"]) or r["ref"]
            sw, sh = r.get("sx", r["s"]), r.get("sy", r["s"])
            patch = self.to_golden_res(safe_crop(self.img, r["gx"], r["gy"], sw, sh))
            g = self.golden["refs"].get(r["ref"], [None])[0] if self.golden else None
            if g is not None and patch.shape[:2] != g.shape[:2]:
                patch = cv2.resize(patch, (g.shape[1], g.shape[0]), interpolation=cv2.INTER_AREA)
            if not self.add_alt(
                r["ref"], patch, part_no,
                f"{os.path.basename(self.img_path)} 第{r['unit']}片 覆判",
                unit_no=r["unit"], auto_named=(not bool(explicit_part)),
            ):
                return
            r["override"] = "OK(已學)"
            added_alt = True
            self.record_audit("覆判OK", f"第{r['unit']}片 / {r['ref']}", f"覆判 OK 並加入代料（品名 {part_no}，原分 {r['score']:.3f}）")
        else:
            r["override"] = key
            self.record_audit("覆判OK" if key == "OK" else "覆判NG", f"第{r['unit']}片 / {r['ref']}", f"人工覆判 {key}（原分 {r['score']:.3f}）")
            self.notify("ok", f"第 {r['unit']} 片 {r['ref']} 已覆判為 {key}")
        self.fill_results()
        self.draw_compare_board_map(keep_view=(self.cmp_tabs.currentIndex() == 0))
        if added_alt:
            self._offer_refilter_prompt(f"加入代料 {part_no}（{r['ref']}）")

    def export_results(self):
        if not self.results:
            self.notify("warn", "尚無比對結果可匯出")
            return False
        rem_ng = self._remaining_ng_count()
        if rem_ng > 0:
            self.notify("warn", f"尚有 {rem_ng} 顆異常尚未復判完成，請全部復判完成後再輸出結果")
            if hasattr(self, "cmp_tabs"):
                self.cmp_tabs.setCurrentIndex(1)
            self._select_next_unreviewed_ng()
            self._update_review_action_buttons()
            return False
        d = self.results_dir(create=True)
        if not d:
            self.notify("warn", "請先指定公用槽與程式名稱")
            return False
        base = time.strftime("%Y%m%d_%H%M%S") + "_" + os.path.splitext(os.path.basename(self.img_path))[0]
        with open(os.path.join(d, base + ".json"), "w", encoding="utf-8") as f:
            json.dump({
                "bd": self.bd(), "machine": self.ed_machine.text().strip(),
                "vision_model": self.cb_vision_model.currentData(),
                "image": self.img_path,
                "secondary_lights": [x["path"] for x in self.sec_light_images],
                "results": self.results,
            }, f, ensure_ascii=False, indent=1)
        with open(os.path.join(d, base + ".csv"), "w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(["Unit", "REFDES", "SpecKey", "PrimaryScore", "FinalScore", "Offset_px", "Status", "NGReason", "Override", "LightSource", "AlignSource", "FeatureCheck", "RecheckNote"])
            for r in self.results:
                w.writerow([
                    r["unit"], r["ref"], r.get("spec_key", ""), r.get("primary_score", r["score"]), r["score"], r["off"],
                    r["status"], r.get("ng_reason", ""), r["override"], r.get("light_tag", ""),
                    r.get("align_src", ""), r.get("feat_note", ""), r.get("recheck_note", ""),
                ])
        self.record_audit("匯出結果", self.bd(), f"輸出 {len(self.results)} 筆比對結果至 {base}.csv / .json")
        self.notify("ok", "結果已匯出：" + os.path.join(d, base + ".*"))
        return True

    # ---------- NG 切圖 ----------
    def pick_ng(self):
        p, _ = QFileDialog.getOpenFileName(self, "NG 清單", "", "清單 (*.csv *.txt *.xlsx)")
        if p:
            self.ed_ng.set_path_silently(p)
            self.load_ng(p)

    def load_ng(self, path):
        path = normalize_file_path(path)
        if not path:
            return
        try:
            lines = read_tabular_lines(path)
        except Exception as e:
            self.notify("error", f"NG 清單讀取失敗：{e}")
            return
        if not lines:
            return
        self.ng_headers, self.ng_rows = lines[0], lines[1:]
        H = [norm_header(h) for h in self.ng_headers]
        find = lambda keys: next((i for i, h in enumerate(H) if any(k in h for k in keys)), 0)
        for cb in (self.cb_ng_unit, self.cb_ng_comp, self.cb_ng_bar):
            cb.clear()
            cb.addItems(self.ng_headers)
        self.cb_ng_unit.setCurrentIndex(find(["BOARDNO", "BOARDID", "UNITNO", "UNIT", "BOARD", "板序", "片"]))
        self.cb_ng_comp.setCurrentIndex(find(["COMPNAME", "COMPONENT", "REFDES", "DESIGNATOR", "REF", "位號", "元件"]))
        self.cb_ng_bar.setCurrentIndex(find(["條號", "BARCODE", "PANELID", "SERIAL", "LOT"]))
        self.lb_nginfo.setText(f"NG 清單 {len(self.ng_rows)} 列，{len(self.ng_headers)} 欄")
        self.auto_map()

    def _map_add(self, k, v):
        r = self.tb_map.rowCount()
        self.tb_map.insertRow(r)
        self.tb_map.setItem(r, 0, QTableWidgetItem(k))
        self.tb_map.setItem(r, 1, QTableWidgetItem(v))

    def _map_delete_selected(self):
        if self.tb_map.currentRow() >= 0:
            self.tb_map.removeRow(self.tb_map.currentRow())

    def map_dict(self):
        return {
            self.tb_map.item(r, 0).text().strip(): (self.tb_map.item(r, 1).text().strip() if self.tb_map.item(r, 1) else "")
            for r in range(self.tb_map.rowCount()) if self.tb_map.item(r, 0) and self.tb_map.item(r, 0).text().strip()
        }

    def auto_map(self):
        if not self.ng_rows:
            return
        ci = self.cb_ng_comp.currentIndex()
        names = sorted({r[ci].strip() for r in self.ng_rows if 0 <= ci < len(r) and r[ci].strip()})
        existing = self.map_dict()
        nref = {norm_header(r["ref"]): r["ref"] for r in self.recipe["coords"]["rows"]}
        for n in names:
            if n not in existing:
                guess = nref.get(norm_header(n), "") or nref.get(norm_header(re.sub(r"[_\-\.](\w{1,3})$", "", n)), "")
                self._map_add(n, guess)

    def map_to_recipe(self, quiet=False):
        self.recipe["compmap"] = self.map_dict()
        if not quiet:
            self.notify("ok", f"對照表已存入 recipe（{len(self.recipe['compmap'])} 筆）")

    def map_export(self):
        p, _ = QFileDialog.getSaveFileName(self, "另存對照表", "compmap.csv", "CSV (*.csv)")
        if p:
            with open(p, "w", encoding="utf-8-sig", newline="") as f:
                w = csv.writer(f)
                w.writerow(["Compname", "REFDES"])
                w.writerows(self.map_dict().items())

    def map_import(self):
        p, _ = QFileDialog.getOpenFileName(self, "匯入對照表", "", "CSV (*.csv *.txt)")
        if p:
            existing = self.map_dict()
            for cells in [split_line(l) for l in read_text_any(p).splitlines()][1:]:
                if len(cells) >= 2 and cells[0].strip() and cells[0].strip() not in existing:
                    self._map_add(cells[0].strip(), cells[1].strip())

    def ng_crop(self):
        if not self.ensure_geo() or not self.ng_rows or not self.recipe["coords"]["rows"]:
            return
        d = self.results_dir(create=True)
        if not d:
            return
        m, ui, ci = self.map_dict(), self.cb_ng_unit.currentIndex(), self.cb_ng_comp.currentIndex()
        tiles = []
        for row in self.ng_rows:
            if max(ui, ci) >= len(row):
                continue
            try:
                n = int(float(row[ui]))
            except Exception:
                continue
            refs = [x.strip() for x in m.get(row[ci].strip(), "").split(",") if x.strip()]
            urect = self.unit_rect_by_no(n)
            if not refs or urect is None:
                continue
            plist = {ref: (cx, cy, sw, sh) for ref, cx, cy, sw, sh in self.comp_px_list(urect)}
            for ref in refs:
                if ref not in plist:
                    continue
                cx, cy, sw, sh = plist[ref]
                tile = cv2.resize(safe_crop(self.img, cx, cy, sw * 1.6, sh * 1.6), (160, 160), interpolation=cv2.INTER_AREA)
                cv2.putText(tile, f"{n} {ref}", (3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
                g = self.golden["refs"].get(ref, [None])[0] if self.golden else None
                if g is not None:
                    gt = cv2.resize(g, (160, 160), interpolation=cv2.INTER_AREA)
                    tile = np.hstack([gt, tile])
                tiles.append(tile)
        if not tiles:
            self.notify("warn", "沒有切到任何位置")
            return
        w = max(t.shape[1] for t in tiles)
        tiles = [cv2.copyMakeBorder(t, 0, 0, 0, w - t.shape[1], cv2.BORDER_CONSTANT) for t in tiles]
        per = 6
        rows_img = [np.hstack(tiles[i:i + per] + [np.zeros_like(tiles[0])] * max(0, per - len(tiles[i:i + per]))) for i in range(0, len(tiles), per)]
        fn = os.path.join(d, time.strftime("%Y%m%d_%H%M%S") + "_nglist_sheet.png")
        imwrite_any(fn, np.vstack(rows_img))
        self.notify("ok", f"NG 清單切圖完成：{len(tiles)} 張 → {fn}")


def main():
    app = QApplication(sys.argv)
    apply_google_light_theme(app)
    w = Main()
    w.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
