"""
Shopee Candy (Đập Kẹo) Auto-Player v5 - Auto-Grid + Special Candies + Self-Learning
-----------------------------------------------------------------------------------
Nâng cấp v5:
1) TỰ ĐỘNG ĐO LƯỚI BÀN CỜ (Auto-Grid):
   - Tự phát hiện khung bàn cờ và số hàng x số cột (5x5..9x9, kể cả 8x7 như Cấp 9!) mỗi khi
     bắt đầu hoặc chuyển màn mới, không còn bị lệch ô khi màn chơi đổi kích thước.
2) TỰ HỌC TỪ LỖI SAI (Self-Learning Memory - `candy_memory.json`):
   - Kiểm chứng kết quả sau mỗi nước đánh bằng độ chênh ảnh ROI (`board_diff`).
   - Nếu 1 nước đánh thật (không phải misplay 5%) làm bàn cờ KHÔNG ĐỔI:
       * Học tức thì: đưa nước (act, p1, p2) vào blacklist của trạng thái bàn cờ hiện tại ->
         tuyệt đối không lặp lại nước sai đó, chuyển ngay sang nước tốt kế tiếp.
       * Tự hiệu chuẩn lại lưới nếu sai 2 nước liên tiếp.
       * Học dài hạn vào `candy_memory.json`: ghi nhớ mẫu HSV của các ô nhận nhầm kẹo đặc biệt
         (`false_specials`) để các lần sau tự động bỏ qua, không chạm hụt lặp lại.
3) ĐẦY ĐỦ KẸO ĐẶC BIỆT & COMBO + NỀN BĂNG 4 GÓC + AUTO-NEXT + DELAY + MISPLAY 5%.
"""

import argparse
import json
import random
import re
import subprocess
import sys
import time
import unicodedata
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import cv2
import numpy as np

_OCR_ENGINE = None


def _get_ocr_engine():
    global _OCR_ENGINE
    if _OCR_ENGINE is None:
        try:
            from rapidocr_onnxruntime import RapidOCR
            _OCR_ENGINE = RapidOCR()
        except Exception:
            _OCR_ENGINE = False
    return _OCR_ENGINE if _OCR_ENGINE is not False else None


def verify_button_ocr(img_bgr: np.ndarray, cy: int) -> Tuple[bool, str]:
    """Xác minh chữ trên nút cam bằng RapidOCR offline (0 token) để khóa cứng chống tiêu Xu/Kim cương."""
    ocr = _get_ocr_engine()
    if ocr is None:
        return True, ""
    h, w = img_bgr.shape[:2]
    crop = img_bgr[max(0, cy - 48):min(h, cy + 48), int(w * 0.16):int(w * 0.84)]
    if crop.size == 0:
        return True, ""
    try:
        res, _ = ocr(crop)
        if not res:
            return True, ""
        raw_text = " ".join(str(item[1]) for item in res if len(item) >= 2)
        norm = unicodedata.normalize("NFD", raw_text.lower())
        norm = "".join(ch for ch in norm if unicodedata.category(ch) != "Mn").replace("đ", "d")
        banned = ("xu", "mua", "them luot", "kim cuong", "nap", "doi thuong", "quang cao", "xem ", "thuong them", "video", "ads")
        if any(b in norm for b in banned):
            print(f"[OCR-BLOCK] Chặn nút nguy hiểm: '{raw_text}'", flush=True)
            return False, raw_text
        allowed = ("choi", "tiep", "cap do", "bat dau", "thu lai", "nhan", "ok", "bo cuoc")
        if any(a in norm for a in allowed):
            return True, raw_text
        # Nếu OCR đọc được chữ rõ ràng nhưng không nằm trong danh sách an toàn -> chặn để tránh bấm nhầm
        if len(norm.strip()) >= 3:
            print(f"[OCR-SKIP] Chữ nút lạ không nằm trong allowlist: '{raw_text}'", flush=True)
            return False, raw_text
        return True, raw_text
    except Exception:
        return True, ""

MEMORY_PATH = Path(__file__).with_name("candy_memory.json")
ALERT_PATH = Path(__file__).with_name("bot_alert.json")
ALERT_SCREEN_PATH = Path(__file__).with_name("alert_screen.png")
LOG_PATH = Path(__file__).with_name("bot_run.log")


def emit_javis_alert(
    reason: str,
    img_bgr: Optional[np.ndarray],
    roi: Tuple[int, int, int, int],
    rows: int,
    cols: int,
    consecutive_fails: int,
    levels_cleared: int,
    move_idx: int,
) -> None:
    """Ghi cờ báo động bot_alert.json + chụp alert_screen.png để Javis Loop bay vào xử lý."""
    try:
        if img_bgr is not None and img_bgr.size > 0:
            cv2.imwrite(str(ALERT_SCREEN_PATH), img_bgr)
        log_tail: List[str] = []
        if LOG_PATH.exists():
            try:
                log_tail = LOG_PATH.read_text(encoding="utf-8", errors="ignore").splitlines()[-20:]
            except Exception:
                pass
        payload = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "reason": reason,
            "roi": list(roi),
            "grid": f"{rows}x{cols}",
            "consecutive_fails": consecutive_fails,
            "levels_cleared": levels_cleared,
            "move_idx": move_idx,
            "screenshot": str(ALERT_SCREEN_PATH),
            "log_tail": log_tail,
        }
        ALERT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[ALERT->JAVIS] Đã ghi {ALERT_PATH.name} (reason={reason})", flush=True)
    except Exception as exc:
        print(f"[ALERT-ERR] Không ghi được bot_alert.json: {exc}", flush=True)

EMPTY_CELL = -1
OBSTACLE_CELL = -2
SWAPPABLE_OBSTACLE = -3
SPECIAL_RAINBOW = 10
SPECIAL_PURPLE = 11

COLOR_NAMES = {
    0: ("RED", (40, 80, 250)),
    1: ("YELLOW", (20, 230, 255)),
    2: ("GREEN", (60, 225, 110)),
    3: ("CYAN", (245, 220, 75)),
    4: ("BLUE", (255, 135, 15)),
    5: ("PINK", (220, 125, 255)),
    SPECIAL_RAINBOW: ("RAINBOW", (255, 255, 255)),
    SPECIAL_PURPLE: ("SPECIAL", (230, 60, 180)),
}


class MistakeLearner:
    """Bộ nhớ ngắn hạn & dài hạn giúp bot học từ các nước đánh sai (0 token)."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.data: Dict = {
            "false_specials": [],  # danh sách [med_h, med_s, med_v] nhận nhầm kẹo đặc biệt / cầu vồng
            "verified_specials": {"rainbow": [], "purple": []},  # mẫu HSV kẹo đặc biệt đã nổ thật
            "total_learned": 0,
        }
        self.template_dir = self.path.parent / "special_templates"
        self.template_dir.mkdir(parents=True, exist_ok=True)
        self._load()
        # Blacklist ngắn hạn cho trạng thái bàn cờ hiện tại (xóa khi bàn cờ thay đổi)
        self.blocked_actions: Set[Tuple[str, Tuple[int, int], Tuple[int, int]]] = set()
        self.consecutive_fails: int = 0

    @staticmethod
    def _is_protected_purple_special(med_h: float, med_s: float, med_v: float) -> bool:
        # Kẹo đặc biệt tím thật (bom xoáy H~136, tên lửa H~141, cá tím H~142) luôn sáng rực (S>=90, V>=195).
        # Tuyệt đối không đưa vào false_specials dài hạn để tránh ngộ độc nhận diện khi chạm đúp hụt/đang rơi kẹo.
        return 128.0 <= med_h <= 148.0 and med_s >= 90.0 and med_v >= 195.0

    def _load(self) -> None:
        if self.path.exists():
            try:
                loaded = json.loads(self.path.read_text(encoding="utf-8-sig"))
                if isinstance(loaded, dict):
                    self.data.update(loaded)
                    cleaned = [
                        item for item in self.data.get("false_specials", [])
                        if not (len(item) == 3 and self._is_protected_purple_special(float(item[0]), float(item[1]), float(item[2])))
                    ]
                    if len(cleaned) != len(self.data.get("false_specials", [])):
                        self.data["false_specials"] = cleaned
                        self._save()
            except Exception:
                pass

    def _save(self) -> None:
        try:
            self.path.write_text(json.dumps(self.data, indent=2), encoding="utf-8")
        except Exception:
            pass

    def on_board_changed(self) -> None:
        self.blocked_actions.clear()
        self.consecutive_fails = 0

    def is_false_special(self, med_h: float, med_s: float, med_v: float) -> bool:
        if self._is_protected_purple_special(med_h, med_s, med_v):
            return False
        for fh, fs, fv in self.data.get("false_specials", []):
            if abs(med_h - fh) <= 6 and abs(med_s - fs) <= 22 and abs(med_v - fv) <= 25:
                return True
        return False

    def record_verified_special(
        self,
        kind: str,
        cell_hsv: Optional[Tuple[float, float, float]],
        patch_bgr: Optional[np.ndarray] = None,
    ) -> None:
        if cell_hsv is None or kind not in ("rainbow", "purple"):
            return
        mh, ms, mv = cell_hsv
        vs = self.data.setdefault("verified_specials", {"rainbow": [], "purple": []})
        lst = vs.setdefault(kind, [])
        for eh, es, ev in lst:
            if abs(mh - eh) <= 5 and abs(ms - es) <= 18 and abs(mv - ev) <= 20:
                return
        lst.append([round(mh, 1), round(ms, 1), round(mv, 1)])
        vs[kind] = lst[-20:]
        if patch_bgr is not None and patch_bgr.size > 0:
            try:
                thumb = cv2.resize(patch_bgr, (36, 36), interpolation=cv2.INTER_AREA)
                idx = len(list(self.template_dir.glob(f"{kind}_*.png"))) + 1
                if idx <= 12:
                    cv2.imwrite(str(self.template_dir / f"{kind}_{idx:02d}.png"), thumb)
            except Exception:
                pass
        self._save()

    def record_failed_action(
        self,
        action: Tuple[str, Tuple[int, int], Tuple[int, int]],
        cell_hsv: Optional[Tuple[float, float, float]] = None,
        is_special_move: bool = False,
    ) -> None:
        act, p1, p2 = action
        self.blocked_actions.add((act, p1, p2))
        if act == "swipe":
            self.blocked_actions.add((act, p2, p1))
        self.consecutive_fails += 1
        self.data["total_learned"] = int(self.data.get("total_learned", 0)) + 1

        if (act == "tap" or is_special_move) and cell_hsv is not None:
            mh, ms, mv = cell_hsv
            if not self._is_protected_purple_special(mh, ms, mv) and not self.is_false_special(mh, ms, mv):
                lst = self.data.setdefault("false_specials", [])
                lst.append([round(mh, 1), round(ms, 1), round(mv, 1)])
                # Giữ tối đa 40 mẫu gần nhất
                self.data["false_specials"] = lst[-40:]
        self._save()


def detect_adb_device(explicit_serial: Optional[str] = None) -> str:
    if explicit_serial:
        return explicit_serial
    out = subprocess.check_output(["adb", "devices"], text=True, stderr=subprocess.STDOUT, timeout=8)
    for line in out.splitlines()[1:]:
        parts = line.strip().split()
        if len(parts) >= 2 and parts[1] == "device":
            return parts[0]
    raise RuntimeError("Không tìm thấy thiết bị ADB nào đang ở trạng thái 'device'.")


def grab_screen(serial: str) -> np.ndarray:
    raw = subprocess.check_output(["adb", "-s", serial, "exec-out", "screencap", "-p"], timeout=8)
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError("Không giải mã được ảnh chụp màn hình từ ADB.")
    return img


def adb_swipe(serial: str, x1: int, y1: int, x2: int, y2: int, duration_ms: int) -> None:
    subprocess.run(
        [
            "adb", "-s", serial, "shell", "input", "swipe",
            str(x1), str(y1), str(x2), str(y2), str(duration_ms),
        ],
        check=True,
        timeout=8,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def adb_tap(serial: str, x: int, y: int) -> None:
    subprocess.run(
        ["adb", "-s", serial, "shell", "input", "tap", str(x), str(y)],
        check=True,
        timeout=8,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def adb_double_tap(serial: str, x: int, y: int) -> None:
    subprocess.run(
        ["adb", "-s", serial, "shell", f"input tap {x} {y}; input tap {x} {y}"],
        check=True,
        timeout=8,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def detect_boss_background(img_bgr: np.ndarray) -> Optional[np.ndarray]:
    """
    Phát hiện màn Boss nền tím đặc (vd: BGR ~ [203, 49, 118], HSV ~ [133, 193, 203]).
    Trả về vector BGR trung vị của nền tím nếu là màn Boss, ngược lại trả về None.
    """
    H, W = img_bgr.shape[:2]
    strip = img_bgr[int(H * 0.84):int(H * 0.87), int(W * 0.20):int(W * 0.80)]
    if strip.size == 0:
        return None
    flat = strip.reshape(-1, 3)
    med_bgr = np.median(flat, axis=0)
    chan_std = float(np.mean(np.std(flat, axis=0)))
    hsv_px = cv2.cvtColor(np.uint8([[med_bgr]]), cv2.COLOR_BGR2HSV)[0, 0]
    mh, ms, mv = int(hsv_px[0]), int(hsv_px[1]), int(hsv_px[2])
    if 122 <= mh <= 148 and ms >= 130 and 140 <= mv <= 235 and chan_std < 18.0:
        return med_bgr.astype(np.float32)
    return None


def auto_detect_grid(img_bgr: np.ndarray) -> Optional[Tuple[Tuple[int, int, int, int], int, int]]:
    """
    Tự động tìm khung bàn cờ (ROI) và kích thước (rows x cols) cho mọi màn Shopee Đập Kẹo.
    Hỗ trợ cả màn thường (trời xanh/cỏ xanh: 9x9, 8x9, 9x7, 8x7, 7x7...) và màn Boss nền tím.
    """
    H, W = img_bgr.shape[:2]
    boss_bg = detect_boss_background(img_bgr)

    if boss_bg is not None:
        # Màn Boss nền tím: bàn cờ nằm thấp hơn (y ~ 36%..85%), tách trực tiếp khỏi nền tím đồng nhất
        y_top = int(H * 0.36)
        y_bot = int(H * 0.85)
        sub = img_bgr[y_top:y_bot, :]
        diff = np.linalg.norm(sub.astype(np.float32) - boss_bg[None, None, :], axis=2)
        board_mask = (diff > 25.0).astype(np.uint8)
        board_mask = cv2.morphologyEx(board_mask, cv2.MORPH_OPEN, np.ones((11, 11), np.uint8))
        cnts, _ = cv2.findContours(board_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return None
        c = max(cnts, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(c)
        if w < W * 0.45 or h < H * 0.22:
            return None
        x1 = x + 11
        x2 = x + w - 11
        y1 = y_top + y + 11
        y2 = y_top + y + h - 11
        bw, bh = x2 - x1, y2 - y1
        if bw < 250 or bh < 250 or x1 < int(W * 0.01) or x2 > int(W * 0.99) or bw > int(W * 0.97):
            return None
    else:
        y_top = int(H * 0.21)
        y_bot = int(H * 0.70)
        sub = img_bgr[y_top:y_bot, :]
        sub_b = sub[:, :, 0].astype(np.int16)
        sub_g = sub[:, :, 1].astype(np.int16)
        sub_r = sub[:, :, 2].astype(np.int16)

        # Loại nền trời xanh (kể cả chân trời xanh nhạt), mây trắng & nền cỏ xanh/vàng xanh phía dưới
        is_sky = ((sub_b > 210) & (sub_r < 130)) | ((sub_b > 235) & (sub_g > 205) & (sub_b - sub_r > 18))
        is_grass = (sub_g > 155) & (sub_b < 120) & (sub_r < 215) & (sub_g > sub_r + 12)
        is_cloud = (sub_b > 240) & (sub_g > 240) & (sub_r > 238)
        board_mask = (~is_sky) & (~is_grass) & (~is_cloud)
        kernel = np.ones((15, 15), np.uint8)
        board_mask = cv2.morphologyEx(board_mask.astype(np.uint8), cv2.MORPH_OPEN, kernel)

        cnts, _ = cv2.findContours(board_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return None
        cnts_sorted = sorted(cnts, key=cv2.contourArea, reverse=True)
        c0 = cnts_sorted[0]
        a0 = cv2.contourArea(c0)
        x0_c, y0_c, w0_c, h0_c = cv2.boundingRect(c0)
        # Gộp các khối bàn cờ lớn bị thanh băng/dải xanh ngang cắt rời (vd Cấp 29)
        merged_cnts = [c0]
        for c in cnts_sorted[1:]:
            ac = cv2.contourArea(c)
            if ac < max(10000.0, 0.08 * a0):
                continue
            cx, cy, cw_c, ch_c = cv2.boundingRect(c)
            if cx < x0_c + w0_c and cx + cw_c > x0_c:
                merged_cnts.append(c)
        x, y, w, h = cv2.boundingRect(np.vstack(merged_cnts))
        if w < W * 0.45 or h < H * 0.22:
            return None

        # Lọc bỏ phần cỏ/cành nhô sát mép trái/phải (cột có chiều cao < 35% h)
        col_heights = board_mask[y:y + h, x:x + w].sum(axis=0)
        valid_cols = np.where(col_heights >= h * 0.35)[0]
        if len(valid_cols) > 100:
            x_inner_left = x + int(valid_cols[0])
            x_inner_right = x + int(valid_cols[-1])
        else:
            x_inner_left = x
            x_inner_right = x + w
        inner_w = x_inner_right - x_inner_left

        # Lọc bỏ phần mây trắng sát mép trên / viền bo tròn đáy, nhưng vẫn mở rộng khi có hàng đỉnh hình tháp (1/9 ô ở Cấp 29) hoặc hàng đáy hình phễu (3/9 ô ở Cấp 23)
        row_widths = board_mask[y:y + h, x_inner_left:x_inner_right].sum(axis=1)
        valid_rows = np.where(row_widths >= inner_w * 0.48)[0]
        if len(valid_rows) > 100:
            y_inner_top = y_top + y + int(valid_rows[0])
            y_inner_bot = y_top + y + int(valid_rows[-1])
            valid_rows_narrow = np.where(row_widths >= inner_w * 0.10)[0]
            if len(valid_rows_narrow) > 100:
                narrow_top = y_top + y + int(valid_rows_narrow[0])
                narrow_bot = y_top + y + int(valid_rows_narrow[-1])
                if y_inner_top - narrow_top >= 45:
                    y_inner_top = narrow_top
                if narrow_bot - y_inner_bot >= 45:
                    y_inner_bot = narrow_bot
        else:
            y_inner_top = y_top + y
            y_inner_bot = y_top + y + h

        x1 = x_inner_left + 6
        x2 = x_inner_right - 6
        y1 = y_inner_top + 6
        y2 = y_inner_bot - 6
        bw, bh = x2 - x1, y2 - y1
        # Chặn lỗi Auto-Grid giãn sát mép màn hình (thường do popup che), vẫn cho phép bàn cờ 9 cột rộng ~95%
        if bw < 250 or bh < 250 or x1 < int(W * 0.015) or x2 > int(W * 0.985) or bw > int(W * 0.97):
            return None

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    roi_gray = gray[y1:y2, x1:x2].astype(np.float32)
    gx = np.abs(cv2.Sobel(roi_gray, cv2.CV_32F, 1, 0, ksize=3)).mean(axis=0)
    gy = np.abs(cv2.Sobel(roi_gray, cv2.CV_32F, 0, 1, ksize=3)).mean(axis=1)

    best = None
    for cols in range(5, 10):
        cw = bw / cols
        xs = [int(round(k * cw)) for k in range(1, cols)]
        sx = float(np.mean([gx[max(0, p - 2):min(len(gx), p + 3)].max() for p in xs]))
        for rows in range(5, 10):
            ch = bh / rows
            ratio = cw / ch
            if not (0.90 <= ratio <= 1.10):
                continue
            ys = [int(round(k * ch)) for k in range(1, rows)]
            sy = float(np.mean([gy[max(0, p - 2):min(len(gy), p + 3)].max() for p in ys]))
            score = (sx + sy) - abs(1.0 - ratio) * 90.0
            if best is None or score > best[0]:
                best = (score, (x1, y1, bw, bh), rows, cols)

    if best is None:
        return None
    _, roi, rows, cols = best
    return roi, rows, cols


def classify_patch(
    patch_hsv: np.ndarray, learner: Optional[MistakeLearner] = None
) -> Tuple[int, Optional[Tuple[float, float, float]]]:
    total_px = patch_hsv.shape[0] * patch_hsv.shape[1]
    if total_px == 0:
        return EMPTY_CELL, None

    # Phát hiện chướng ngại nâu đặc (bánh xoáy sô-cô-la >= 45%) vs thanh khóa nâu chéo (12%..45%)
    brown_mask = (
        (patch_hsv[:, :, 0] >= 6)
        & (patch_hsv[:, :, 0] <= 24)
        & (patch_hsv[:, :, 1] >= 100)
        & (patch_hsv[:, :, 2] >= 45)
        & (patch_hsv[:, :, 2] <= 155)
    )
    brown_ratio = float(np.count_nonzero(brown_mask)) / total_px
    if brown_ratio >= 0.45:
        return OBSTACLE_CELL, None
    is_locked_brown = brown_ratio >= 0.12

    sat_mask = (patch_hsv[:, :, 1] >= 80) & (patch_hsv[:, :, 2] >= 80)
    if is_locked_brown:
        sat_mask = sat_mask & (~brown_mask)
    high_sat_ratio = float(np.count_nonzero(sat_mask)) / total_px

    if high_sat_ratio < 0.20:
        med_v = float(np.median(patch_hsv[:, :, 2]))
        if med_v >= 145:
            return OBSTACLE_CELL, None
        return EMPTY_CELL, None

    valid = patch_hsv[sat_mask]
    hs = valid[:, 0]
    med_h = float(np.median(hs))
    med_s = float(np.median(valid[:, 1]))
    med_v = float(np.median(valid[:, 2]))
    sig = (med_h, med_s, med_v)

    # 1) Kẹo Cầu Vồng (chỉ tính pixel màu sáng rực V>=165, S>=110 để không nhầm kẹo khóa thanh nâu)
    bright_mask = (patch_hsv[:, :, 1] >= 110) & (patch_hsv[:, :, 2] >= 165) & (~brown_mask)
    if not is_locked_brown and np.count_nonzero(bright_mask) >= int(total_px * 0.25):
        hs_b = patch_hsv[:, :, 0][bright_mask]
        buckets = (
            float(np.mean((hs_b <= 12) | (hs_b >= 170))) > 0.08,
            float(np.mean((hs_b >= 18) & (hs_b <= 36))) > 0.08,
            float(np.mean((hs_b >= 38) & (hs_b <= 78))) > 0.08,
            float(np.mean((hs_b >= 84) & (hs_b <= 124))) > 0.08,
            float(np.mean((hs_b >= 126) & (hs_b <= 149))) > 0.08,
        )
        if sum(buckets) >= 3:
            if not (learner is not None and learner.is_false_special(med_h, med_s, med_v)):
                return SPECIAL_RAINBOW, sig

    # 2) Kẹo Đặc Biệt Tím (kiểm tra thêm bộ nhớ false_specials đã học từ lỗi trước)
    purple_ratio = float(np.mean((hs >= 126) & (hs <= 149)))
    if purple_ratio >= 0.48 and med_s >= 95:
        if learner is None or not learner.is_false_special(med_h, med_s, med_v):
            return SPECIAL_PURPLE, sig

    # 3) Thùng hàng Shopee màu cam (H ~ 16)
    if 12 <= med_h <= 21:
        return OBSTACLE_CELL, sig

    # 4) 6 màu kẹo thường
    if med_h <= 11 or med_h >= 173:
        return 0, sig  # RED
    if 22 <= med_h <= 35:
        return 1, sig  # YELLOW
    if 36 <= med_h <= 78:
        return 2, sig  # GREEN
    if 83 <= med_h <= 99:
        # Phân biệt kẹo CYAN (kể cả dưới lớp thạch tím mờ S~115) với ô rỗng bão hòa thấp
        if med_s < 95:
            return EMPTY_CELL, sig
        return 3, sig  # CYAN
    if 100 <= med_h <= 125:
        return 4, sig  # BLUE
    if 150 <= med_h <= 172:
        return 5, sig  # PINK

    if med_v >= 145:
        return OBSTACLE_CELL, sig
    return EMPTY_CELL, sig


def _is_cutout_cell(
    img_bgr: np.ndarray,
    cell_x1: int,
    cell_y1: int,
    cell_x2: int,
    cell_y2: int,
    boss_bg: Optional[np.ndarray] = None,
) -> bool:
    """Phát hiện ô khoét rỗng (trời/mây/cỏ ở màn thường, hoặc nền tím đặc ở màn Boss) để tránh ghép nhầm."""
    H, W = img_bgr.shape[:2]
    cw, ch = cell_x2 - cell_x1, cell_y2 - cell_y1
    if boss_bg is not None:
        px, py = int(cw * 0.18), int(ch * 0.18)
        inner = img_bgr[max(0, cell_y1 + py):min(H, cell_y2 - py), max(0, cell_x1 + px):min(W, cell_x2 - px)]
        if inner.size == 0:
            return True
        bg_ratio = float(np.mean(np.linalg.norm(inner.astype(np.float32) - boss_bg[None, None, :], axis=2) < 28.0))
        return bg_ratio >= 0.45

    cell = img_bgr[max(0, cell_y1 + 2):min(H, cell_y2 - 2), max(0, cell_x1 + 2):min(W, cell_x2 - 2)]
    if cell.size == 0 or cell.shape[0] < 16 or cell.shape[1] < 16:
        return False
    cb = cell[:, :, 0].astype(np.int16)
    cg = cell[:, :, 1].astype(np.int16)
    cr = cell[:, :, 2].astype(np.int16)
    is_sky = (cb > 225) & (cb - cr > 25) & (cg > 155)
    is_cloud = (cb > 240) & (cg > 240) & (cr > 235)
    is_grass = (cg > 160) & (cb < 120) & (cr < 215) & (cg - cr > 15)
    bg = is_sky | is_cloud | is_grass

    ring_mask = np.zeros(cell.shape[:2], dtype=bool)
    ring_mask[:7, :] = True
    ring_mask[-7:, :] = True
    ring_mask[:, :7] = True
    ring_mask[:, -7:] = True

    ring_bg = float(np.mean(bg[ring_mask]))
    full_bg = float(np.mean(bg))
    if ring_bg >= 0.65 and full_bg >= 0.80:
        return True
    if ring_bg >= 0.47 and full_bg >= 0.65:
        inner = img_bgr[
            max(0, cell_y1 + int(ch * 0.15)):min(H, cell_y2 - int(ch * 0.15)),
            max(0, cell_x1 + int(cw * 0.15)):min(W, cell_x2 - int(cw * 0.15)),
        ]
        if inner.size > 0:
            gray = cv2.cvtColor(inner, cv2.COLOR_BGR2GRAY)
            grad = float(np.mean(
                np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
                + np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
            ))
            if grad < 41.0:
                return True
    return False


def parse_board(
    img_bgr: np.ndarray,
    roi: Tuple[int, int, int, int],
    rows: int,
    cols: int,
    learner: Optional[MistakeLearner] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[List[Tuple[int, int]]], List[List[Optional[Tuple[float, float, float]]]]]:
    x0, y0, w, h = roi
    cell_w = w / cols
    cell_h = h / rows

    boss_bg = detect_boss_background(img_bgr)
    hsv_full = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    grid = np.full((rows, cols), EMPTY_CELL, dtype=np.int32)
    ice_bg = np.zeros((rows, cols), dtype=bool)
    locked = np.zeros((rows, cols), dtype=bool)
    centers: List[List[Tuple[int, int]]] = []
    sigs: List[List[Optional[Tuple[float, float, float]]]] = []

    for r in range(rows):
        row_centers: List[Tuple[int, int]] = []
        row_sigs: List[Optional[Tuple[float, float, float]]] = []
        for c in range(cols):
            cx = int(x0 + (c + 0.5) * cell_w)
            cy = int(y0 + (r + 0.5) * cell_h)
            row_centers.append((cx, cy))

            cell_x1 = int(x0 + c * cell_w)
            cell_y1 = int(y0 + r * cell_h)
            cell_x2 = int(x0 + (c + 1) * cell_w)
            cell_y2 = int(y0 + (r + 1) * cell_h)

            if _is_cutout_cell(img_bgr, cell_x1, cell_y1, cell_x2, cell_y2, boss_bg):
                grid[r, c] = EMPTY_CELL
                row_sigs.append(None)
                continue

            pad_x = int(cell_w * 0.18)
            pad_y = int(cell_h * 0.18)
            rx1 = max(0, cell_x1 + pad_x)
            ry1 = max(0, cell_y1 + pad_y)
            rx2 = min(img_bgr.shape[1], cell_x2 - pad_x)
            ry2 = min(img_bgr.shape[0], cell_y2 - pad_y)

            patch = hsv_full[ry1:ry2, rx1:rx2]
            if patch.size > 0:
                brown_px = float(np.mean(
                    (patch[:, :, 0] >= 6) & (patch[:, :, 0] <= 24)
                    & (patch[:, :, 1] >= 100) & (patch[:, :, 2] >= 45) & (patch[:, :, 2] <= 155)
                ))
                if 0.12 <= brown_px < 0.45:
                    locked[r, c] = True
            cid, sig = classify_patch(patch, learner)
            # Phân biệt Bánh quy (Cookie - tròn, có viền bóng nâu đậm ở đáy & chấm sô-cô-la -> đổi chỗ được!)
            # với Thùng hàng Shopee cam (vuông, phẳng, không bóng nâu đậm -> cố định).
            if cid == OBSTACLE_CELL and sig is not None and 12.0 <= sig[0] <= 21.0 and sig[1] >= 130.0:
                cell_hsv = hsv_full[max(0, cell_y1):min(img_bgr.shape[0], cell_y2), max(0, cell_x1):min(img_bgr.shape[1], cell_x2)]
                if cell_hsv.size > 0 and patch.size > 0:
                    ch_c, cw_c = cell_hsv.shape[:2]
                    dark_brown = float(np.mean(
                        (cell_hsv[:, :, 0] >= 5) & (cell_hsv[:, :, 0] <= 22)
                        & (cell_hsv[:, :, 1] >= 120) & (cell_hsv[:, :, 2] < 175)
                    ))
                    std_v = float(np.std(patch[:, :, 2]))
                    bot_band = cell_hsv[int(ch_c * 0.72):int(ch_c * 0.92), int(cw_c * 0.22):int(cw_c * 0.78)]
                    bot_v = float(np.median(bot_band[:, :, 2])) if bot_band.size > 0 else 255.0
                    if dark_brown >= 0.010 and std_v >= 7.5 and bot_v <= 232.0:
                        cid = SWAPPABLE_OBSTACLE
            grid[r, c] = cid
            row_sigs.append(sig)

            # Kiểm tra 4 góc ô xem có nền băng xanh nhạt/xám lạnh (màn thường) hoặc khối băng/thạch mờ khóa kẹo (màn Boss)
            corners = [
                img_bgr[max(0, cell_y1 + 3):min(img_bgr.shape[0], cell_y1 + 11), max(0, cell_x1 + 3):min(img_bgr.shape[1], cell_x1 + 11)],
                img_bgr[max(0, cell_y1 + 3):min(img_bgr.shape[0], cell_y1 + 11), max(0, cell_x2 - 11):min(img_bgr.shape[1], cell_x2 - 3)],
                img_bgr[max(0, cell_y2 - 11):min(img_bgr.shape[0], cell_y2 - 3), max(0, cell_x1 + 3):min(img_bgr.shape[1], cell_x1 + 11)],
                img_bgr[max(0, cell_y2 - 11):min(img_bgr.shape[0], cell_y2 - 3), max(0, cell_x2 - 11):min(img_bgr.shape[1], cell_x2 - 3)],
            ]
            ice_corner_hits = 0
            boss_frost_hits = 0
            for cr in corners:
                if cr.size == 0:
                    continue
                mb = float(np.median(cr[:, :, 0]))
                mg = float(np.median(cr[:, :, 1]))
                mr = float(np.median(cr[:, :, 2]))
                if boss_bg is not None:
                    if mr >= 210 and mg >= 175 and (mr - mb) >= 35:
                        boss_frost_hits += 1
                else:
                    if mb >= mr - 5 and mg >= 140 and mr >= 130:
                        ice_corner_hits += 1
            if boss_bg is not None and boss_frost_hits >= 2:
                ice_bg[r, c] = True
                locked[r, c] = True
            elif ice_corner_hits >= 2:
                ice_bg[r, c] = True
            elif boss_bg is None:
                # Phát hiện ô thạch hồng / thạch tím (1 lớp hoặc 2 lớp như Cấp 28) trên vòng viền 7%..18% của ô
                cell_bgr = img_bgr[max(0, cell_y1):min(img_bgr.shape[0], cell_y2), max(0, cell_x1):min(img_bgr.shape[1], cell_x2)]
                ch_c, cw_c = cell_bgr.shape[:2]
                if ch_c >= 20 and cw_c >= 20:
                    m1, m2 = int(ch_c * 0.07), int(ch_c * 0.18)
                    ring = np.zeros((ch_c, cw_c), dtype=bool)
                    ring[m1:m2, m1:cw_c - m1] = True
                    ring[ch_c - m2:ch_c - m1, m1:cw_c - m1] = True
                    ring[m1:ch_c - m1, m1:m2] = True
                    ring[m1:ch_c - m1, cw_c - m2:cw_c - m1] = True
                    rpx = cell_bgr[ring]
                    rb = rpx[:, 0].astype(np.int16)
                    rg = rpx[:, 1].astype(np.int16)
                    rr = rpx[:, 2].astype(np.int16)
                    pink_jelly_ratio = float(np.mean(
                        (rr >= 195) & (rb >= 165) & (rr - rg >= 18) & (rr - rg <= 80) & (rg - rb <= 20)
                    ))
                    if pink_jelly_ratio >= 0.45:
                        ice_bg[r, c] = True

        centers.append(row_centers)
        sigs.append(row_sigs)

    return grid, ice_bg, locked, centers, sigs


def matched_cells_at(grid: np.ndarray, r: int, c: int) -> Tuple[float, Set[Tuple[int, int]]]:
    val = grid[r, c]
    if val < 0 or val >= 10:
        return 0.0, set()
    rows, cols = grid.shape

    h_cells = [(r, c)]
    cc = c - 1
    while cc >= 0 and grid[r, cc] == val:
        h_cells.append((r, cc))
        cc -= 1
    cc = c + 1
    while cc < cols and grid[r, cc] == val:
        h_cells.append((r, cc))
        cc += 1

    v_cells = [(r, c)]
    rr = r - 1
    while rr >= 0 and grid[rr, c] == val:
        v_cells.append((rr, c))
        rr -= 1
    rr = r + 1
    while rr < rows and grid[rr, c] == val:
        v_cells.append((rr, c))
        rr += 1

    h_len = len(h_cells)
    v_len = len(v_cells)
    cells: Set[Tuple[int, int]] = set()
    if h_len >= 3:
        cells.update(h_cells)
    if v_len >= 3:
        cells.update(v_cells)

    score = 0.0
    if h_len >= 5 or v_len >= 5:
        score = 120.0
    elif h_len >= 3 and v_len >= 3:
        score = 95.0
    elif h_len == 4 or v_len == 4:
        score = 60.0
    elif h_len == 3 or v_len == 3:
        score = 20.0

    return score, cells


def count_adjacent_obstacles(grid: np.ndarray, cells: Set[Tuple[int, int]]) -> int:
    rows, cols = grid.shape
    obs: Set[Tuple[int, int]] = set()
    for r, c in cells:
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and grid[nr, nc] in (OBSTACLE_CELL, SWAPPABLE_OBSTACLE):
                obs.add((nr, nc))
    return len(obs)


def detect_mission_target_colors(img_bgr: np.ndarray) -> Set[int]:
    """
    Đọc hộp nhiệm vụ góc trên bên trái (y=12.6%..16.3%, x=4%..34%) để tìm các màu kẹo
    mục tiêu CHƯA hoàn thành (chưa có dấu tick xanh lá bên phải icon).
    """
    h, w = img_bgr.shape[:2]
    y1, y2 = int(h * 0.126), int(h * 0.163)
    x1, x2 = int(w * 0.04), int(w * 0.345)
    box = img_bgr[y1:y2, x1:x2]
    if box.size == 0:
        return set()

    hsv = cv2.cvtColor(box, cv2.COLOR_BGR2HSV)
    # Loại bỏ nền cam của hộp nhiệm vụ và chữ số màu trắng
    is_orange_bg = (hsv[:, :, 0] >= 5) & (hsv[:, :, 0] <= 24) & (hsv[:, :, 1] >= 120) & (hsv[:, :, 2] >= 150)
    is_white_txt = (hsv[:, :, 1] < 55) & (hsv[:, :, 2] > 180)
    fg = (~is_orange_bg & ~is_white_txt & (hsv[:, :, 1] >= 65) & (hsv[:, :, 2] >= 70)).astype(np.uint8) * 255

    # Tách các icon mục tiêu theo thành phần liên thông
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, kernel)
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)

    targets: Set[int] = set()
    bh, bw = box.shape[:2]
    for i in range(1, num_labels):
        ix, iy, iw, ih, area = stats[i]
        if iw < 18 or ih < 18 or area < 280 or iw > int(bw * 0.45):
            continue

        # Bỏ qua nếu bản thân component này là dấu tick xanh lá nhỏ
        sub_hsv = hsv[iy:iy + ih, ix:ix + iw]
        sub_fg = fg[iy:iy + ih, ix:ix + iw] > 0
        if not np.any(sub_fg):
            continue
        med_h = float(np.median(sub_hsv[:, :, 0][sub_fg]))
        med_s = float(np.median(sub_hsv[:, :, 1][sub_fg]))
        med_v = float(np.median(sub_hsv[:, :, 2][sub_fg]))

        # Kiểm tra dấu tick xanh lá ngay bên phải icon (nếu có -> mục tiêu này đã xong)
        rx1 = min(bw, ix + iw + 2)
        rx2 = min(bw, ix + iw + int(w * 0.085))
        if rx2 > rx1:
            right_hsv = hsv[max(0, iy - 4):min(bh, iy + ih + 4), rx1:rx2]
            tick_px = int(np.sum(
                (right_hsv[:, :, 0] >= 40) & (right_hsv[:, :, 0] <= 86)
                & (right_hsv[:, :, 1] >= 120) & (right_hsv[:, :, 2] >= 80)
            ))
            if tick_px >= 28:
                continue

        # Map màu icon sang mã màu kẹo (0:RED, 1:YELLOW, 2:GREEN, 3:CYAN, 4:BLUE, 5:PINK)
        if med_h <= 8 or med_h >= 170:
            targets.add(0)
        elif 22 <= med_h <= 38 and med_s >= 120:
            targets.add(1)
        elif 42 <= med_h <= 82 and med_s >= 100:
            targets.add(2)
        elif 85 <= med_h <= 104 and med_s >= 100:
            targets.add(3)
        elif 105 <= med_h <= 126 and med_s >= 110:
            targets.add(4)
        elif 150 <= med_h <= 169 and med_s >= 70:
            targets.add(5)

    return targets


def detect_low_moves(img_bgr: np.ndarray) -> bool:
    """
    Đọc hộp 'Số lượt di chuyển' ở góc trên bên phải (x=69%..94%, y=12.6%..16.3%).
    Trả về True khi chỉ còn 1 chữ số (<= 9 lượt -> chế độ Endgame Clutch, dồn lực vào mục tiêu để giữ tim).
    """
    h, w = img_bgr.shape[:2]
    pill = img_bgr[int(h * 0.126):int(h * 0.163), int(w * 0.69):int(w * 0.94)]
    if pill.size == 0:
        return False
    hsv = cv2.cvtColor(pill, cv2.COLOR_BGR2HSV)
    # Chữ số trắng (hoặc nhấp nháy sáng) trong ô lượt
    white = ((hsv[:, :, 1] < 55) & (hsv[:, :, 2] > 205)).astype(np.uint8) * 255
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(white, connectivity=8)
    digits = []
    for i in range(1, num_labels):
        dx, dy, dw, dh, area = stats[i]
        if dh >= 18 and dw >= 6 and area >= 90:
            digits.append((dx, dx + dw))
    if not digits:
        return False
    total_w = max(x2 for _, x2 in digits) - min(x1 for x1, _ in digits)
    # 1 chữ số (1..9 lượt): 1 component và bề rộng tổng <= 31 px trên màn hình 720px
    return len(digits) == 1 and total_w <= int(w * 0.044)


def find_moves(
    grid: np.ndarray,
    ice_bg: np.ndarray,
    blocked: Optional[Set[Tuple[str, Tuple[int, int], Tuple[int, int]]]] = None,
    target_colors: Optional[Set[int]] = None,
    low_moves: bool = False,
    locked: Optional[np.ndarray] = None,
    force_special: bool = False,
) -> Tuple[List[Tuple[float, str, Tuple[int, int], Tuple[int, int], str]], List[Tuple[Tuple[int, int], Tuple[int, int]]]]:
    rows, cols = grid.shape
    blocked = blocked or set()
    target_colors = target_colors or set()
    if locked is None:
        locked = np.zeros((rows, cols), dtype=bool)
    good_moves: List[Tuple[float, str, Tuple[int, int], Tuple[int, int], str]] = []
    normal_moves: List[Tuple[float, str, Tuple[int, int], Tuple[int, int], str]] = []
    combo_special_moves: List[Tuple[float, str, Tuple[int, int], Tuple[int, int], str]] = []
    special_moves: List[Tuple[float, str, Tuple[int, int], Tuple[int, int], str]] = []
    bad_moves: List[Tuple[Tuple[int, int], Tuple[int, int]]] = []

    # Bản đồ vùng nhiệm vụ (băng, thùng, bánh quy, khóa, màu nhiệm vụ) để ưu tiên cụm gần mục tiêu
    mission_mask = ice_bg.copy() | locked.copy() | (grid == OBSTACLE_CELL) | (grid == SWAPPABLE_OBSTACLE)
    if target_colors:
        for tc in target_colors:
            mission_mask |= (grid == tc)

    def mission_proximity_score(cells: Set[Tuple[int, int]]) -> int:
        near = 0
        seen: Set[Tuple[int, int]] = set()
        for (rr, cc) in cells:
            for dr in (-2, -1, 0, 1, 2):
                for dc in (-2, -1, 0, 1, 2):
                    if dr == 0 and dc == 0:
                        continue
                    nr2, nc2 = rr + dr, cc + dc
                    if 0 <= nr2 < rows and 0 <= nc2 < cols and (nr2, nc2) not in cells and (nr2, nc2) not in seen:
                        if mission_mask[nr2, nc2]:
                            seen.add((nr2, nc2))
                            near += 2 if (abs(dr) <= 1 and abs(dc) <= 1) else 1
        return near

    # Trọng số động v5.3:
    # - Ưu tiên 1: Gom cụm cùng màu (đặc biệt cụm lớn & gần vùng nhiệm vụ)
    # - Ưu tiên 2: Giữ Kẹo Đặc Biệt, chỉ bung ra phá giải khi bí đường / ít nước ngon / Endgame / Combo 2 Kẹo Đặc Biệt
    w_ice = 95.0 if low_moves else 55.0
    w_obs = 65.0 if low_moves else 35.0
    w_col = 75.0 if low_moves else 40.0
    w_lock = 85.0
    w_near_mission = 14.0 if low_moves else 10.0
    w_row = 1.0 if low_moves else 2.0
    special_bonus_scale = 0.90 if low_moves else 1.40

    for r in range(rows):
        for c in range(cols):
            v1 = int(grid[r, c])
            if (v1 < 0 and v1 != SWAPPABLE_OBSTACLE) or locked[r, c]:
                continue

            if v1 == SPECIAL_PURPLE:
                # v5.8: Ưu tiên KÉO kẹo đặc biệt về phía các khối nhiệm vụ (nổ tại ô đích sẽ quét đúng hàng/cột & vùng mục tiêu)
                # thay vì nhấp đúp tại chỗ; chỉ nhấp đúp dự phòng nếu không có hướng kéo hợp lệ.
                best_dir_move = None
                for ddr, ddc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    tr, tc = r + ddr, c + ddc
                    if not (0 <= tr < rows and 0 <= tc < cols):
                        continue
                    tv = int(grid[tr, tc])
                    if tv < 0 or tv >= 10 or locked[tr, tc]:
                        continue
                    if ("swipe", (r, c), (tr, tc)) in blocked:
                        continue
                    row_col_targets = int(np.sum(ice_bg[tr, :])) + int(np.sum(ice_bg[:, tc]))
                    obs_rc = (
                        int(np.sum((grid[tr, :] == OBSTACLE_CELL) | (grid[tr, :] == SWAPPABLE_OBSTACLE)))
                        + int(np.sum((grid[:, tc] == OBSTACLE_CELL) | (grid[:, tc] == SWAPPABLE_OBSTACLE)))
                    )
                    color_rc = sum(
                        int(np.sum(grid[tr, :] == tc_col)) + int(np.sum(grid[:, tc] == tc_col))
                        for tc_col in target_colors
                    )
                    near_dest = mission_proximity_score({(tr, tc)})
                    hit_total = row_col_targets + obs_rc + color_rc
                    sc_dir = (
                        (255.0 if low_moves else 205.0)
                        + row_col_targets * 32.0
                        + obs_rc * 28.0
                        + color_rc * 20.0
                        + near_dest * 15.0
                    )
                    if best_dir_move is None or sc_dir > best_dir_move[0]:
                        best_dir_move = (
                            sc_dir,
                            "swipe",
                            (r, c),
                            (tr, tc),
                            f"Keo keo dac biet ve muc tieu (hit={hit_total}, ganMT={near_dest}, clutch={low_moves})",
                        )
                if best_dir_move is not None:
                    special_moves.append(best_dir_move)
                elif ("tap", (r, c), (r, c)) not in blocked:
                    row_col_targets = int(np.sum(ice_bg[r, :])) + int(np.sum(ice_bg[:, c]))
                    obs_rc = (
                        int(np.sum((grid[r, :] == OBSTACLE_CELL) | (grid[r, :] == SWAPPABLE_OBSTACLE)))
                        + int(np.sum((grid[:, c] == OBSTACLE_CELL) | (grid[:, c] == SWAPPABLE_OBSTACLE)))
                    )
                    color_rc = sum(
                        int(np.sum(grid[r, :] == tc_col)) + int(np.sum(grid[:, c] == tc_col))
                        for tc_col in target_colors
                    )
                    hit_total = row_col_targets + obs_rc + color_rc
                    score = (155.0 if low_moves else 110.0) + row_col_targets * 25.0 + obs_rc * 20.0 + color_rc * 15.0
                    special_moves.append((score, "tap", (r, c), (r, c), f"Kich no keo dac biet tai cho (du phong, hit={hit_total})"))

            for dr, dc in ((0, 1), (1, 0)):
                nr, nc = r + dr, c + dc
                if nr >= rows or nc >= cols:
                    continue
                v2 = int(grid[nr, nc])
                if (v2 < 0 and v2 != SWAPPABLE_OBSTACLE) or locked[nr, nc]:
                    continue
                if ("swipe", (r, c), (nr, nc)) in blocked:
                    continue
                if v1 == SWAPPABLE_OBSTACLE and v2 == SWAPPABLE_OBSTACLE:
                    continue

                if v1 >= 10 and v2 >= 10:
                    if v1 == SPECIAL_RAINBOW and v2 == SPECIAL_RAINBOW:
                        combo_special_moves.append((550.0, "swipe", (r, c), (nr, nc), "COMBO Cau Vong + Cau Vong"))
                    elif SPECIAL_RAINBOW in (v1, v2):
                        combo_special_moves.append((460.0, "swipe", (r, c), (nr, nc), "COMBO Cau Vong + Keo Dac Biet"))
                    else:
                        combo_special_moves.append((360.0, "swipe", (r, c), (nr, nc), "COMBO 2 Keo Dac Biet"))
                    continue

                if (v1 == SPECIAL_RAINBOW and 0 <= v2 < 10) or (v2 == SPECIAL_RAINBOW and 0 <= v1 < 10):
                    target_color = v2 if v1 == SPECIAL_RAINBOW else v1
                    same_cells = set(zip(*np.where(grid == target_color)))
                    ice_hits = sum(1 for (rr, cc) in same_cells if ice_bg[rr, cc])
                    obs_hits = count_adjacent_obstacles(grid, same_cells)
                    mission_bonus = len(same_cells) * (65.0 if low_moves else 35.0) if target_color in target_colors else 0.0
                    score = 240.0 + len(same_cells) * 8.0 + ice_hits * (55.0 if low_moves else 35.0) + obs_hits * (40.0 if low_moves else 25.0) + mission_bonus
                    cname = COLOR_NAMES.get(target_color, ("?", (0, 0, 0)))[0]
                    special_moves.append((score, "swipe", (r, c), (nr, nc), f"Cau Vong + {cname} (quet {len(same_cells)} o, muc tieu={ice_hits + obs_hits})"))
                    continue

                can_regular_swap = (
                    (0 <= v1 < 10 and 0 <= v2 < 10 and v1 != v2)
                    or (v1 == SWAPPABLE_OBSTACLE and 0 <= v2 < 10)
                    or (v2 == SWAPPABLE_OBSTACLE and 0 <= v1 < 10)
                )
                if can_regular_swap:
                    grid[r, c], grid[nr, nc] = grid[nr, nc], grid[r, c]
                    s1, c1 = matched_cells_at(grid, r, c)
                    s2, c2 = matched_cells_at(grid, nr, nc)
                    all_cells = c1 | c2
                    obs_hits = count_adjacent_obstacles(grid, all_cells) if all_cells else 0
                    ice_hits = sum(1 for (rr, cc) in all_cells if ice_bg[rr, cc])
                    lock_hits = sum(1 for (rr, cc) in all_cells if locked[rr, cc])
                    color_hits = sum(1 for (rr, cc) in all_cells if int(grid[rr, cc]) in target_colors)
                    near_m = mission_proximity_score(all_cells) if all_cells else 0
                    grid[r, c], grid[nr, nc] = grid[nr, nc], grid[r, c]

                    base = s1 + s2
                    if base > 0:
                        cluster_bonus = max(0, len(all_cells) - 3) * 28.0
                        weighted_base = base * special_bonus_scale if base >= 60.0 else base
                        total = (
                            weighted_base
                            + cluster_bonus
                            + obs_hits * w_obs
                            + ice_hits * w_ice
                            + lock_hits * w_lock
                            + color_hits * w_col
                            + near_m * w_near_mission
                            + max(r, nr) * w_row
                        )
                        tag = "Doi banh quy + " if SWAPPABLE_OBSTACLE in (v1, v2) else ""
                        normal_moves.append((total, "swipe", (r, c), (nr, nc), f"{tag}Cum {len(all_cells)} (bang={ice_hits}, thung={obs_hits}, mauMT={color_hits}, ganMT={near_m})"))
                    elif v1 != SWAPPABLE_OBSTACLE and v2 != SWAPPABLE_OBSTACLE:
                        bad_moves.append(((r, c), (nr, nc)))

    # Chiến thuật v5.7:
    # - Sau >= 2 lần kéo sai liên tiếp (force_special=True): tự động mở khóa quét Kẹo Đặc Biệt để phá giải, ưu tiên cái gần vùng nhiệm vụ!
    # - Còn nhiều nước cụm cùng màu (>=2) và chưa vào Endgame -> đánh cụm cùng màu + Combo 2 Kẹo Đặc Biệt (giữ kẹo đặc biệt đơn lẻ)
    # - Khi bí đường (<= 1 nước cụm thường) hoặc Endgame (low_moves) -> bung toàn bộ Kẹo Đặc Biệt / Cầu Vồng phá giải
    board_is_tight = (len(normal_moves) <= 1)
    if force_special and (combo_special_moves or special_moves):
        boosted_specials = []
        for (sc, act, p1, p2, desc) in (combo_special_moves + special_moves):
            near_m = mission_proximity_score({p1, p2})
            boosted_specials.append((sc + 220.0 + near_m * 20.0, act, p1, p2, f"[Pha giai ganMT={near_m}] {desc}"))
        good_moves = boosted_specials + normal_moves
    elif board_is_tight or low_moves:
        good_moves = normal_moves + combo_special_moves + special_moves
    else:
        good_moves = normal_moves + combo_special_moves

    good_moves.sort(key=lambda item: item[0], reverse=True)
    return good_moves, bad_moves


def is_modal_open(img_bgr: np.ndarray) -> bool:
    """Kiểm tra xem có popup nền mờ đang che bàn cờ không (header trên cùng bị tối lại)."""
    h, w = img_bgr.shape[:2]
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    # Khi đang chơi thật, dải cam trên cùng (y=5..10%, x=12..30%) rất sáng (V > 180).
    # Khi có popup che (Tốt Lắm / Tiếp tục / Nhận thưởng / Chơi ngay), vùng này bị phủ tối (V < 145).
    header = hsv[int(h * 0.05):int(h * 0.10), int(w * 0.12):int(w * 0.30)]
    return float(np.median(header[:, :, 2])) < 150


def detect_safe_next_button(img_bgr: np.ndarray) -> Optional[Tuple[int, int, str]]:
    """
    Phát hiện an toàn nút cam đỏ ('Cấp độ tiếp theo' / 'Chơi ngay' / 'Tiếp tục' / 'Nhận')
    hoặc khung hướng dẫn trong game ('Chạm để tiếp tục' có tam giác xanh ở góc dưới phải).
    Tránh tuyệt đối nút xanh lá/xanh dương (mua thêm lượt / tiêu kim cương / tiêu xu).
    """
    h, w = img_bgr.shape[:2]
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)

    if not is_modal_open(img_bgr):
        # 0) Màn hình Sảnh sự kiện / Bản đồ (vd: Cuộc Đua Đập Kẹo có nút cam lớn "Chơi" ở đáy y=89..95%)
        cy_lobby = int(h * 0.92)
        bot_btn = hsv[int(h * 0.895):int(h * 0.945), int(w * 0.28):int(w * 0.72)]
        bot_orange = float(np.mean((bot_btn[:, :, 0] <= 15) & (bot_btn[:, :, 1] > 140) & (bot_btn[:, :, 2] > 200)))
        if bot_orange >= 0.55:
            # Kiểm tra icon Xu/Kim cương ngay trên mặt nút cam (tránh dính nền xanh của sảnh ngoài viền nút)
            coin_l = float(
                np.mean((bot_btn[:, :, 0] >= 20) & (bot_btn[:, :, 0] <= 35) & (bot_btn[:, :, 1] > 170) & (bot_btn[:, :, 2] > 190))
            )
            gem_l = float(
                np.mean((bot_btn[:, :, 0] >= 90) & (bot_btn[:, :, 0] <= 115) & (bot_btn[:, :, 1] > 130) & (bot_btn[:, :, 2] > 160))
            )
            if coin_l <= 0.005 and gem_l <= 0.008:
                ok_ocr, ocr_text = verify_button_ocr(img_bgr, cy_lobby)
                if ok_ocr and ocr_text:
                    norm_l = unicodedata.normalize("NFD", ocr_text.lower())
                    norm_l = "".join(ch for ch in norm_l if unicodedata.category(ch) != "Mn").replace("đ", "d")
                    norm_l = " ".join(re.sub(r"[^a-z0-9\s]", " ", norm_l).split())
                    if any(k in norm_l for k in ("choi", "bat dau", "tiep tuc")):
                        return int(w * 0.5), cy_lobby, f"Sảnh - Chơi [OCR: {ocr_text}]"
        return None

    # Kiểm tra nếu có nút XANH LÁ lớn (thường là nút mua thêm lượt / hồi tim) thì tuyệt đối không bấm
    buy_zone = hsv[int(h * 0.56):int(h * 0.78), int(w * 0.25):int(w * 0.75)]
    green_btn_ratio = float(
        np.mean(
            (buy_zone[:, :, 0] >= 38)
            & (buy_zone[:, :, 0] <= 75)
            & (buy_zone[:, :, 1] > 140)
            & (buy_zone[:, :, 2] > 150)
        )
    )
    if green_btn_ratio > 0.12:
        return None

    # 1) Phát hiện khung thoại hướng dẫn (nền trắng viền cam + tam giác xanh "Chạm để tiếp tục")
    # Hỗ trợ cả tutorial tương tác bắt buộc: ưu tiên chạm ô phát sáng trên bàn cờ hoặc nút công cụ miễn phí đang sáng ở đáy.
    y_band_top = int(h * 0.15)
    y_band_bot = int(h * 0.90)
    band = hsv[y_band_top:y_band_bot, :]
    white_mask = ((band[:, :, 1] < 35) & (band[:, :, 2] > 235)).astype(np.uint8)
    cnts, _ = cv2.findContours(white_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in cnts:
        area = cv2.contourArea(cnt)
        if area < w * h * 0.025:
            continue
        bx, by, bw, bh = cv2.boundingRect(cnt)
        if bw < w * 0.42 or not (h * 0.06 <= bh <= h * 0.22):
            continue
        if area / float(bw * bh) < 0.72:
            continue
        gy1 = y_band_top + by
        gy2 = gy1 + bh
        gx1 = bx
        gx2 = bx + bw
        # Kiểm tra tam giác xanh lá nhỏ ở góc dưới phải khung thoại ("Chạm để tiếp tục")
        tri = hsv[max(0, gy2 - 60):min(h, gy2 + 12), max(0, gx2 - 90):min(w, gx2 + 12)]
        if tri.size == 0:
            continue
        tri_green = float(
            np.mean(
                (tri[:, :, 0] >= 35)
                & (tri[:, :, 0] <= 78)
                & (tri[:, :, 1] > 110)
                & (tri[:, :, 2] > 130)
            )
        )
        # Kiểm tra viền cam xung quanh khung thoại
        ring = hsv[max(0, gy1 - 14):min(h, gy2 + 14), max(0, gx1 - 14):min(w, gx2 + 14)]
        ring_orange = float(
            np.mean((ring[:, :, 0] <= 22) & (ring[:, :, 1] > 140) & (ring[:, :, 2] > 190))
        )
        if tri_green >= 0.03 and ring_orange >= 0.06:
            # Đọc OCR khung thoại để khóa an toàn chống tiêu Xu/Kim cương và phân biệt tutorial chọn công cụ miễn phí
            dlg_norm = ""
            ocr = _get_ocr_engine()
            if ocr is not None:
                try:
                    res_d, _ = ocr(img_bgr[gy1:gy2, gx1:gx2])
                except Exception:
                    res_d = None
                if res_d:
                    raw_d = " ".join(str(item[1]) for item in res_d if len(item) >= 2)
                    dlg_norm = unicodedata.normalize("NFD", raw_d.lower())
                    dlg_norm = "".join(ch for ch in dlg_norm if unicodedata.category(ch) != "Mn").replace("đ", "d")
                    dlg_norm = " ".join(re.sub(r"[^a-z0-9\s]", " ", dlg_norm).split())
            banned_tut = ("xu", "mua", "kim cuong", "nap", "quang cao", "them luot", "doi thuong")
            if any(b in dlg_norm for b in banned_tut):
                return None

            # 1.0) Ưu tiên nút "Bỏ Qua >" ở phía dưới khung thoại nếu có (vd: tutorial giới thiệu Bánh Pizza / cơ chế mới)
            if ocr is not None:
                skip_y1 = max(gy2 + 8, int(h * 0.78))
                skip_y2 = int(h * 0.89)
                skip_x1, skip_x2 = int(w * 0.25), int(w * 0.75)
                if skip_y2 > skip_y1 + 20:
                    try:
                        res_skip, _ = ocr(img_bgr[skip_y1:skip_y2, skip_x1:skip_x2])
                    except Exception:
                        res_skip = None
                    if res_skip:
                        skip_all = " ".join(str(it[1]) for it in res_skip if len(it) >= 2)
                        skip_all_norm = unicodedata.normalize("NFD", skip_all.lower())
                        skip_all_norm = "".join(ch for ch in skip_all_norm if unicodedata.category(ch) != "Mn").replace("đ", "d")
                        if not any(b in skip_all_norm for b in banned_tut):
                            for it in res_skip:
                                if len(it) < 2:
                                    continue
                                sbox, stxt = it[0], str(it[1])
                                sn = unicodedata.normalize("NFD", stxt.lower())
                                sn = "".join(ch for ch in sn if unicodedata.category(ch) != "Mn").replace("đ", "d")
                                sn_compact = re.sub(r"[^a-z0-9]", "", sn)
                                if "boqua" in sn_compact or sn_compact == "skip":
                                    sxs = [float(pt[0]) for pt in sbox]
                                    sys_b = [float(pt[1]) for pt in sbox]
                                    cx_s = skip_x1 + int(sum(sxs) / len(sxs))
                                    cy_s = skip_y1 + int(sum(sys_b) / len(sys_b))
                                    return cx_s, cy_s, f"Hướng dẫn (Bỏ qua) [OCR: {stxt}]"

            # 1a) Ưu tiên tìm 1 ô kẹo/chướng ngại vật đơn lẻ đang phát sáng nổi bật trên vùng bàn cờ (bước dùng công cụ như Búa sao).
            # Siết điều kiện đơn ô để không bấm nhầm cụm nhiều ô minh họa động tác di chuyển/vuốt.
            by1_b, by2_b = int(h * 0.20), int(h * 0.72)
            board_v = hsv[by1_b:by2_b, :, 2]
            bright_b = (board_v > 205).astype(np.uint8)
            # Che vùng khung thoại và linh vật cùng dải y để không nhận nhầm
            mx1 = max(0, gx1 - 28)
            mx2 = min(w, gx2 + 28)
            my1 = max(0, gy1 - 32 - by1_b)
            my2 = min(by2_b - by1_b, gy2 + 32 - by1_b)
            if my2 > my1:
                bright_b[my1:my2, mx1:mx2] = 0
                # Linh vật thường đứng ngay bên trái (hoặc phải) khung thoại
                m_my1 = max(0, gy1 - 65 - by1_b)
                m_my2 = min(by2_b - by1_b, gy2 + 65 - by1_b)
                if gx1 > w * 0.20:
                    bright_b[m_my1:m_my2, 0:gx1] = 0
                elif gx2 < w * 0.80:
                    bright_b[m_my1:m_my2, gx2:w] = 0

            if float(np.mean(bright_b > 0)) < 0.15 and "di chuyen" not in dlg_norm:
                b_cnts, _ = cv2.findContours(bright_b, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                best_tile = None
                for bc in b_cnts:
                    ba = cv2.contourArea(bc)
                    if not (2500 <= ba <= 16500):
                        continue
                    tx, ty, tw, th = cv2.boundingRect(bc)
                    if not (45 <= tw <= 135 and 45 <= th <= 135):
                        continue
                    if not (0.65 <= (tw / float(th)) <= 1.55):
                        continue
                    if ba / float(tw * th) < 0.68:
                        continue
                    if best_tile is None or ba > best_tile[0]:
                        best_tile = (ba, tx + tw // 2, by1_b + ty + th // 2)
                if best_tile is not None:
                    return best_tile[1], best_tile[2], "Hướng dẫn (Chạm ô phát sáng)"

            # 1b) Nếu khung thoại hướng dẫn chọn công cụ miễn phí lần đầu -> tìm duy nhất 1 nút booster đang phát sáng ở thanh đáy
            free_tool_hints = ("mien", "phi", "lan dau", "chon", "bua", "gang", "hoan doi")
            if any(k in dlg_norm for k in free_tool_hints):
                bot_y1, bot_y2 = int(h * 0.87), int(h * 0.985)
                bot_hsv = hsv[bot_y1:bot_y2, :]
                bright_bot = ((bot_hsv[:, :, 2] > 210) & (bot_hsv[:, :, 1] > 40)).astype(np.uint8)
                t_cnts, _ = cv2.findContours(bright_bot, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                valid_boosters = []
                for tc in t_cnts:
                    ta = cv2.contourArea(tc)
                    if not (6000 <= ta <= 28000):
                        continue
                    tx, ty, tw, th = cv2.boundingRect(tc)
                    if 80 <= tw <= 185 and 80 <= th <= 175:
                        valid_boosters.append((ta, tx + tw // 2, bot_y1 + ty + th // 2))
                if len(valid_boosters) == 1:
                    _, cx_t, cy_t = valid_boosters[0]
                    return cx_t, cy_t, "Hướng dẫn (Chọn công cụ miễn phí)"

            return gx1 + bw // 2, gy1 + bh // 2, "Hướng dẫn (Chạm để tiếp tục)"

    # 2) Màn xác nhận "Bạn chắc chắn muốn bỏ cuộc sao?" (nền tối không có thẻ kem,
    # nút cam lớn mua thêm bằng Xu ở y=69..77% và nút vòng tròn X trắng ở y=77..86%)
    card = hsv[int(h * 0.36):int(h * 0.62), int(w * 0.16):int(w * 0.84)]
    cream_ratio = float(np.mean((card[:, :, 1] < 80) & (card[:, :, 2] > 220)))
    if cream_ratio < 0.35:
        confirm_btn = hsv[int(h * 0.69):int(h * 0.77), int(w * 0.18):int(w * 0.82)]
        confirm_orange = float(
            np.mean((confirm_btn[:, :, 0] <= 15) & (confirm_btn[:, :, 1] > 140) & (confirm_btn[:, :, 2] > 180))
        )
        confirm_coin = float(
            np.mean(
                (confirm_btn[:, :, 0] >= 20)
                & (confirm_btn[:, :, 0] <= 35)
                & (confirm_btn[:, :, 1] > 170)
                & (confirm_btn[:, :, 2] > 190)
            )
        )
        x_roi = hsv[int(h * 0.77):int(h * 0.86), int(w * 0.40):int(w * 0.60)]
        x_white = (x_roi[:, :, 1] < 40) & (x_roi[:, :, 2] > 220)
        x_white_ratio = float(np.mean(x_white))
        if confirm_orange >= 0.45 and confirm_coin >= 0.006 and 0.02 <= x_white_ratio <= 0.18:
            ys, xs = np.where(x_white)
            cx = int(w * 0.40 + float(np.mean(xs)))
            cy = int(h * 0.77 + float(np.mean(ys)))
            return cx, cy, "Xác nhận Bỏ Cuộc (Đóng X - không tiêu Xu)"

        # 2b) Overlay kích hoạt buff / thưởng không có thẻ kem (vd: "Siêu Cầu Vồng đã được kích hoạt! / Chạm để tiếp tục")
        # Khóa cứng an toàn: không có nút cam/xanh mua sắm, OCR không chứa từ khóa Xu/Kim cương/Mua/Quảng cáo.
        if confirm_orange < 0.20:
            ocr = _get_ocr_engine()
            if ocr is not None:
                y1_o, y2_o = int(h * 0.60), int(h * 0.86)
                x1_o, x2_o = int(w * 0.10), int(w * 0.90)
                crop_o = img_bgr[y1_o:y2_o, x1_o:x2_o]
                try:
                    res_o, _ = ocr(crop_o)
                except Exception:
                    res_o = None
                if res_o:
                    all_text = " ".join(str(item[1]) for item in res_o if len(item) >= 2)
                    all_norm = unicodedata.normalize("NFD", all_text.lower())
                    all_norm = "".join(ch for ch in all_norm if unicodedata.category(ch) != "Mn").replace("đ", "d")
                    banned_o = ("xu", "mua", "them luot", "kim cuong", "nap", "doi thuong", "quang cao", "bo cuoc", "xem ")
                    if not any(b in all_norm for b in banned_o):
                        for item in res_o:
                            if len(item) < 2:
                                continue
                            box, txt = item[0], str(item[1])
                            ln = unicodedata.normalize("NFD", txt.lower())
                            ln = "".join(ch for ch in ln if unicodedata.category(ch) != "Mn").replace("đ", "d")
                            if (
                                ("cham" in ln and ("tiep" in ln or "man hinh" in ln))
                                or "de tiep tuc" in ln
                                or "tap to continue" in ln
                            ):
                                xs_b = [float(pt[0]) for pt in box]
                                ys_b = [float(pt[1]) for pt in box]
                                cx_o = x1_o + int(sum(xs_b) / len(xs_b))
                                cy_o = y1_o + int(sum(ys_b) / len(ys_b))
                                return cx_o, cy_o, f"Overlay (Chạm để tiếp tục) [OCR: {txt}]"

        # 2c) Popup sự kiện / thưởng không có thẻ kem (vd: "Chúc mừng - Hạng Của Bạn: 1" Cuộc Đua Đập Kẹo)
        # Có nút xanh dương "Tiếp Tục" ở dưới (y=68..86%). BẮT BUỘC OCR xác minh rõ ràng chữ an toàn
        # để tuyệt đối không bấm nhầm nút xanh quảng cáo / kim cương / Xu.
        best_blue = None
        for y_pct in range(68, 87, 2):
            cy_b = int(h * (y_pct / 100.0))
            b_roi = hsv[max(0, cy_b - 20):min(h, cy_b + 20), int(w * 0.33):int(w * 0.67)]
            blue_ratio = float(
                np.mean(
                    (b_roi[:, :, 0] >= 90)
                    & (b_roi[:, :, 0] <= 112)
                    & (b_roi[:, :, 1] > 120)
                    & (b_roi[:, :, 2] > 150)
                )
            )
            wide_b = hsv[max(0, cy_b - 36):min(h, cy_b + 36), int(w * 0.20):int(w * 0.80)]
            coin_b = float(
                np.mean((wide_b[:, :, 0] >= 20) & (wide_b[:, :, 0] <= 35) & (wide_b[:, :, 1] > 170) & (wide_b[:, :, 2] > 190))
            )
            if coin_b > 0.005:
                continue
            if blue_ratio >= 0.55:
                if best_blue is None or blue_ratio > best_blue[0]:
                    best_blue = (blue_ratio, int(w * 0.5), cy_b)
        if best_blue is not None:
            ok_b, ocr_b = verify_button_ocr(img_bgr, best_blue[2])
            if ok_b and ocr_b:
                norm_b = unicodedata.normalize("NFD", ocr_b.lower())
                norm_b = "".join(ch for ch in norm_b if unicodedata.category(ch) != "Mn").replace("đ", "d")
                norm_b = " ".join(re.sub(r"[^a-z0-9\s]", " ", norm_b).split())
                if any(k in norm_b for k in ("tiep tuc", "tiep theo", "dong", "bo qua", "choi ngay", "choi tiep")):
                    return best_blue[1], best_blue[2], f"Tiếp tục (Popup sự kiện) [OCR: {ocr_b}]"

        # 2d) Popup ăn mừng / nhận thưởng không có thẻ kem (vd: "Chúc Mừng - Bạn đã vượt Vòng Thử Thách ngay lần đầu!")
        # Tìm chính xác contour nút cam dạng pill ở y=56..86% để lấy đúng tâm nút cho OCR; khóa cứng chống Xu/Kim cương/Quảng cáo.
        y1_oz, y2_oz = int(h * 0.56), int(h * 0.86)
        x1_oz, x2_oz = int(w * 0.16), int(w * 0.84)
        sub_oz = hsv[y1_oz:y2_oz, x1_oz:x2_oz]
        omask = ((sub_oz[:, :, 0] <= 16) & (sub_oz[:, :, 1] > 140) & (sub_oz[:, :, 2] > 190)).astype(np.uint8)
        omask = cv2.morphologyEx(omask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
        o_cnts, _ = cv2.findContours(omask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        o_candidates = []
        for oc in o_cnts:
            obx, oby, obw, obh = cv2.boundingRect(oc)
            oarea = cv2.contourArea(oc)
            if obw >= w * 0.30 and h * 0.035 <= obh <= h * 0.11 and oarea / float(obw * obh) >= 0.55:
                gx1_o, gy1_o = x1_oz + obx, y1_oz + oby
                gx2_o, gy2_o = gx1_o + obw, gy1_o + obh
                cx_ob, cy_ob = (gx1_o + gx2_o) // 2, (gy1_o + gy2_o) // 2
                wide_o = hsv[max(0, gy1_o - 10):min(h, gy2_o + 10), max(0, gx1_o - 10):min(w, gx2_o + 10)]
                coin_o = float(
                    np.mean((wide_o[:, :, 0] >= 20) & (wide_o[:, :, 0] <= 35) & (wide_o[:, :, 1] > 170) & (wide_o[:, :, 2] > 190))
                )
                gem_o = float(
                    np.mean((wide_o[:, :, 0] >= 90) & (wide_o[:, :, 0] <= 115) & (wide_o[:, :, 1] > 130) & (wide_o[:, :, 2] > 160))
                )
                if coin_o <= 0.005 and gem_o <= 0.008:
                    o_candidates.append((oarea, cx_ob, cy_ob, gy1_o))
        o_candidates.sort(key=lambda item: item[0], reverse=True)
        ocr_ctx = _get_ocr_engine()
        for _, cx_ob, cy_ob, gy1_o in o_candidates:
            ok_o, ocr_o = verify_button_ocr(img_bgr, cy_ob)
            if not (ok_o and ocr_o):
                continue
            norm_o = unicodedata.normalize("NFD", ocr_o.lower())
            norm_o = "".join(ch for ch in norm_o if unicodedata.category(ch) != "Mn").replace("đ", "d")
            norm_o = " ".join(re.sub(r"[^a-z0-9\s]", " ", norm_o).split())
            if re.search(r"\b\d{2,}\b", norm_o) or "bo cuoc" in norm_o:
                continue
            if not any(k in norm_o for k in ("tiep tuc", "tiep theo", "tiep t", "nhan", "choi ngay", "choi tiep", "bat dau", "dong", "ok")):
                continue
            # Khóa ngữ cảnh phía trên nút: tuyệt đối chặn nếu thông báo nhắc đến Xu / Kim cương / Mua / Bỏ cuộc / Quảng cáo
            ctx_safe = True
            if ocr_ctx is not None:
                ctx_y1 = int(h * 0.48)
                ctx_y2 = max(ctx_y1 + 20, gy1_o - 6)
                try:
                    res_ctx, _ = ocr_ctx(img_bgr[ctx_y1:ctx_y2, int(w * 0.05):int(w * 0.95)])
                except Exception:
                    res_ctx = None
                if res_ctx:
                    ctx_raw = " ".join(str(it[1]) for it in res_ctx if len(it) >= 2)
                    ctx_norm = unicodedata.normalize("NFD", ctx_raw.lower())
                    ctx_norm = "".join(ch for ch in ctx_norm if unicodedata.category(ch) != "Mn").replace("đ", "d")
                    ctx_norm = " ".join(re.sub(r"[^a-z0-9\s]", " ", ctx_norm).split())
                    if any(b in ctx_norm for b in ("xu", "kim cuong", "mua", "them luot", "quang cao", "bo cuoc", "nap")):
                        ctx_safe = False
            if ctx_safe:
                return cx_ob, cy_ob, f"Tiếp tục (Popup ăn mừng) [OCR: {ocr_o}]"
        return None

    # 3) Popup "Thêm Lượt Di Chuyển" (BẮT BUỘC kiểm tra TRƯỚC nút cam để không bấm nhầm mua Xu!)
    # Hỗ trợ cả bản 3 nút (trái cam Xu, phải xanh QC, dưới xanh Bỏ Cuộc tim vỡ)
    # và bản 2 nút (trên cam 500 Xu full-width, dưới xanh Bỏ Cuộc tim vỡ).
    bot_btn = hsv[int(h * 0.625):int(h * 0.675), int(w * 0.31):int(w * 0.69)]
    bot_blue = float(np.mean((bot_btn[:, :, 0] >= 90) & (bot_btn[:, :, 0] <= 112) & (bot_btn[:, :, 1] > 130) & (bot_btn[:, :, 2] > 160)))
    bot_heart_red = float(np.mean(((bot_btn[:, :, 0] <= 10) | (bot_btn[:, :, 0] >= 168)) & (bot_btn[:, :, 1] > 130) & (bot_btn[:, :, 2] > 150)))
    if bot_blue >= 0.50 and bot_heart_red >= 0.025:
        top_btn = hsv[int(h * 0.525):int(h * 0.605), int(w * 0.15):int(w * 0.85)]
        left_btn = hsv[int(h * 0.525):int(h * 0.585), int(w * 0.15):int(w * 0.46)]
        right_btn = hsv[int(h * 0.525):int(h * 0.585), int(w * 0.53):int(w * 0.85)]
        top_orange = float(np.mean((top_btn[:, :, 0] <= 15) & (top_btn[:, :, 1] > 140) & (top_btn[:, :, 2] > 180)))
        left_orange = float(np.mean((left_btn[:, :, 0] <= 15) & (left_btn[:, :, 1] > 140) & (left_btn[:, :, 2] > 180)))
        right_blue = float(np.mean((right_btn[:, :, 0] >= 90) & (right_btn[:, :, 0] <= 112) & (right_btn[:, :, 1] > 130) & (right_btn[:, :, 2] > 160)))
        if top_orange >= 0.40 or (left_orange >= 0.45 and right_blue >= 0.40):
            return int(w * 0.5), int(h * 0.65), "Bỏ Cuộc (Hết lượt - không tiêu Xu)"

    # 4) Quét dọc tìm nút cam đỏ an toàn (Chơi lại / Cấp độ tiếp theo / Chơi ngay / Tiếp tục / Nhận) từ y=52% đến 78%
    best_btn = None
    for y_pct in range(52, 79, 2):
        cy = int(h * (y_pct / 100.0))
        btn = hsv[cy - 22:cy + 22, int(w * 0.28):int(w * 0.72)]
        orange_ratio = float(np.mean((btn[:, :, 0] <= 12) & (btn[:, :, 1] > 140) & (btn[:, :, 2] > 200)))
        # Chặn cứng nếu trên mặt nút (vùng rộng) có icon đồng xu vàng (Shopee Xu) hoặc kim cương xanh
        wide = hsv[max(0, cy - 36):min(h, cy + 36), int(w * 0.18):int(w * 0.82)]
        coin_ratio = float(
            np.mean((wide[:, :, 0] >= 20) & (wide[:, :, 0] <= 35) & (wide[:, :, 1] > 170) & (wide[:, :, 2] > 190))
        )
        gem_ratio = float(
            np.mean((wide[:, :, 0] >= 90) & (wide[:, :, 0] <= 115) & (wide[:, :, 1] > 130) & (wide[:, :, 2] > 160))
        )
        if coin_ratio > 0.005 or gem_ratio > 0.008:
            continue
        if orange_ratio >= 0.45:
            if best_btn is None or orange_ratio > best_btn[0]:
                if y_pct <= 57:
                    label = "Chơi lại"
                elif y_pct <= 68:
                    label = "Cấp độ tiếp theo"
                else:
                    label = "Chơi ngay / Tiếp tục"
                best_btn = (orange_ratio, int(w * 0.5), cy, label)

    if best_btn is not None:
        ok_ocr, ocr_text = verify_button_ocr(img_bgr, best_btn[2])
        if not ok_ocr:
            return None
        base_label = best_btn[3]
        if ocr_text:
            norm_ocr = unicodedata.normalize("NFD", ocr_text.lower())
            norm_ocr = "".join(ch for ch in norm_ocr if unicodedata.category(ch) != "Mn").replace("đ", "d")
            if "tiep theo" in norm_ocr or "cap do" in norm_ocr:
                base_label = "Cấp độ tiếp theo"
            elif "choi lai" in norm_ocr or "thu lai" in norm_ocr:
                base_label = "Chơi lại"
        lbl = f"{base_label} [OCR: {ocr_text}]" if ocr_text else base_label
        return best_btn[1], best_btn[2], lbl

    return None


def roi_signature(img_bgr: np.ndarray, roi: Tuple[int, int, int, int]) -> np.ndarray:
    x0, y0, w, h = roi
    crop = img_bgr[y0:y0 + h, x0:x0 + w]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (96, 96)).astype(np.float32)


def cell_bgr_signature(
    img_bgr: np.ndarray,
    roi: Tuple[int, int, int, int],
    rows: int,
    cols: int,
) -> np.ndarray:
    """Tính màu BGR trung bình vùng lõi 50% của từng ô (rows x cols x 3) để phát hiện đổi bàn cờ chính xác."""
    x0, y0, w, h = roi
    cw, ch = w / float(cols), h / float(rows)
    out = np.zeros((rows, cols, 3), dtype=np.float32)
    H, W = img_bgr.shape[:2]
    for r in range(rows):
        py1 = max(0, min(H - 1, int(y0 + (r + 0.25) * ch)))
        py2 = max(py1 + 1, min(H, int(y0 + (r + 0.75) * ch)))
        for c in range(cols):
            px1 = max(0, min(W - 1, int(x0 + (c + 0.25) * cw)))
            px2 = max(px1 + 1, min(W, int(x0 + (c + 0.75) * cw)))
            patch = img_bgr[py1:py2, px1:px2]
            if patch.size > 0:
                out[r, c] = np.mean(patch, axis=(0, 1))
    return out


def has_board_changed(
    prev_roi_sig: np.ndarray,
    curr_roi_sig: np.ndarray,
    prev_cell_bgr: Optional[np.ndarray],
    curr_cell_bgr: Optional[np.ndarray],
    last_action: Optional[Tuple[str, Tuple[int, int], Tuple[int, int]]] = None,
) -> Tuple[bool, float, int, float]:
    """
    Kiểm chứng nước đánh có thực sự làm đổi bàn cờ không.
    Khắc phục lỗi false-fail của grayscale global mean (diff < 3.5) khi ăn cụm 3 ở hàng trên
    chỉ đổi 3..6/72 ô (gray diff ~0.8..3.3 nhưng per-cell BGR lõi đổi 35..150+).
    Trả về: (changed, gray_diff, changed_cells, max_cell_bgr_diff)
    """
    gray_diff = float(np.mean(np.abs(curr_roi_sig - prev_roi_sig)))
    changed_cells = 0
    max_cell_diff = 0.0
    action_cell_changed = False

    has_cell_cmp = (
        prev_cell_bgr is not None
        and curr_cell_bgr is not None
        and prev_cell_bgr.shape == curr_cell_bgr.shape
    )
    if has_cell_cmp:
        cell_diffs = np.mean(np.abs(curr_cell_bgr - prev_cell_bgr), axis=2)
        max_cell_diff = float(np.max(cell_diffs)) if cell_diffs.size > 0 else 0.0
        changed_cells = int(np.sum(cell_diffs >= 24.0))
        if last_action is not None and last_action[0] == "swipe":
            _, p1, p2 = last_action
            rr, cc = cell_diffs.shape
            for pr, pc in (p1, p2):
                if 0 <= pr < rr and 0 <= pc < cc and float(cell_diffs[pr, pc]) >= 28.0:
                    action_cell_changed = True
                    break
        changed = (
            changed_cells >= 2
            or (changed_cells >= 1 and action_cell_changed and max_cell_diff >= 35.0)
            or (gray_diff >= 8.0 and max_cell_diff >= 18.0)
        )
    else:
        changed = gray_diff >= 4.5
    return changed, gray_diff, changed_cells, max_cell_diff


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    parser = argparse.ArgumentParser(description="Shopee Candy Bot v5 (Auto-Grid + Special Candies + Self-Learning)")
    parser.add_argument("--serial", default=None)
    parser.add_argument("--min-delay", type=float, default=1.5)
    parser.add_argument("--max-delay", type=float, default=2.8)
    parser.add_argument("--misplay", type=float, default=0.0)
    parser.add_argument("--max-stuck", type=int, default=12)
    parser.add_argument("--max-moves", type=int, default=0)
    parser.add_argument("--auto-next", dest="auto_next", action="store_true", default=True)
    parser.add_argument("--no-auto-next", dest="auto_next", action="store_false")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    serial = detect_adb_device(args.serial)
    learner = MistakeLearner(MEMORY_PATH)
    print(f"[INFO] Kết nối ADB: {serial} | Bot v5 (Auto-Grid + Special Candies + Self-Learning)", flush=True)
    print(f"[MEM] Đã nạp bộ nhớ lỗi: {learner.data.get('total_learned', 0)} lần học, {len(learner.data.get('false_specials', []))} mẫu false_special.", flush=True)

    roi: Tuple[int, int, int, int] = (17, 372, 685, 690)
    rows, cols = 9, 9
    need_redetect = True

    stuck_count = 0
    next_stuck_count = 0
    last_next_sig: Optional[np.ndarray] = None
    move_idx = 0
    levels_cleared = 0

    prev_roi_sig: Optional[np.ndarray] = None
    prev_cell_bgr: Optional[np.ndarray] = None
    last_real_action: Optional[Tuple[str, Tuple[int, int], Tuple[int, int]]] = None
    last_cell_hsv: Optional[Tuple[float, float, float]] = None
    last_special_kind: Optional[str] = None
    last_special_patch: Optional[np.ndarray] = None

    try:
        while True:
            img = grab_screen(serial)

            # 1) Kiểm tra màn hình popup / menu chờ trước (tuyệt đối không quét kẹo khi có popup che!)
            if args.auto_next:
                nxt = detect_safe_next_button(img)
                if nxt is not None:
                    bx, by, label = nxt
                    full_sig = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (96, 96)).astype(np.float32)
                    if last_next_sig is not None and float(np.mean(np.abs(full_sig - last_next_sig))) < 3.0:
                        next_stuck_count += 1
                    else:
                        next_stuck_count = 1
                    last_next_sig = full_sig
                    if next_stuck_count >= 6:
                        emit_javis_alert("auto_next_stuck", img, roi, rows, cols, learner.consecutive_fails, levels_cleared, move_idx)
                        print(f"[STOP] Tự dừng an toàn vì bấm '{label}' {next_stuck_count} lần không đổi màn hình.", flush=True)
                        break
                    jx, jy = random.randint(-12, 12), random.randint(-8, 8)
                    print(f"[AUTO-NEXT] Phát hiện '{label}' -> bấm ({bx+jx}, {by+jy})", flush=True)
                    if not args.dry_run:
                        adb_tap(serial, bx + jx, by + jy)
                    if "tiếp theo" in label.lower() or "tiep theo" in label.lower():
                        levels_cleared += 1
                        print(f"[LEVEL++] Đã qua màn #{levels_cleared}! Sẽ tự đo lại lưới màn mới...", flush=True)
                    need_redetect = True
                    prev_roi_sig = None
                    prev_cell_bgr = None
                    last_real_action = None
                    learner.on_board_changed()
                    stuck_count = 0
                    time.sleep(random.uniform(2.5, 3.6))
                    continue
                else:
                    next_stuck_count = 0
                    last_next_sig = None

            if is_modal_open(img):
                stuck_count += 1
                print(f"[MODAL] Đang có popup/menu che bàn cờ ({stuck_count}/{args.max_stuck}) - không vuốt kẹo.", flush=True)
                if stuck_count >= args.max_stuck:
                    emit_javis_alert("popup_or_defeat_modal", img, roi, rows, cols, learner.consecutive_fails, levels_cleared, move_idx)
                    print(f"[STOP] Tự dừng an toàn vì popup lạ chưa xử lý (đã qua {levels_cleared} màn).", flush=True)
                    break
                time.sleep(2.0)
                continue

            # 2) Tự động đo lại lưới nếu vừa sang màn mới hoặc mới học thấy lỗi liên tiếp
            if need_redetect:
                det = auto_detect_grid(img)
                if det is not None:
                    new_roi, new_rows, new_cols = det
                    if (new_rows, new_cols) != (rows, cols) or max(abs(a - b) for a, b in zip(new_roi, roi)) > 12:
                        prev_cell_bgr = None
                    roi, rows, cols = new_roi, new_rows, new_cols
                    print(f"[AUTO-GRID] Phát hiện lưới {rows}x{cols} | ROI={roi}", flush=True)
                    need_redetect = False
                else:
                    print("[AUTO-GRID] Chưa rõ khung bàn cờ, giữ tạm cấu hình hiện tại.", flush=True)

            # 3) Kiểm chứng nước đánh trước đó (Self-Learning v5.9: per-cell BGR + grayscale fallback!)
            curr_sig = roi_signature(img, roi)
            curr_cell_bgr = cell_bgr_signature(img, roi, rows, cols)
            if prev_roi_sig is not None and last_real_action is not None:
                changed, diff, changed_cells, max_cell_diff = has_board_changed(
                    prev_roi_sig,
                    curr_sig,
                    prev_cell_bgr,
                    curr_cell_bgr,
                    last_real_action,
                )
                if not changed:
                    learner.record_failed_action(
                        last_real_action,
                        last_cell_hsv,
                        is_special_move=(last_special_kind is not None),
                    )
                    print(
                        f"[LEARN] Nước {last_real_action} KHÔNG làm đổi bàn cờ "
                        f"(diff={diff:.2f}, cells={changed_cells}, maxBGR={max_cell_diff:.1f}) -> "
                        f"đã ghi nhớ né lỗi (fail liên tiếp={learner.consecutive_fails}, tổng đã học={learner.data['total_learned']}, false_specials={len(learner.data.get('false_specials', []))})",
                        flush=True,
                    )
                    if learner.consecutive_fails >= 3:
                        print("[LEARN] Sai >= 3 lần liên tiếp -> tự đo lại kích thước lưới (Auto-Grid)!", flush=True)
                        det = auto_detect_grid(img)
                        if det is not None:
                            roi, rows, cols = det
                            curr_sig = roi_signature(img, roi)
                            curr_cell_bgr = cell_bgr_signature(img, roi, rows, cols)
                            print(f"[AUTO-GRID] Phát hiện lưới {rows}x{cols} | ROI={roi}", flush=True)
                            need_redetect = False
                        else:
                            need_redetect = True
                    if learner.consecutive_fails > 0 and learner.consecutive_fails % 5 == 0:
                        emit_javis_alert(
                            f"consecutive_fails_{learner.consecutive_fails}",
                            img, roi, rows, cols, learner.consecutive_fails, levels_cleared, move_idx,
                        )
                else:
                    if last_special_kind is not None:
                        learner.record_verified_special(last_special_kind, last_cell_hsv, last_special_patch)
                    learner.on_board_changed()
            last_real_action = None
            last_cell_hsv = None
            last_special_kind = None
            last_special_patch = None

            # 4) Đọc màu mục tiêu (trái) + số lượt còn lại (phải) + nhận diện bàn cờ & chọn nước tối ưu
            target_colors = detect_mission_target_colors(img)
            low_moves = detect_low_moves(img)
            grid, ice_bg, locked, centers, sigs = parse_board(img, roi, rows, cols, learner)
            good_moves, bad_moves = find_moves(
                grid,
                ice_bg,
                learner.blocked_actions,
                target_colors,
                low_moves,
                locked,
                force_special=(learner.consecutive_fails >= 2),
            )

            if not good_moves:
                stuck_count += 1
                print(f"[WAIT] Không thấy nước ăn ({stuck_count}/{args.max_stuck}) - đang rơi kẹo / chuyển màn / popup.", flush=True)
                if stuck_count == 2:
                    need_redetect = True
                    # Fix C1: chỉ xóa blocked_actions nếu không đang rơi vào vòng lặp fail liên tiếp
                    if learner.consecutive_fails < 3:
                        learner.blocked_actions.clear()
                if stuck_count >= args.max_stuck:
                    emit_javis_alert("no_moves_stuck_or_lost", img, roi, rows, cols, learner.consecutive_fails, levels_cleared, move_idx)
                    print(f"[STOP] Tự dừng an toàn (đã qua {levels_cleared} màn, đánh {move_idx} nước).", flush=True)
                    break
            else:
                stuck_count = 0
                move_idx += 1

                if bad_moves and random.random() < args.misplay:
                    p1, p2 = random.choice(bad_moves)
                    print(f"[#{move_idx} MISPLAY {args.misplay*100:.0f}%] Vuốt nhầm {p1} -> {p2}", flush=True)
                    if not args.dry_run:
                        x1, y1 = centers[p1[0]][p1[1]]
                        x2, y2 = centers[p2[0]][p2[1]]
                        adb_swipe(
                            serial,
                            x1 + random.randint(-7, 7), y1 + random.randint(-7, 7),
                            x2 + random.randint(-7, 7), y2 + random.randint(-7, 7),
                            random.randint(180, 300),
                        )
                    prev_roi_sig = None  # Không coi misplay cố ý là lỗi cần học
                    prev_cell_bgr = None
                else:
                    top_pool = (
                        good_moves[:2]
                        if len(good_moves) >= 2 and good_moves[0][0] - good_moves[1][0] <= 5
                        else good_moves[:1]
                    )
                    score, act, p1, p2, desc = random.choice(top_pool)
                    if act == "tap":
                        print(f"[#{move_idx} SPECIAL-TAP] Chạm đúp {p1} | điểm={score:.1f} | {desc}", flush=True)
                    else:
                        print(f"[#{move_idx} MOVE] {p1} -> {p2} | điểm={score:.1f} | {desc}", flush=True)

                    if not args.dry_run:
                        x1, y1 = centers[p1[0]][p1[1]]
                        if act == "tap":
                            jx, jy = random.randint(-6, 6), random.randint(-6, 6)
                            adb_double_tap(serial, x1 + jx, y1 + jy)
                        else:
                            x2, y2 = centers[p2[0]][p2[1]]
                            adb_swipe(
                                serial,
                                x1 + random.randint(-7, 7), y1 + random.randint(-7, 7),
                                x2 + random.randint(-7, 7), y2 + random.randint(-7, 7),
                                random.randint(180, 300),
                            )
                        prev_roi_sig = curr_sig
                        prev_cell_bgr = curr_cell_bgr
                        last_real_action = (act, p1, p2)
                        v1_cell = int(grid[p1[0], p1[1]])
                        v2_cell = int(grid[p2[0], p2[1]])
                        if v1_cell == SPECIAL_RAINBOW or v2_cell == SPECIAL_RAINBOW:
                            sp_pos = p1 if v1_cell == SPECIAL_RAINBOW else p2
                            last_special_kind = "rainbow"
                            last_cell_hsv = sigs[sp_pos[0]][sp_pos[1]]
                            sx, sy = centers[sp_pos[0]][sp_pos[1]]
                            last_special_patch = img[max(0, sy - 24):sy + 24, max(0, sx - 24):sx + 24].copy()
                        elif act == "tap" or v1_cell == SPECIAL_PURPLE or v2_cell == SPECIAL_PURPLE:
                            sp_pos = p1 if (act == "tap" or v1_cell == SPECIAL_PURPLE) else p2
                            last_special_kind = "purple"
                            last_cell_hsv = sigs[sp_pos[0]][sp_pos[1]]
                            sx, sy = centers[sp_pos[0]][sp_pos[1]]
                            last_special_patch = img[max(0, sy - 24):sy + 24, max(0, sx - 24):sx + 24].copy()
                        else:
                            last_special_kind = None
                            last_cell_hsv = sigs[p1[0]][p1[1]]
                            last_special_patch = None

            if args.max_moves > 0 and move_idx >= args.max_moves:
                print(f"[DONE] Hoàn thành {move_idx} nước theo giới hạn --max-moves.", flush=True)
                break

            time.sleep(random.uniform(args.min_delay, args.max_delay))

    except KeyboardInterrupt:
        print("\n[STOP] Đã dừng bằng Ctrl+C.", flush=True)


if __name__ == "__main__":
    main()
