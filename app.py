# ============================================================
# app.py — ALIYA Wafer Inspection Server
# ============================================================
# Every classification is automatically stamped into an Excel
# log file (classification_log.xlsx) saved in the same folder
# as this script.  Open that file in Excel at any time — new
# rows appear each time you classify an image.
#
# New routes added:
#   GET  /export_log   → download a timestamped copy as .xlsx
#   POST /clear_log    → wipe the log (creates fresh file)
#   GET  /log_count    → returns {"count": N}
# ============================================================

from flask import Flask, request, jsonify, render_template, send_file
from flask_cors import CORS
import base64
import os
import threading
from datetime import datetime

from classifier import classify_image, _model_loaded, MODEL_PATH, CLASS_NAMES

# ── openpyxl (pip install openpyxl) ───────────────────────
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

app  = Flask(__name__)
CORS(app)

# ── Excel log file — lives next to app.py ─────────────────
LOG_PATH  = os.path.join(os.path.dirname(__file__), "classification_log.xlsx")
_log_lock = threading.Lock()   # ensures one write at a time

# ── Colour palette ─────────────────────────────────────────
HDR_BG  = "0077CC"
HDR_FG  = "FFFFFF"
ROW_ALT = "EFF6FF"
ROW_NRM = "FFFFFF"
GREEN   = "1A9E4A"
RED     = "D32F2F"
YELLOW  = "C07800"
MUTED   = "6B7C93"
DARK    = "1A2332"

CLS_STYLE = {
    "scratch":      ("E8F5EE", GREEN),
    "misalignedlr": ("FFFDE7", YELLOW),
    "misalignedtb": ("FFEBEE", RED),
}

# ── Helpers ────────────────────────────────────────────────
def _side(c="D0D7DE"):
    return Side(style="thin", color=c)

def _border(c="D0D7DE"):
    s = _side(c)
    return Border(left=s, right=s, top=s, bottom=s)

def _fill(c):
    return PatternFill("solid", fgColor=c)

def _font(bold=False, size=10, color=DARK):
    return Font(name="Arial", bold=bold, size=size, color=color)

def _align(h="center"):
    return Alignment(horizontal=h, vertical="center")


# ════════════════════════════════════════════════════════════
# LOG FILE — headers & layout
# ════════════════════════════════════════════════════════════
HEADERS    = ["#",  "Date",       "Time",
              "Classification", "Direction",  "Confidence",
              "dx (px)",        "dy (px)",
              "Chip X",         "Chip Y",
              "Model",          "CV Quality"]
COL_WIDTHS = [5,    13,           10,
              18,               24,           15,
              10,               10,
              10,               10,
              16,               12]


def _init_log():
    """Create a fresh workbook with styled header rows."""
    wb = Workbook()
    ws = wb.active
    ws.title = "Classification Log"
    last_col  = get_column_letter(len(HEADERS))

    # Row 1 — Title banner
    ws.merge_cells(f"A1:{last_col}1")
    ws["A1"]           = "ALIYA — Wafer Inspection Classification Log"
    ws["A1"].font      = Font(name="Arial", bold=True, size=14, color=HDR_FG)
    ws["A1"].fill      = _fill(HDR_BG)
    ws["A1"].alignment = _align()
    ws.row_dimensions[1].height = 30

    # Row 2 — Created timestamp
    ws.merge_cells(f"A2:{last_col}2")
    ws["A2"]           = f"Created: {datetime.now().strftime('%Y-%m-%d  %H:%M:%S')}"
    ws["A2"].font      = Font(name="Arial", size=10, color=MUTED)
    ws["A2"].fill      = _fill("F0F6FF")
    ws["A2"].alignment = _align()
    ws.row_dimensions[2].height = 16

    # Row 3 — Spacer
    ws.row_dimensions[3].height = 5

    # Row 4 — Column headers
    for ci, (h, w) in enumerate(zip(HEADERS, COL_WIDTHS), start=1):
        cell           = ws.cell(row=4, column=ci, value=h)
        cell.font      = Font(name="Arial", bold=True, size=10, color=HDR_FG)
        cell.fill      = _fill(HDR_BG)
        cell.alignment = _align()
        cell.border    = _border("1155AA")
        ws.column_dimensions[get_column_letter(ci)].width = w
    ws.row_dimensions[4].height = 22

    ws.freeze_panes    = "A5"                       # freeze above data
    ws.auto_filter.ref = f"A4:{last_col}4"          # filter on headers

    wb.save(LOG_PATH)
    print(f"[log] Initialised log file: {LOG_PATH}")


def _append_row(result):
    """
    Opens classification_log.xlsx, adds one styled row, saves.
    Thread-safe via _log_lock.
    """
    with _log_lock:
        if not os.path.exists(LOG_PATH):
            _init_log()

        wb       = load_workbook(LOG_PATH)
        ws       = wb.active
        next_row = max(ws.max_row + 1, 5)   # data starts at row 5
        row_num  = next_row - 4              # 1-based sequence number

        now     = datetime.now()
        cls_key = result.get("class", "").lower().replace(" ", "")
        cls_bg, cls_fg = CLS_STYLE.get(cls_key, (ROW_NRM, DARK))
        row_bg  = ROW_ALT if row_num % 2 == 0 else ROW_NRM

        values = [
            row_num,
            now.strftime("%Y-%m-%d"),
            now.strftime("%H:%M:%S"),
            result.get("class",           ""),
            result.get("direction",        ""),
            result.get("confidence",       ""),
            result.get("dx",               ""),
            result.get("dy",               ""),
            result.get("disc_x",           ""),
            result.get("disc_y",           ""),
            result.get("model_used",       ""),
            result.get("cv_disc_quality",  ""),
        ]

        for ci, val in enumerate(values, start=1):
            cell           = ws.cell(row=next_row, column=ci, value=val)
            cell.alignment = _align()
            cell.border    = _border()

            if ci == 4:                        # Classification — coloured
                cell.font = Font(name="Arial", bold=True, size=10, color=cls_fg)
                cell.fill = _fill(cls_bg)

            elif ci in (7, 8):                 # dx / dy — red if large
                try:
                    n    = int(val) if val != "" else 0
                    fcol = RED if abs(n) > 25 else GREEN
                    cell.font = Font(name="Arial", bold=True, size=10, color=fcol)
                except Exception:
                    cell.font = _font(size=10)
                cell.fill = _fill(row_bg)

            else:
                cell.font = _font(size=10)
                cell.fill = _fill(row_bg)

        ws.row_dimensions[next_row].height = 18
        wb.save(LOG_PATH)
        print(f"[log] #{row_num}  {result.get('class')}  "
              f"dx:{result.get('dx')}  dy:{result.get('dy')}  "
              f"→ {LOG_PATH}")


# ── Create log on startup if missing ──────────────────────
if not os.path.exists(LOG_PATH):
    _init_log()


# ════════════════════════════════════════════════════════════
# ROUTE 1 — Dashboard
# ════════════════════════════════════════════════════════════
@app.route('/')
def index():
    return render_template('index.html')


# ════════════════════════════════════════════════════════════
# ROUTE 2 — Classify  (auto-stamps the Excel log)
# ════════════════════════════════════════════════════════════
@app.route('/classify', methods=['POST'])
def classify():
    try:
        data      = request.get_json()
        image_data = data.get('image')
        ref_x      = data.get('ref_x',    240)
        ref_y      = data.get('ref_y',    180)
        thresh_lr  = data.get('thresh_lr',  25)
        thresh_tb  = data.get('thresh_tb',  25)

        if not image_data:
            return jsonify({'error': 'No image provided'}), 400

        if ',' in image_data:
            image_data = image_data.split(',')[1]

        image_bytes = base64.b64decode(image_data)

        result = classify_image(
            image_bytes=image_bytes,
            ref_x=ref_x,
            ref_y=ref_y,
            thresh_lr=thresh_lr,
            thresh_tb=thresh_tb
        )

        # ── Stamp the Excel log ─────────────────────────────
        if 'error' not in result:
            try:
                _append_row(result)
            except Exception as log_err:
                # Log errors must never break the classify response
                print(f"[log] WARNING: {log_err}")

        return jsonify(result)

    except Exception as e:
        return jsonify({'error': str(e)}), 500


# ════════════════════════════════════════════════════════════
# ROUTE 3 — Health check
# ════════════════════════════════════════════════════════════
@app.route('/health')
def health():
    log_rows = 0
    if os.path.exists(LOG_PATH):
        try:
            wb       = load_workbook(LOG_PATH, read_only=True)
            ws       = wb.active
            log_rows = max(0, ws.max_row - 4)
            wb.close()
        except Exception:
            pass

    return jsonify({
        'status':       'ok',
        'message':      'Wafer Inspection API is running',
        'model_loaded': _model_loaded,
        'model_file':   os.path.basename(MODEL_PATH),
        'model_type':   'DenseNet-121',
        'classes':      CLASS_NAMES,
        'num_classes':  len(CLASS_NAMES),
        'ai_active':    _model_loaded,
        'log_entries':  log_rows,
        'log_file':     LOG_PATH,
    })


# ════════════════════════════════════════════════════════════
# ROUTE 4 — Download current log as timestamped .xlsx
# ════════════════════════════════════════════════════════════
@app.route('/export_log')
def export_log():
    if not os.path.exists(LOG_PATH):
        return jsonify({'error': 'No log yet — classify at least one image first.'}), 404

    filename = f"ALIYA_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
    return send_file(
        LOG_PATH,
        mimetype='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
        as_attachment=True,
        download_name=filename
    )


# ════════════════════════════════════════════════════════════
# ROUTE 5 — Clear log (resets to blank header)
# ════════════════════════════════════════════════════════════
@app.route('/clear_log', methods=['POST'])
def clear_log():
    _init_log()
    return jsonify({'status': 'cleared', 'message': 'Log has been reset.'})


# ════════════════════════════════════════════════════════════
# ROUTE 6 — Log entry count (for dashboard badge)
# ════════════════════════════════════════════════════════════
@app.route('/log_count')
def log_count():
    count = 0
    if os.path.exists(LOG_PATH):
        try:
            wb    = load_workbook(LOG_PATH, read_only=True)
            count = max(0, wb.active.max_row - 4)
            wb.close()
        except Exception:
            pass
    return jsonify({'count': count})


# ════════════════════════════════════════════════════════════
# Start server
# ════════════════════════════════════════════════════════════
if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)
