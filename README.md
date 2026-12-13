# Autonomous Android Vision Agent (Zero-Token CV Automation)

A local, zero-token Android UI & Match-3 game automation engine built with **Python**, **ADB**, **OpenCV**, and **RapidOCR**. Designed around a production-oriented **Fail-Safe & Alert-Driven Self-Healing** architecture instead of expensive per-move LLM calls.

## Key Engineering Highlights

- **Zero-Token Real-Time Execution:** Runs 100% locally using classical Computer Vision (`OpenCV`) and offline OCR (`RapidOCR`). No cloud API or LLM tokens are consumed during normal operation.
- **Dynamic Grid Detection (`auto_detect_grid`):** Automatically recalibrates board geometry across varying layouts (8x8, 9x8, 9x9, chamfered corners, Boss backgrounds) when consecutive move failures occur.
- **Per-Cell BGR Signature Verification (`cell_bgr_signature`):** Eliminates false-fail move detection caused by low global grayscale deltas by comparing core 50% BGR color signatures per cell.
- **Multi-Layer Safety Guardrails:** Hard-coded OCR + color filters strictly block any button or popup involving real-currency/resource spending or forced ads (`xu`, `mua`, `kim cuong`, `nap`, `quang cao`, `them luot`).
- **Fail-Safe Snapshot Alerting:** Detects stuck loops or unrecognized modals, halts safely, and exports `bot_alert.json` + `alert_screen.png` for inspection.
- **Visual Regression Pipeline:** Every threshold or UI handler patch is validated against historical failure snapshots before redeployment.

## Architecture Overview

```text
Android Device (ADB)
   │  screencap / swipe / tap
   ▼
OpenCV + RapidOCR Engine (0-token local loop)
   ├── Dynamic Auto-Grid & Cell BGR Signature
   ├── Strategic Move Selector
   ├── Safe UI / Popup / Tutorial Handler (Hard OCR Guardrail)
   └── Fail-Safe Monitor ──► bot_alert.json + alert_screen.png
```

## Requirements

- Python 3.10+
- Android Debug Bridge (`adb`) in `PATH` with USB or Wireless debugging enabled
- Python packages:
  ```bash
  pip install -r requirements.txt
  ```

## Usage

```bash
python shopee_candy_bot.py --auto-next --misplay 0
```

## License

MIT
