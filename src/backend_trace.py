
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw without a window so Streamlit's worker thread is safe
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.risk_engine import label_of, show_answer  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
LIVE_DIR = ROOT / "reports" / "live"
ENABLED = os.environ.get("DRE_BACKEND_VIEW", "1") == "1"
OPEN_WINDOW = os.environ.get("DRE_POPUP", "1") == "1"
OPEN_IN_VSCODE = os.environ.get("DRE_VSCODE", "0") == "1"


def waterfall_figure(payload):
    """The SHAP waterfall for one assessment. The browser page and the backend both call this."""
    import shap

    cols = list(payload["answers"])
    base = {c: (0 if payload["answers"][c] == "?" else payload["answers"][c]) for c in cols}
    exp = shap.Explanation(
        values=np.array([payload["shap_all"][c] for c in cols], dtype=float),
        base_values=float(payload["base_value"]),
        data=np.array([base[c] for c in cols], dtype=float),
        feature_names=cols,
    )
    plt.figure()
    shap.plots.waterfall(exp, max_display=10, show=False)
    return plt.gcf()


def text_waterfall(payload, top=10, width=24):
    """A plain-text waterfall that prints in any terminal (ASCII only)."""
    contrib = payload["shap_all"]
    items = sorted(contrib.items(), key=lambda kv: -abs(kv[1]))
    shown, rest = items[:top], sum(v for _, v in items[top:])
    scale = max(abs(v) for _, v in items) or 1.0
    base = float(payload["base_value"])
    fx = base + sum(contrib.values())

    lines = [f"  base value E[f(X)] = {base:+.3f}  (log-odds, average over the training data)",
             f"  {'feature = answer':<38}{'SHAP':>8}   {'lowers':>{width}}|raises"]
    for name, v in shown:
        n = max(1, int(round(abs(v) / scale * width)))
        left = ("-" * n).rjust(width) if v < 0 else " " * width
        right = ("#" * n).ljust(width) if v > 0 else " " * width
        text = f"{name} = {show_answer(name, payload['answers'][name])}"
        lines.append(f"  {text[:38]:<38}{v:>+8.3f}   {left}|{right}")
    lines.append(f"  {'other features combined':<38}{rest:>+8.3f}")
    lines.append(f"  f(x) = {fx:+.3f}  (raw model score before calibration)")
    return "\n".join(lines)


def _open_window(png):
    code = (
        "import sys, matplotlib; matplotlib.use('TkAgg');"
        "import matplotlib.pyplot as plt, matplotlib.image as mpimg;"
        "img = mpimg.imread(sys.argv[1]);"
        "fig = plt.figure(figsize=(9, 6));"
        "fig.canvas.manager.set_window_title('Backend view: SHAP waterfall');"
        "plt.imshow(img); plt.axis('off'); plt.tight_layout(); plt.show()"
    )
    subprocess.Popen([sys.executable, "-c", code, str(png)])


def trace_result(payload):
    """Print and save what the backend computed. Never raises, so it cannot break the app."""
    if not ENABLED:
        return None
    try:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        LIVE_DIR.mkdir(parents=True, exist_ok=True)
        lo, hi = payload["low"], payload["high"]
        est = f"{payload['point'] * 100:.1f}%" if abs(hi - lo) < 1e-9 else f"{lo * 100:.1f}% to {hi * 100:.1f}%"

        out = [
            "",
            "=" * 78,
            f"[backend] result requested from the browser at {datetime.now():%Y-%m-%d %H:%M:%S}",
            "=" * 78,
            "Answers received from the frontend:",
        ]
        for name, value in payload["answers"].items():
            out.append(f"  {label_of(name)[:52]:<52} {show_answer(name, value)}")
        out += [
            "",
            f"Calibrated estimate : {est}",
            f"Category            : {payload['category']}  (screening threshold {payload['threshold'] * 100:.1f}%)",
            f"Percentile          : higher than {payload['percentile']:.0f}% of {payload['n_test']:,} test respondents",
            "",
            "SHAP contributions (waterfall, text version):",
            text_waterfall(payload),
        ]

        png = LIVE_DIR / f"waterfall_{stamp}.png"
        fig = waterfall_figure(payload)
        fig.savefig(png, dpi=200, bbox_inches="tight")
        fig.savefig(LIVE_DIR / "latest_waterfall.png", dpi=200, bbox_inches="tight")
        plt.close(fig)
        (LIVE_DIR / "latest_result.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        out += ["", f"Waterfall image saved to: {png}", "=" * 78]
        print("\n".join(out), flush=True)

        if OPEN_IN_VSCODE:
            subprocess.Popen(f'code -r "{png}"', shell=True)
        if OPEN_WINDOW:
            _open_window(png)
        return png
    except Exception as exc:  # the backend view is a diagnostic aid, so it must never stop the app
        print(f"[backend] could not write the backend view: {exc}", flush=True)
        return None
