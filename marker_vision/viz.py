"""Figures for the README."""

from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .camera import Camera, marker_pose, range_bearing  # noqa: E402
from .detect import detect  # noqa: E402
from .render import Effects, render_markers  # noqa: E402


def sample_detection(cam: Camera, side_m: float, out: Path, rng) -> None:
    """Three markers at different distances, with detected outlines and 3D axes."""
    markers = [(3, marker_pose(1.4, np.deg2rad(25), -0.45, 0.05)),
               (11, marker_pose(2.6, np.deg2rad(-35), 0.55, -0.1)),
               (21, marker_pose(4.5, np.deg2rad(10), 0.1, 0.15))]
    img = render_markers(cam, markers, side_m, Effects(blur_sigma=0.6, noise_std=3), rng)
    vis = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    truth = {mid: range_bearing(p.t) for mid, p in markers}
    for d in detect(img, cam, side_m):
        cv2.polylines(vis, [d.corners.astype(np.int32).reshape(-1, 1, 2)], True, (0, 200, 0), 2)
        cv2.drawFrameAxes(vis, cam.K, cam.dist, d.rvec, d.tvec, side_m * 0.6, 2)
        gr, gb = truth[d.marker_id]
        x, y = d.corners[:, 0].min(), d.corners[:, 1].min() - 34
        cv2.putText(vis, f"id {d.marker_id}: {d.range:.2f} m, {np.degrees(d.bearing):+.1f} deg",
                    (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (20, 20, 220), 1, cv2.LINE_AA)
        cv2.putText(vis, f"truth: {gr:.2f} m, {np.degrees(gb):+.1f} deg",
                    (int(x), int(y) + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (90, 90, 90), 1, cv2.LINE_AA)
    cv2.imwrite(str(out), vis)


def plot_accuracy(rows, model, bias_c, out: Path, ekf_sigma_r=0.10, ekf_sigma_b_deg=3.0) -> None:
    d = np.array([r["distance_m"] for r in rows])
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    ax = axes[0]
    for r in rows:
        e = np.array(r["range_errors"]) * 100
        ax.scatter(np.full(len(e), r["distance_m"]) + np.random.default_rng(0).uniform(-0.08, 0.08, len(e)),
                   e, s=6, alpha=0.35, color="#1f77b4")
    dd = np.linspace(d.min(), d.max(), 100)
    sig = model["sigma_r_b_per_m"] * dd ** 2 * 100
    bias = bias_c * dd ** 2 * 100
    ax.plot(d, [r["range_bias_m"] * 100 for r in rows], "o", color="#d62728", ms=4, label="mean error (bias)")
    ax.plot(dd, bias, "-", color="#d62728", lw=1.2, label=f"bias fit: {bias_c*100:.2f} d^2 cm")
    ax.plot(dd, bias + 2 * sig, "k--", lw=1, label="bias +/- 2 sigma")
    ax.plot(dd, bias - 2 * sig, "k--", lw=1)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xlabel("distance [m]"); ax.set_ylabel("range error [cm]"); ax.set_title("Range error")
    ax.legend(fontsize=8)

    ax = axes[1]
    ax.plot(d, [r["range_std_m"] * 100 for r in rows], "o-", label="measured sigma_r")
    ax.plot(dd, sig, "k--", lw=1, label=f"fit: {model['sigma_r_b_per_m']*100:.2f} d^2 cm")
    ax.axhline(ekf_sigma_r * 100, color="#d62728", lw=1, label=f"EKF assumption ({ekf_sigma_r*100:.0f} cm)")
    ax.set_xlabel("distance [m]"); ax.set_ylabel("sigma [cm]"); ax.set_title("Range noise model")
    ax.legend(fontsize=8)

    ax = axes[2]
    ax.plot(d, [r["bearing_std_deg"] for r in rows], "o-", color="#9467bd", label="measured sigma_b")
    ax.axhline(ekf_sigma_b_deg, color="#d62728", lw=1, label=f"EKF assumption ({ekf_sigma_b_deg:.0f} deg)")
    ax.set_yscale("log"); ax.set_xlabel("distance [m]"); ax.set_ylabel("sigma [deg]"); ax.set_title("Bearing noise")
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out, dpi=120); plt.close(fig)


def plot_robustness(rob, angle_rows, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    rate = np.array(rob["detection_rate"]) * 100
    ax = axes[0]
    im = ax.imshow(rate, origin="lower", cmap="viridis", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(len(rob["noises"])), rob["noises"]); ax.set_yticks(range(len(rob["blurs"])), rob["blurs"])
    ax.set_xlabel("sensor noise std [grey levels]"); ax.set_ylabel("blur sigma [px]")
    ax.set_title("Detection rate at 3 m [%]")
    for i in range(rate.shape[0]):
        for j in range(rate.shape[1]):
            ax.text(j, i, f"{rate[i, j]:.0f}", ha="center", va="center", fontsize=8,
                    color="white" if rate[i, j] < 60 else "black")
    fig.colorbar(im, ax=ax)
    ax = axes[1]
    y = [r["yaw_deg"] for r in angle_rows]
    ax.plot(y, [r["detection_rate"] * 100 for r in angle_rows], "o-", label="detection rate [%]")
    ax2 = ax.twinx()
    ax2.plot(y, [r["range_rmse_m"] * 100 for r in angle_rows], "s--", color="#d62728", label="range RMSE [cm]")
    ax.set_xlabel("marker yaw relative to camera [deg]"); ax.set_ylabel("detection rate [%]")
    ax2.set_ylabel("range RMSE [cm]", color="#d62728"); ax.set_title("Viewing angle at 2 m")
    ax.set_ylim(0, 105)
    fig.tight_layout(); fig.savefig(out, dpi=120); plt.close(fig)


def plot_calibration(rows, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    n = [r["views"] for r in rows]
    ax.plot(n, [r["fx_error_pct"] for r in rows], "o-", label="focal length error [%]")
    ax.plot(n, [r["cx_error_px"] for r in rows], "s-", label="principal point error [px]")
    ax.set_xlabel("checkerboard views"); ax.set_title("Calibration accuracy vs number of views")
    ax.legend(); fig.tight_layout(); fig.savefig(out, dpi=120); plt.close(fig)


def plot_correction(rows, out: Path) -> None:
    d = np.array([r["distance_m"] for r in rows])
    fig, ax = plt.subplots(figsize=(6.5, 4))
    w = 0.35
    ax.bar(d - w / 2, [r["rmse_raw_m"] * 100 for r in rows], w, label="raw")
    ax.bar(d + w / 2, [r["rmse_corrected_m"] * 100 for r in rows], w, label="bias-corrected")
    ax.set_xlabel("distance [m]"); ax.set_ylabel("range RMSE [cm]")
    ax.set_title("Bias correction on held-out samples"); ax.legend()
    fig.tight_layout(); fig.savefig(out, dpi=120); plt.close(fig)
