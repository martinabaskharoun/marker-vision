#!/usr/bin/env python3
"""Run all experiments and write figures and numbers to results/.

    python run_experiments.py           # full run (about a minute)
    python run_experiments.py --quick   # fewer samples, for a fast check
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from marker_vision import experiments as ex
from marker_vision import viz
from marker_vision.camera import Camera


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", type=Path, default=Path("results"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    cam = Camera()
    k = 4 if args.quick else 1

    print(f"Camera: {cam.width}x{cam.height}, f = {cam.fx:.0f} px, HFOV {cam.hfov_deg:.0f} deg, "
          f"marker {ex.SIDE_M*100:.0f} cm")
    viz.sample_detection(cam, ex.SIDE_M, args.out / "detection_example.png", rng)

    acc = ex.accuracy_vs_distance(cam, rng, n=150 // k)
    model = ex.fit_noise_model(acc)
    bias_c = ex.fit_bias_model(acc)
    model["bias_c_per_m"] = bias_c
    corr = ex.correction_test(cam, rng, bias_c, n=100 // k)
    angle = ex.accuracy_vs_angle(cam, rng, n=40 // k)
    rob = ex.robustness(cam, rng, n=30 // k)
    cal = ex.calibration_vs_views(cam, rng, repeats=max(1, 5 // k))

    viz.plot_accuracy(acc, model, bias_c, args.out / "accuracy.png")
    viz.plot_correction(corr, args.out / "bias_correction.png")
    viz.plot_robustness(rob, angle, args.out / "robustness.png")
    viz.plot_calibration(cal, args.out / "calibration.png")

    summary = {
        "sensor_model": model,
        "accuracy_vs_distance": [{k2: v for k2, v in r.items() if k2 != "range_errors"} for r in acc],
        "bias_correction_test": corr,
        "accuracy_vs_angle": angle,
        "robustness": rob,
        "calibration_vs_views": cal,
    }
    (args.out / "results.json").write_text(json.dumps(summary, indent=2))
    (args.out / "sensor_model.json").write_text(json.dumps(model, indent=2))

    print("\nDistance  detected  range sigma  bearing sigma")
    for r in acc:
        print(f"  {r['distance_m']:4.1f} m   {r['detection_rate']*100:5.0f} %   "
              f"{r['range_std_m']*100:6.2f} cm   {r['bearing_std_deg']:6.3f} deg")
    print(f"\nNoise model: sigma_r = {model['sigma_r_b_per_m']*100:.3f} cm/m^2 * d^2, "
          f"sigma_b = {model['sigma_b_deg']:.3f} deg")
    print(f"Range bias: {bias_c*100:.3f} cm/m^2 * d^2")
    for c in corr:
        print(f"  {c['distance_m']:.0f} m: RMSE {c['rmse_raw_m']*100:5.2f} cm raw -> "
              f"{c['rmse_corrected_m']*100:5.2f} cm corrected")
    print(f"Calibration with {cal[-1]['views']} views: focal length error {cal[-1]['fx_error_pct']:.2f} %, "
          f"reprojection RMS {cal[-1]['rms_px']:.2f} px")
    print(f"Results written to {args.out.resolve()}")


if __name__ == "__main__":
    main()
