import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import open3d as o3d
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import time

from scene import Scene
from scanner import VirtualScanner
from tsdf_map import TSDFMap
from nbv_planner import NBVPlanner
from nbv_sampling import SamplingNBV_Standard

def run_method(name, planner_class, scene, scanner,
               kwargs={}, min_gain=0.0001,
               fixed_scans=5, target_coverage=90.0):
    print(f"\n{'='*55}")
    print(f"  {name}")
    print(f"{'='*55}")

    o3d.utility.random.seed(42)
    tsdf = TSDFMap(scanner, voxel_size=0.001)
    planner = planner_class(scene, scanner, tsdf, **kwargs)

    t_total = time.time()
    history = planner.run(
        fixed_scans=fixed_scans,
        nbv_scans=40,
        min_gain=min_gain,
        target_coverage=target_coverage
    )
    t_total = time.time() - t_total

    avg_t = np.mean(planner.timing) if planner.timing else 0
    print(f"→ {len(history)} Scans, {history[-1]:.1f}%, "
          f"Ø {avg_t:.2f}s/Scan, Gesamt: {t_total:.0f}s")
    return history, avg_t


if __name__ == "__main__":
    o3d.utility.random.seed(42)
    scene   = Scene("models/_UpperJaw.stl")
    scanner = VirtualScanner(scene)
    scanner.voxel_size = 0.001

    methods = [
        ("Baseline MIT Route",          NBVPlanner,         {}, 0.0001,  5),
        ("Baseline OHNE Route",         NBVPlanner,         {}, 0.0001,  0),
        ("Sampling MIT Route",   SamplingNBV_Standard,
         {"dist_ref": 0.030}, 0.00001, 5),
        ("Sampling OHNE Route",  SamplingNBV_Standard,
         {"dist_ref": 0.030}, 0.00001, 0),
    ]

    results   = {}
    avg_times = {}

    for name, cls, kwargs, min_gain, fixed in methods:
        history, avg_t = run_method(
            name, cls, scene, scanner,
            kwargs=kwargs, min_gain=min_gain,
            fixed_scans=fixed, target_coverage=90.0
        )
        results[name]   = history
        avg_times[name] = avg_t

    # Plot
    colors = {
        "Baseline MIT Route":   ("b", "-",  "o"),
        "Baseline OHNE Route":  ("b", "--", "o"),
        "Sampling MIT Route":   ("g", "-",  "s"),
        "Sampling OHNE Route":  ("g", "--", "s"),
    }

    plt.figure(figsize=(10, 6))
    for name, history in results.items():
        col, style, marker = colors[name]
        plt.plot(range(1, len(history)+1), history,
                 color=col, linestyle=style,
                 marker=marker, markersize=5,
                 linewidth=2, label=name)

    plt.axhline(y=90, color='red', linestyle=':',
                alpha=0.5, label='Ziel: 90%')
    plt.xlabel("Anzahl Scans", fontsize=11)
    plt.ylabel("Surface Coverage (%)", fontsize=11)
    plt.title("MIT vs OHNE feste Startroute", fontsize=13)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("results/comparison_route_vs_no_route.png", dpi=150)
    print("\nPlot gespeichert: results/comparison_route_vs_no_route.png")

    # Zusammenfassung
    print("\n" + "="*60)
    print(f"{'Methode':<35} {'Scans':>6} {'Coverage':>10} {'Ø Zeit':>8}")
    print("-"*60)
    for name in results:
        h = results[name]
        print(f"{name:<35} {len(h):>6} "
              f"{h[-1]:>9.1f}% {avg_times[name]:>7.2f}s")

    scene.disconnect()