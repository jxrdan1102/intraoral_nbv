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

from arm_mixin import ArmMixin
from nbv_planner import NBVPlanner
from nbv_rule_based import RuleBasedNBV_NoMotion, RuleBasedNBV_WithMotion
from nbv_uncertainty import (OcclusionAwareNBV, UnobservedVoxelNBV,
                              RearSideVoxelNBV, RearSideEntropyNBV,
                              ProximityCountNBV)
from nbv_sampling import SamplingNBV_Standard, SamplingNBV_HRT

# Arm-Versionen per Mehrfachvererbung
class BaselineArm(ArmMixin, NBVPlanner): pass
class RuleBasedNoMotionArm(ArmMixin, RuleBasedNBV_NoMotion): pass
class RuleBasedWithMotionArm(ArmMixin, RuleBasedNBV_WithMotion): pass
class OcclusionAwareArm(ArmMixin, OcclusionAwareNBV): pass
class SamplingStandardArm(ArmMixin, SamplingNBV_Standard): pass
class SamplingHRTArm(ArmMixin, SamplingNBV_HRT): pass
class UnobservedVoxelArm(ArmMixin, UnobservedVoxelNBV): pass
class RearSideVoxelArm(ArmMixin, RearSideVoxelNBV): pass
class RearSideEntropyArm(ArmMixin, RearSideEntropyNBV): pass
class ProximityCountArm(ArmMixin, ProximityCountNBV): pass

ARM = {"base_position": [-0.2, -0.5, 0]}

methods = [
    #("Baseline Arm",              BaselineArm,           ARM,                                   0.001),
    ("Rule-based NoMotion Arm",   RuleBasedNoMotionArm,  {**ARM, "wf":1.0, "wv":0.5},          0.001),
    ("Rule-based WithMotion Arm", RuleBasedWithMotionArm,{**ARM, "wf":1.0,"wv":0.5,"lam":2.0}, 0.001),
    #("Uncertainty: Occlusion Arm",OcclusionAwareArm,     ARM,                                   0.001),
    #("Uncertainty: Unobserved Arm",UnobservedVoxelArm,   ARM,                                   0.001),
    #("Uncertainty: RearVoxel Arm", RearSideVoxelArm,     ARM,                                   0.001),
    #("Uncertainty: RearEntropy Arm",RearSideEntropyArm,  ARM,                                   0.001),
    #("Uncertainty: Proximity Arm", ProximityCountArm,    {**ARM, "proximity_radius": 0.003},    0.001),
    ("Sampling Standard Arm",     SamplingStandardArm,   {**ARM, "dist_ref": 0.030},            0.00001),
    ("Sampling HRT Arm",          SamplingHRTArm,        {**ARM, "dist_ref": 0.030},            0.00001),
]

def run_method(name, planner_class, scene, scanner,
               kwargs={}, min_gain=0.001, target_coverage=90.0):
    print(f"\n{'='*55}")
    print(f"  {name}")
    print(f"{'='*55}")

    o3d.utility.random.seed(42)
    tsdf = TSDFMap(scanner, voxel_size=0.001)
    planner = planner_class(scene, scanner, tsdf, **kwargs)

    t_total = time.time()
    history = planner.run(
        fixed_scans=5, nbv_scans=40,
        min_gain=min_gain,
        target_coverage=target_coverage
    )
    t_total = time.time() - t_total

    avg_t = np.mean(planner.timing) if planner.timing else 0
    print(f"\n→ {name}: {len(history)} Scans, "
          f"{history[-1]:.1f}%, "
          f"Ø {avg_t:.2f}s/Scan, "
          f"Gesamt: {t_total:.0f}s")

    return history, avg_t, t_total


if __name__ == "__main__":
    scene   = Scene("models/_UpperJaw.stl")
    scanner = VirtualScanner(scene)
    scanner.voxel_size = 0.001

    results   = {}
    avg_times = {}
    tot_times = {}

    for name, cls, kwargs, min_gain in methods:
        history, avg_t, t_total = run_method(
            name, cls, scene, scanner,
            kwargs=kwargs, min_gain=min_gain,
            target_coverage=90.0
        )
        results[name]   = history
        avg_times[name] = avg_t
        tot_times[name] = t_total

    # ── Plot 1: Coverage über Scans ──────────────────────────────────────────
    colors = [
        '#1f77b4', '#aec7e8',           # Baseline (blau)
        '#2ca02c', '#98df8a',           # Rule-based (grün)
        '#d62728', '#ff9896',           # Uncertainty 1+2
        '#9467bd', '#c5b0d5',           # Uncertainty 3+4
        '#e377c2',                      # Uncertainty 5
        '#8c564b', '#c49c94',           # Sampling
    ]
    markers = ['o', 'o', 's', 's', '^', '^', 'D', 'D', 'P', 'X', 'X']
    styles  = ['-', '--', '-', '--', '-', '--', '-', '--', '-', '-', '--']

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 7))

    for i, (name, history) in enumerate(results.items()):
        ax1.plot(range(1, len(history)+1), history,
                 color=colors[i % len(colors)],
                 linestyle=styles[i % len(styles)],
                 marker=markers[i % len(markers)],
                 markersize=5, linewidth=1.5,
                 label=name)

    ax1.axvline(x=5.5, color='gray', linestyle=':', alpha=0.7)
    ax1.axhline(y=90,  color='red',  linestyle=':', alpha=0.5,
                label='Ziel: 90%')
    ax1.set_xlabel("Anzahl Scans", fontsize=11)
    ax1.set_ylabel("Surface Coverage (%)", fontsize=11)
    ax1.set_title("Coverage über Scans", fontsize=13)
    ax1.legend(fontsize=7, loc='lower right')
    ax1.grid(True, alpha=0.3)

    # ── Plot 2: Durchschnittliche Zeit pro Scan ───────────────────────────────
    names_short = [n.replace("Uncertainty: ", "U: ")
                    .replace("Rule-based: ", "R: ")
                    .replace("Sampling: ", "S: ")
                   for n in results.keys()]
    times = [avg_times[n] for n in results.keys()]

    bars = ax2.bar(range(len(names_short)), times,
                   color=colors[:len(names_short)])
    ax2.set_xticks(range(len(names_short)))
    ax2.set_xticklabels(names_short, rotation=45, ha='right', fontsize=8)
    ax2.set_ylabel("Ø Zeit pro Scan (s)", fontsize=11)
    ax2.set_title("Rechenzeit pro Scan", fontsize=13)
    ax2.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig("results/comparison_all_methods.png", dpi=150)
    print("\nVergleichs-Plot gespeichert")

    # ── Zusammenfassung ───────────────────────────────────────────────────────
    print("\n" + "="*70)
    print(f"{'Methode':<40} {'Scans':>6} {'Coverage':>10} "
          f"{'Ø Zeit':>8} {'Gesamt':>8}")
    print("-"*70)
    for name in results.keys():
        h = results[name]
        print(f"{name:<40} {len(h):>6} {h[-1]:>9.1f}% "
              f"{avg_times[name]:>7.2f}s "
              f"{tot_times[name]:>7.0f}s")

    scene.disconnect()