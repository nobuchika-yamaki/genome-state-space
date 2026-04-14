#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Sequence, Dict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import root

DOMAIN_MIN = 0.0
DOMAIN_MAX = 3.0

DEFAULT_ROOT_GRID = 50
DEFAULT_ALPHA_POINTS = 20
DEFAULT_N_POINTS = 20

ROBUSTNESS_EPSILONS = [0.15, 0.20, 0.25]
ROBUSTNESS_GRIDS = [50, 70]

STRUCTURAL_RHOS = [0.05, 0.10, 0.15]
STRUCTURAL_ALPHA = 2.0
STRUCTURAL_N = 2.0

RESIDUAL_TOL = 1.0e-8

plt.rcParams['figure.dpi'] = 140


@dataclass
class FixedPoint:
    x: float
    y: float
    stable: bool
    eig1_real: float
    eig1_imag: float
    eig2_real: float
    eig2_imag: float


def baseline_rhs(z: np.ndarray, alpha: float, n: float) -> np.ndarray:
    x, y = z
    return np.array([
        alpha / (1.0 + y**n) - x,
        alpha / (1.0 + x**n) - y,
    ], dtype=float)


def structural_rhs(z: np.ndarray, alpha: float, n: float, rho: float) -> np.ndarray:
    x, y = z
    return np.array([
        alpha / (1.0 + y**n) + rho * (x**2 / (1.0 + x**2)) - x,
        alpha / (1.0 + x**n) - y,
    ], dtype=float)


def baseline_jacobian(z: np.ndarray, alpha: float, n: float) -> np.ndarray:
    x, y = z
    return np.array([
        [-1.0, -alpha * n * y**(n - 1.0) / (1.0 + y**n)**2],
        [-alpha * n * x**(n - 1.0) / (1.0 + x**n)**2, -1.0],
    ], dtype=float)


def structural_jacobian(z: np.ndarray, alpha: float, n: float, rho: float) -> np.ndarray:
    x, y = z
    dg1_dx = rho * (2.0 * x / (1.0 + x**2)**2) - 1.0
    return np.array([
        [dg1_dx, -alpha * n * y**(n - 1.0) / (1.0 + y**n)**2],
        [-alpha * n * x**(n - 1.0) / (1.0 + x**n)**2, -1.0],
    ], dtype=float)


def in_domain(z: np.ndarray, lo: float = DOMAIN_MIN, hi: float = DOMAIN_MAX) -> bool:
    return bool(np.all(z >= lo - 1e-12) and np.all(z <= hi + 1e-12) and np.all(np.isfinite(z)))


def residual_norm(fun: Callable[[np.ndarray], np.ndarray], z: np.ndarray) -> float:
    r = fun(z)
    return float(np.sqrt(np.sum(r**2)))


def unique_points(points: Sequence[np.ndarray], epsilon: float) -> List[np.ndarray]:
    unique: List[np.ndarray] = []
    for p in points:
        matched = False
        for i, q in enumerate(unique):
            if np.linalg.norm(p - q) < epsilon:
                unique[i] = 0.5 * (unique[i] + p)
                matched = True
                break
        if not matched:
            unique.append(p.copy())
    unique.sort(key=lambda v: (v[0], v[1]))
    return unique


def solve_fixed_points(
    rhs_fun: Callable[[np.ndarray], np.ndarray],
    jac_fun: Callable[[np.ndarray], np.ndarray],
    epsilon: float,
    grid_size: int,
    lo: float = DOMAIN_MIN,
    hi: float = DOMAIN_MAX,
) -> List[FixedPoint]:
    guesses = np.linspace(lo, hi, grid_size)
    raw_solutions: List[np.ndarray] = []

    def fun(z: np.ndarray) -> np.ndarray:
        return rhs_fun(z)

    for x0 in guesses:
        for y0 in guesses:
            z0 = np.array([x0, y0], dtype=float)
            try:
                sol = root(fun, z0, method='hybr')
            except Exception:
                continue
            if not sol.success:
                continue
            z = np.array(sol.x, dtype=float)
            if not in_domain(z, lo, hi):
                continue
            if residual_norm(fun, z) >= RESIDUAL_TOL:
                continue
            raw_solutions.append(z)

    uniq = unique_points(raw_solutions, epsilon)
    fixed_points: List[FixedPoint] = []

    for z in uniq:
        J = jac_fun(z)
        eigvals = np.linalg.eigvals(J)
        stable = bool(np.all(np.real(eigvals) < 0.0))
        eigvals = sorted(eigvals, key=lambda v: (np.real(v), np.imag(v)))
        fixed_points.append(FixedPoint(
            x=float(z[0]),
            y=float(z[1]),
            stable=stable,
            eig1_real=float(np.real(eigvals[0])),
            eig1_imag=float(np.imag(eigvals[0])),
            eig2_real=float(np.real(eigvals[1])),
            eig2_imag=float(np.imag(eigvals[1])),
        ))

    fixed_points.sort(key=lambda fp: (fp.x, fp.y))
    return fixed_points


def classify_stable_fixed_points(stable_points: Sequence[FixedPoint], epsilon: float) -> List[Dict[str, object]]:
    pts = [(fp.x, fp.y) for fp in stable_points]
    records: List[Dict[str, object]] = []
    for i, (x, y) in enumerate(pts):
        if abs(x - y) < epsilon:
            cls = 'diagonal'
        else:
            found_pair = False
            for j, (u, v) in enumerate(pts):
                if i == j:
                    continue
                if math.sqrt((u - y)**2 + (v - x)**2) < epsilon:
                    found_pair = True
                    break
            cls = 'paired' if found_pair else 'unpaired'
        records.append({'stable_id': i, 'x': x, 'y': y, 'class': cls})
    return records


def class_summary(classified: Sequence[Dict[str, object]]) -> Dict[str, int]:
    counts = {'diagonal': 0, 'paired': 0, 'unpaired': 0}
    for rec in classified:
        counts[str(rec['class'])] += 1
    return counts


def run_baseline_sweep(outdir: Path, epsilon: float = 0.20, grid_size: int = DEFAULT_ROOT_GRID) -> pd.DataFrame:
    alphas = np.linspace(0.5, 5.0, DEFAULT_ALPHA_POINTS)
    ns = np.linspace(1.0, 4.0, DEFAULT_N_POINTS)
    rows = []
    detail_rows = []

    for alpha in alphas:
        for n in ns:
            rhs = lambda z, alpha=alpha, n=n: baseline_rhs(z, alpha, n)
            jac = lambda z, alpha=alpha, n=n: baseline_jacobian(z, alpha, n)
            fps = solve_fixed_points(rhs, jac, epsilon=epsilon, grid_size=grid_size)
            stable = [fp for fp in fps if fp.stable]
            classified = classify_stable_fixed_points(stable, epsilon=epsilon)
            counts = class_summary(classified)

            rows.append({
                'alpha': float(alpha),
                'n': float(n),
                'epsilon': float(epsilon),
                'grid_size': int(grid_size),
                'n_fixed_points_total': len(fps),
                'n_stable_fixed_points': len(stable),
                'n_diagonal': counts['diagonal'],
                'n_paired': counts['paired'],
                'n_unpaired': counts['unpaired'],
                'has_unpaired': int(counts['unpaired'] > 0),
            })

            for fp_idx, fp in enumerate(fps):
                detail_rows.append({
                    'alpha': float(alpha),
                    'n': float(n),
                    'epsilon': float(epsilon),
                    'grid_size': int(grid_size),
                    'fixed_point_id': fp_idx,
                    'x': fp.x,
                    'y': fp.y,
                    'stable': int(fp.stable),
                    'eig1_real': fp.eig1_real,
                    'eig1_imag': fp.eig1_imag,
                    'eig2_real': fp.eig2_real,
                    'eig2_imag': fp.eig2_imag,
                })

    df = pd.DataFrame(rows)
    pd.DataFrame(detail_rows).to_csv(outdir / 'baseline_fixed_points_detail.csv', index=False)
    df.to_csv(outdir / 'baseline_results.csv', index=False)
    return df


def run_structural_eval(outdir: Path, epsilon: float = 0.20, grid_size: int = DEFAULT_ROOT_GRID) -> pd.DataFrame:
    rows = []
    detail_rows = []

    for rho in STRUCTURAL_RHOS:
        rhs = lambda z, rho=rho: structural_rhs(z, STRUCTURAL_ALPHA, STRUCTURAL_N, rho)
        jac = lambda z, rho=rho: structural_jacobian(z, STRUCTURAL_ALPHA, STRUCTURAL_N, rho)

        fps = solve_fixed_points(rhs, jac, epsilon=epsilon, grid_size=grid_size)
        stable = [fp for fp in fps if fp.stable]
        classified = classify_stable_fixed_points(stable, epsilon=epsilon)
        counts = class_summary(classified)

        rows.append({
            'rho': float(rho),
            'alpha': float(STRUCTURAL_ALPHA),
            'n': float(STRUCTURAL_N),
            'epsilon': float(epsilon),
            'grid_size': int(grid_size),
            'n_fixed_points_total': len(fps),
            'n_stable_fixed_points': len(stable),
            'n_diagonal': counts['diagonal'],
            'n_paired': counts['paired'],
            'n_unpaired': counts['unpaired'],
            'has_unpaired': int(counts['unpaired'] > 0),
        })

        for fp_idx, fp in enumerate(fps):
            cls = None
            if fp.stable:
                for rec in classified:
                    if abs(rec['x'] - fp.x) < 1e-10 and abs(rec['y'] - fp.y) < 1e-10:
                        cls = rec['class']
                        break
            detail_rows.append({
                'rho': float(rho),
                'alpha': float(STRUCTURAL_ALPHA),
                'n': float(STRUCTURAL_N),
                'epsilon': float(epsilon),
                'grid_size': int(grid_size),
                'fixed_point_id': fp_idx,
                'x': fp.x,
                'y': fp.y,
                'stable': int(fp.stable),
                'class_if_stable': cls,
                'eig1_real': fp.eig1_real,
                'eig1_imag': fp.eig1_imag,
                'eig2_real': fp.eig2_real,
                'eig2_imag': fp.eig2_imag,
            })

    df = pd.DataFrame(rows)
    pd.DataFrame(detail_rows).to_csv(outdir / 'structural_fixed_points_detail.csv', index=False)
    df.to_csv(outdir / 'structural_results.csv', index=False)
    return df


def run_robustness_checks(outdir: Path) -> pd.DataFrame:
    rows = []

    for epsilon in ROBUSTNESS_EPSILONS:
        for grid_size in ROBUSTNESS_GRIDS:
            for rho in STRUCTURAL_RHOS:
                rhs = lambda z, rho=rho: structural_rhs(z, STRUCTURAL_ALPHA, STRUCTURAL_N, rho)
                jac = lambda z, rho=rho: structural_jacobian(z, STRUCTURAL_ALPHA, STRUCTURAL_N, rho)

                fps = solve_fixed_points(rhs, jac, epsilon=epsilon, grid_size=grid_size)
                stable = [fp for fp in fps if fp.stable]
                classified = classify_stable_fixed_points(stable, epsilon=epsilon)
                counts = class_summary(classified)

                rows.append({
                    'system': 'structural',
                    'epsilon': float(epsilon),
                    'grid_size': int(grid_size),
                    'rho': float(rho),
                    'alpha': np.nan,
                    'n': np.nan,
                    'n_stable_fixed_points': len(stable),
                    'n_diagonal': counts['diagonal'],
                    'n_paired': counts['paired'],
                    'n_unpaired': counts['unpaired'],
                    'has_unpaired': int(counts['unpaired'] > 0),
                })

    alpha = STRUCTURAL_ALPHA
    n = STRUCTURAL_N
    for epsilon in ROBUSTNESS_EPSILONS:
        for grid_size in ROBUSTNESS_GRIDS:
            rhs = lambda z, alpha=alpha, n=n: baseline_rhs(z, alpha, n)
            jac = lambda z, alpha=alpha, n=n: baseline_jacobian(z, alpha, n)

            fps = solve_fixed_points(rhs, jac, epsilon=epsilon, grid_size=grid_size)
            stable = [fp for fp in fps if fp.stable]
            classified = classify_stable_fixed_points(stable, epsilon=epsilon)
            counts = class_summary(classified)

            rows.append({
                'system': 'baseline_shared_params',
                'epsilon': float(epsilon),
                'grid_size': int(grid_size),
                'rho': np.nan,
                'alpha': float(alpha),
                'n': float(n),
                'n_stable_fixed_points': len(stable),
                'n_diagonal': counts['diagonal'],
                'n_paired': counts['paired'],
                'n_unpaired': counts['unpaired'],
                'has_unpaired': int(counts['unpaired'] > 0),
            })

    df = pd.DataFrame(rows)
    df.to_csv(outdir / 'robustness_checks.csv', index=False)
    return df


def make_figure_baseline_heatmap(df_baseline: pd.DataFrame, outdir: Path) -> None:
    pivot = df_baseline.pivot(index='n', columns='alpha', values='n_unpaired')
    fig = plt.figure(figsize=(7, 5))
    ax = fig.add_subplot(111)
    im = ax.imshow(
        pivot.values,
        origin='lower',
        aspect='auto',
        extent=[pivot.columns.min(), pivot.columns.max(), pivot.index.min(), pivot.index.max()],
    )
    ax.set_xlabel('alpha')
    ax.set_ylabel('n')
    ax.set_title('Baseline sweep: number of unpaired stable fixed points')
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(outdir / 'figure_baseline_unpaired_heatmap.png')
    plt.close(fig)


def make_figure_structural_counts(df_structural: pd.DataFrame, outdir: Path) -> None:
    fig = plt.figure(figsize=(7, 5))
    ax = fig.add_subplot(111)
    ax.plot(df_structural['rho'], df_structural['n_diagonal'], marker='o', label='Diagonal')
    ax.plot(df_structural['rho'], df_structural['n_paired'], marker='o', label='Paired')
    ax.plot(df_structural['rho'], df_structural['n_unpaired'], marker='o', label='Unpaired')
    ax.set_xlabel('rho')
    ax.set_ylabel('Count of stable fixed points')
    ax.set_title('Structural system: attractor-class counts')
    ax.legend()
    fig.tight_layout()
    fig.savefig(outdir / 'figure_structural_class_counts.png')
    plt.close(fig)


def make_figure_structural_fixed_points(detail_df: pd.DataFrame, outdir: Path) -> None:
    fig = plt.figure(figsize=(7, 6))
    ax = fig.add_subplot(111)
    markers = {'diagonal': 'o', 'paired': 's', 'unpaired': '^', None: 'x'}
    for rho in STRUCTURAL_RHOS:
        sub = detail_df[(detail_df['rho'] == rho) & (detail_df['stable'] == 1)]
        for _, row in sub.iterrows():
            cls = row['class_if_stable']
            ax.scatter(row['x'], row['y'], marker=markers.get(cls, 'x'), label=f"rho={rho:.2f}, {cls}")
    ax.set_xlabel('x*')
    ax.set_ylabel('y*')
    ax.set_title('Structural system: stable fixed points')
    handles, labels = ax.get_legend_handles_labels()
    uniq = {}
    for h, l in zip(handles, labels):
        if l not in uniq:
            uniq[l] = h
    ax.legend(list(uniq.values()), list(uniq.keys()), fontsize=8, loc='best')
    fig.tight_layout()
    fig.savefig(outdir / 'figure_structural_fixed_points.png')
    plt.close(fig)


def make_figure_robustness(df_robust: pd.DataFrame, outdir: Path) -> None:
    structural = df_robust[df_robust['system'] == 'structural'].copy()
    structural['setting'] = structural.apply(lambda r: f"eps={r['epsilon']}, grid={int(r['grid_size'])}", axis=1)
    fig = plt.figure(figsize=(8, 5))
    ax = fig.add_subplot(111)
    for setting, sub in structural.groupby('setting'):
        ax.plot(sub['rho'], sub['n_unpaired'], marker='o', label=setting)
    ax.set_xlabel('rho')
    ax.set_ylabel('Number of unpaired stable fixed points')
    ax.set_title('Robustness of structural unpaired classification')
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(outdir / 'figure_robustness_unpaired.png')
    plt.close(fig)


def write_summary_json(outdir: Path, baseline_df: pd.DataFrame, structural_df: pd.DataFrame, robust_df: pd.DataFrame) -> None:
    baseline_has_unpaired = bool((baseline_df['has_unpaired'] == 1).any())
    structural_has_unpaired = bool((structural_df['has_unpaired'] == 1).any())

    robust_structural = robust_df[robust_df['system'] == 'structural']
    robust_baseline = robust_df[robust_df['system'] == 'baseline_shared_params']

    summary = {
        'baseline_any_unpaired': baseline_has_unpaired,
        'structural_any_unpaired': structural_has_unpaired,
        'baseline_sweep_points': int(len(baseline_df)),
        'structural_rhos': STRUCTURAL_RHOS,
        'robustness_structural_all_have_unpaired': bool((robust_structural['has_unpaired'] == 1).all()) if len(robust_structural) else False,
        'robustness_baseline_shared_params_any_unpaired': bool((robust_baseline['has_unpaired'] == 1).any()) if len(robust_baseline) else False,
        'decision_non_reproducible': bool(structural_has_unpaired and (not baseline_has_unpaired)),
        'interpretation': (
            'non-reproducible by baseline parameter variation'
            if structural_has_unpaired and (not baseline_has_unpaired)
            else 'not established as non-reproducible'
        ),
    }

    with open(outdir / 'summary.json', 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--outdir',
        type=str,
        default=str(Path.home() / 'Desktop' / 'genome_state_space_results'),
        help='Output directory'
    )
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    baseline_df = run_baseline_sweep(outdir=outdir, epsilon=0.20, grid_size=DEFAULT_ROOT_GRID)
    structural_df = run_structural_eval(outdir=outdir, epsilon=0.20, grid_size=DEFAULT_ROOT_GRID)
    robust_df = run_robustness_checks(outdir=outdir)

    structural_detail = pd.read_csv(outdir / 'structural_fixed_points_detail.csv')

    make_figure_baseline_heatmap(baseline_df, outdir)
    make_figure_structural_counts(structural_df, outdir)
    make_figure_structural_fixed_points(structural_detail, outdir)
    make_figure_robustness(robust_df, outdir)

    write_summary_json(outdir, baseline_df, structural_df, robust_df)

    print(f'Done. Results written to: {outdir}')
    print('Key files:')
    for name in [
        'baseline_results.csv',
        'baseline_fixed_points_detail.csv',
        'structural_results.csv',
        'structural_fixed_points_detail.csv',
        'robustness_checks.csv',
        'summary.json',
        'figure_baseline_unpaired_heatmap.png',
        'figure_structural_class_counts.png',
        'figure_structural_fixed_points.png',
        'figure_robustness_unpaired.png',
    ]:
        print(f' - {outdir / name}')


if __name__ == '__main__':
    main()

