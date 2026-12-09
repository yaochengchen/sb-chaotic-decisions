"""Plot existing completed-audit records; this script runs no dynamics or refits."""
from pathlib import Path
import ast
import csv
import hashlib
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
import numpy as np

PAPER = Path(__file__).resolve().parent
DATA = PAPER.parent / 'wada_M0M1' / 'night_results'


def read_csv(name):
    with (DATA / name).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def main():
    rows = read_csv('quantum_summary.csv')
    controls = read_csv('transverse_interventions.csv')
    jobs = {r['job']: r for r in rows}
    common = [.001, .0016, .0025, .005, .01, .02]
    fig, axes = plt.subplots(1, 2, figsize=(7.05, 3.05), constrained_layout=True)
    plt.rcParams.update({'font.size': 9})
    colors = ['#28679a', '#d17a24', '#287c62']
    provenance = {'data': {}, 'panels': {}}
    for name in ['quantum_summary.csv', 'transverse_interventions.csv', 'analysis.json']:
        provenance['data'][name] = hashlib.sha256((DATA / name).read_bytes()).hexdigest()
    for tr, beta, color in zip([30, 100, 300], [.549, .456, .385], colors):
        subset = [r for r in rows if float(r['Tr']) == tr and float(r['eta']) == 0
                  and r['readout'] == 'holes' and float(r['hbar']) in common
                  and r['labels'] in ['baseline', 'hbar_extension', 'ramp_dependence', 'small_hbar']]
        subset.sort(key=lambda r: float(r['hbar']))
        assert [float(r['hbar']) for r in subset] == common
        x = np.array([float(r['hbar']) for r in subset])
        y = np.array([float(r['delta_soft']) for r in subset])
        ci = np.array([ast.literal_eval(r['soft_ci95']) for r in subset])
        axes[0].errorbar(x, y, yerr=np.stack([y-ci[:, 0], ci[:, 1]-y]),
                         marker='o', ms=3.8, lw=1.1, capsize=2, color=color,
                         label=rf'$T_{{\rm r}}={tr}$, $\beta={beta:.3f}$')
        provenance['panels'][f'delay_Tr{tr}'] = [r['job'] for r in subset]
    axes[0].set(xscale='log', yscale='log', xlabel=r'$\hbar$',
                ylabel=r'$\delta\mu=\mu^{\rm Q}_{\rm dec}-\mu^{\rm TWA,soft}_{\rm dec}$')
    axes[0].legend(fontsize=7.7, frameon=False, loc='upper left')
    axes[0].set_title('(a) Matched absorption', loc='left', fontsize=10)

    for eta, color, marker in zip([.05, .1], colors[:2], ['o', 's']):
        subset = [r for r in controls if float(r['Tr']) == 300 and float(r['eta']) == eta
                  and r['readout'] == 'holes'
                  and jobs[r['job']]['labels'] == 'transverse_control']
        subset.sort(key=lambda r: float(r['hbar']))
        assert [float(r['hbar']) for r in subset] == [.0025, .005, .01]
        x = np.array([float(r['hbar']) for r in subset])
        y = np.array([float(r['delta_delta']) for r in subset])
        ci = np.array([ast.literal_eval(r['ci95_twa_sampling']) for r in subset])
        axes[1].errorbar(x, y, yerr=np.stack([y-ci[:, 0], ci[:, 1]-y]),
                         marker=marker, ms=4, lw=1.1, capsize=3, color=color,
                         label=rf'$\eta={eta:g}$, holes')
        nohole = [r for r in controls if float(r['Tr']) == 300 and float(r['eta']) == eta
                  and r['readout'] == 'none' and float(r['hbar']) == .005]
        assert len(nohole) == 1
        nohole = nohole[0]
        lo, hi = ast.literal_eval(nohole['ci95_twa_sampling'])
        value = float(nohole['delta_delta'])
        # Slight horizontal offset separates the independent readout diagnostics.
        plot_x = .005 * (.94 if eta == .05 else 1.06)
        axes[1].errorbar(plot_x, value, yerr=[[value-lo], [hi-value]],
                         marker=marker, ms=6, mfc='white', mec=color, ecolor=color,
                         linestyle='none', capsize=2, label=rf'$\eta={eta:g}$, no hole CAP')
        provenance['panels'][f'intervention_eta{eta}'] = [r['job'] for r in subset] + [nohole['job']]
    axes[1].axhline(0, color='#666666', lw=.7)
    axes[1].set(xscale='log', xlabel=r'$\hbar$', ylabel=r'$D_\eta=\delta\mu_\eta-\delta\mu_0$')
    axes[1].set_xticks([.0025, .005, .01],
                      [r'$2.5\times10^{-3}$', r'$5\times10^{-3}$', r'$10^{-2}$'])
    axes[1].xaxis.set_minor_formatter(NullFormatter())
    axes[1].set_title(r'(b) Transverse test, $T_{\rm r}=300$', loc='left', fontsize=10)
    axes[1].legend(fontsize=7.4, frameon=False, loc='upper left')
    for ax in axes:
        ax.tick_params(labelsize=8)
        ax.grid(which='major', alpha=.16, lw=.6)
        ax.spines[['top', 'right']].set_visible(False)
    out = PAPER / 'figs' / 'fig4_matched_delay'  # printed Fig. 4 (file renamed from fig7_matched_delay on 2026-11-03)
    fig.savefig(out.with_suffix('.pdf'))
    fig.savefig(out.with_suffix('.png'), dpi=220)
    plt.close(fig)
    out.with_suffix('.provenance.json').write_text(json.dumps(provenance, indent=2), encoding='utf-8')
    print('Created', out.with_suffix('.pdf'), 'from existing CSV records only.')


if __name__ == '__main__':
    main()
