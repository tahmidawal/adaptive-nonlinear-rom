"""Build main.tex: part1.tex (introduction, formulation, methods) + part2.tex (results, discussion).
Every number in the result tables is read from the saved run files.    python assemble.py
"""
import json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                       # the repository (results/ next to report/)
RUNS = f'{ROOT}/results/adaptive'; LPT = f'{ROOT}/results/checks'; ROMS = f'{ROOT}/results/baselines/global_roms.json'; BASILISK = f'{ROOT}/results/baselines/basilisk.json'
if not os.path.isdir(RUNS): ROOT = '/home/tahmid/Dev/learned-patch-tree'; RUNS = f'{ROOT}/results/adaptive'; LPT = f'{ROOT}/results/checks'; ROMS = f'{ROOT}/results/baselines/global_roms.json'; BASILISK = f'{ROOT}/results/baselines/basilisk.json'
BASE = 'lmin=3,lmax=6,tol_up=0,tol_dn=-1,tol_merge=3e-3,tol_fit=3e-3,face_mode=interp,pad=fine,init_fit=switch,sw_iters=2,merge_pred=3,cooldown_double=1,'
CASES = ['devA_smooth', 'devB_pulse', 'devC_ridge', 'devD_two_pulses']; NAME = dict(devA_smooth='smooth', devB_pulse='pulse', devC_ridge='ridge', devD_two_pulses='two pulses')
J = lambda p: json.load(open(p))
pct = lambda e: f'{100*e:.2f}\\%'
num = lambda n: f'{int(round(n)):,}'.replace(',', '{,}')
sci = lambda x: (lambda m, e: f'${m}\\times10^{{{int(e)}}}$')(*f'{x:.1e}'.split('e'))
worst = lambda r: max(r['errors'][1:])


def rows_of(tag):
    out = {}
    for r in J(f'{RUNS}/{tag}.json'):
        if r.get('status') == 'ok' and 'errors' in r:
            assert not sum(r['max_by_level']['poly'].values()), 'a run had a non-decoder leaf'
            out[(r['case'], r['config'].replace(BASE, ''))] = r
    return out


ad = rows_of('adaptive'); tm = rows_of('timing'); SET = ['tol_split=0.05,dsplit_max=4', 'tol_split=0.02,dsplit_max=5']
run = lambda c, cfg: tm.get((c, cfg)) or ad[(c, cfg)]                      # the clean (uncontended) rerun where there is one
for c in CASES:
    for cfg in SET: assert abs(worst(run(c, cfg))-worst(ad[(c, cfg)])) < 1e-6, 'rerun must reproduce the error'
V = {}

# ---- our runs on the four cases
V['ADAPT_ROWS'] = '\n'.join(NAME[c] + ' & ' + ' & '.join(f"{pct(worst(run(c, g)))} & {num(run(c, g)['mean_unknowns'])} & {run(c, g)['max_leaves']} & {run(c, g)['warm_seconds']:.1f}" for g in SET) + r'\\' for c in CASES)

# ---- comparison with regular ROMs (pulse, ridge, two pulses)
rom = J(ROMS)['reduced_models']; C3 = CASES[1:]
bold = lambda e: f'\\textbf{{{pct(e)}}}' if e <= .01 else pct(e)
verdict = lambda es: 'yes' if max(es) <= .01 else ('partly' if min(es) <= .01 else 'no')
def rom_line(label, method, size):
    rs = {r['case']: r for r in rom if r['method'] == method and r['size'] == size and r['training_snapshots'] == 5424}; es = [rs[c]['worst_evolved'] for c in C3]
    return f"{label}$^\\dagger$ & {num(size)} & " + ' & '.join(map(bold, es)) + f" & {verdict(es)} & {np.mean([rs[c]['wall_seconds'] for c in C3]):.0f}\\\\"
def our_line(g, tol):
    u = [run(c, g)['mean_unknowns'] for c in C3]; t_ = [run(c, g)['warm_seconds'] for c in C3]; es = [worst(run(c, g)) for c in C3]
    return f"\\textbf{{Ours}}, $\\texttt{{tol}}={tol}$ & {num(min(u))}--{num(max(u))} & " + ' & '.join(map(bold, es)) + f" & \\textbf{{{verdict(es)}}} & {min(t_):.1f}--{max(t_):.1f}\\\\"
V['CMP_ROWS'] = '\n'.join([
    rom_line('Autoencoder NM-ROM', 'Autoencoder NM-ROM + LSPG', 64), rom_line('Autoencoder NM-ROM', 'Autoencoder NM-ROM + LSPG', 256),
    rom_line('CROM-style NM-ROM', 'CROM-style coordinate network', 64), rom_line('CROM-style NM-ROM', 'CROM-style coordinate network', 128),
    rom_line('POD + LSPG (linear)', 'POD + LSPG', 1024), rom_line('POD + LSPG (linear)', 'POD + LSPG', 2048), rom_line('POD + LSPG (linear)', 'POD + LSPG', 4096),
    r'\midrule', our_line(SET[0], '0.05'), our_line(SET[1], '0.02')])

# ---- checks
t = J(f'{LPT}/checks_time_order.json')['rows']; d = J(f'{LPT}/checks_derivatives.json'); ig = J(f'{LPT}/checks_integral.json')['rows']
V['RK4ORD'] = ', '.join(f"{r['order']:.2f}" for r in t[1:]); V['TAN'] = sci(d['tangent_rel_error']); V['GRAD'] = sci(d['gradient_rel_error']); V['LAP'] = sci(d['laplacian_rel_error'])
V['INTEG'] = sci(max(max(r['rel_difference']) for r in ig))

# ---- cost
gs = {r['leaves']: r for r in J(f'{LPT}/checks_throughput_gpu_single.json')['rows']}; cs = {r['leaves']: r for r in J(f'{LPT}/checks_throughput_cpu1_single.json')['rows']}
per = [1e6*r['seconds_per_step']/n for n, r in gs.items()]; V['USLEAF'] = f'{min(per):.0f}--{max(per):.0f}'
V['CPUX'] = f"{np.mean([cs[n]['seconds_per_step']/gs[n]['seconds_per_step'] for n in cs]):.0f}"
bas = J(BASILISK)['rows']
bb = [min((r for r in bas if r.get('status') == 'ok' and r['case'] == c and r['worst_evolved'] <= .01), key=lambda r: r['solver_seconds']) for c in C3]
V['BASUNK'] = f"{num(min(r['mean_cells'] for r in bb))}--{num(max(r['mean_cells'] for r in bb))}"; V['BASSEC'] = f"{min(r['solver_seconds'] for r in bb):.1f}--{max(r['solver_seconds'] for r in bb):.1f}"
ours_u = [run(c, SET[0])['mean_unknowns'] for c in C3]; ours_t = [run(c, SET[0])['warm_seconds'] for c in C3]
print('unknown ratio Basilisk/ours:', [round(r['mean_cells']/u, 1) for r, u in zip(bb, ours_u)], ' time ratio ours/Basilisk:', [round(t_/r['solver_seconds'], 1) for r, t_ in zip(bb, ours_t)])

# ---- scalars
rng = lambda xs, f='{:.2f}': f.format(min(xs)) + '--' + f.format(max(xs))
V['ERR05'] = rng([100*worst(run(c, SET[0])) for c in CASES]); V['UNK05'] = rng([run(c, SET[0])['mean_unknowns'] for c in CASES], '{:.0f}')
z = np.load(f'{RUNS}/fields_devC_ridge.npz'); V['NLEAF'] = str(len(z['lev_5'])); V['NUNK'] = num(10*len(z['lev_5'])); V['EFINAL'] = pct(float(z['err_5']))
V['CODE_TEXT'] = ("The code is in the repository submitted with this report. It contains the decoder and its training, the solver on "
                  "uniform and adaptive trees, the reference solver, the trained weights, unit tests, the saved results, and one script that "
                  "reruns the tables and figures; its README gives the commands. The training data (504 reference solutions) is too large for "
                  "the repository, so training cannot be rerun from it, and the regular-ROM baselines are included as code and stored numbers only.")
for k, v in V.items(): print('--', k, '\n' + v if k.endswith('ROWS') else v[:90])

part2 = open(f'{HERE}/part2.tex').read(); abstract = open(f'{HERE}/abstract.tex').read()
for k, v in V.items(): part2 = part2.replace(f'@@{k}@@', v); abstract = abstract.replace(f'@@{k}@@', v)
assert '@@' not in part2 and '@@' not in abstract, [w for w in (part2+abstract).split() if '@@' in w][:5]
open(f'{HERE}/main.tex', 'w').write(open(f'{HERE}/part1.tex').read().replace('%%ABSTRACT%%', abstract) + '\n' + part2)
print('wrote main.tex')
