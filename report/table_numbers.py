"""Print the numbers of the report's tables from the saved run files in results/.    python report/table_numbers.py

report/main.tex is maintained by hand (on Overleaf); this script is the check that its tables match the saved results.
"""
import json, os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = f'{ROOT}/results/adaptive'; CHECKS = f'{ROOT}/results/checks'; BASE_ = f'{ROOT}/results/baselines'
BASE = 'lmin=3,lmax=6,tol_up=0,tol_dn=-1,tol_merge=3e-3,tol_fit=3e-3,face_mode=interp,pad=fine,init_fit=switch,sw_iters=2,merge_pred=3,cooldown_double=1,'
CASES = ['devA_smooth', 'devB_pulse', 'devC_ridge', 'devD_two_pulses']; C3 = CASES[1:]
J = lambda p: json.load(open(p)); worst = lambda r: max(r['errors'][1:])


def rows_of(tag):
    out = {}
    for r in J(f'{RUNS}/{tag}.json'):
        if r.get('status') == 'ok' and 'errors' in r:
            assert not sum(r['max_by_level']['poly'].values()), 'a run had a leaf that is not a decoder leaf'
            out[(r['case'], r['config'].replace(BASE, ''))] = r
    return out


ad = rows_of('adaptive'); tm = rows_of('timing')
SET = [('tol_split=0.05,dsplit_max=5', 'tol 0.05, deepest level 5'), ('tol_split=0.02,dsplit_max=5', 'tol 0.02, deepest level 5')]   # same deepest level: only the tolerance changes
run = lambda c, g: tm[(c, g)]                                             # errors from the clean (GPU otherwise idle) runs; identical to results/adaptive/adaptive.json
for c in CASES:
    for g, _ in SET: assert abs(worst(tm[(c, g)])-worst(ad[(c, g)])) < 1e-6

print('Table 3: our method per case (error %, unknowns, largest number of leaves, smallest leaf, warm seconds)')
for g, name in SET:
    print(' ', name)
    for c in CASES:
        r = run(c, g); print(f"    {c[3:]:11s} {100*worst(r):5.2f}%  {r['mean_unknowns']:6.0f}  {r['max_leaves']:4d}  1/{round(1/r['smallest_leaf']):<3d} {r['warm_seconds']:5.1f} s")

print('\nTable 2: worst error on pulse / ridge / two pulses, and warm seconds AVERAGED over the three cases')
rom = J(f'{BASE_}/global_roms.json')['reduced_models']
for label, method, sizes in (('Autoencoder NM-ROM', 'Autoencoder NM-ROM + LSPG', (64, 256)), ('CROM-style NM-ROM', 'CROM-style coordinate network', (64, 128)), ('POD + LSPG', 'POD + LSPG', (1024, 2048, 4096))):
    for size in sizes:
        rs = {r['case']: r for r in rom if r['method'] == method and r['size'] == size and r['training_snapshots'] == 5424}
        print(f"  {label:20s} {size:5d}        " + '  '.join(f"{100*rs[c]['worst_evolved']:6.2f}%" for c in C3) + f"   {np.mean([rs[c]['wall_seconds'] for c in C3]):6.1f} s   (A100)")
for g, name in SET:
    u = [run(c, g)['mean_unknowns'] for c in C3]
    print(f"  Ours, {name[:8]:13s} {min(u):4.0f}-{max(u):<6.0f} " + '  '.join(f"{100*worst(run(c, g)):6.2f}%" for c in C3) + f"   {np.mean([run(c, g)['warm_seconds'] for c in C3]):6.1f} s")
bas = J(f'{BASE_}/basilisk.json')['rows']
bb = [min((r for r in bas if r.get('status') == 'ok' and r['case'] == c and r['worst_evolved'] <= .01), key=lambda r: r['solver_seconds']) for c in C3]
print(f"  Basilisk (1 CPU core) {min(r['mean_cells'] for r in bb):.0f}-{max(r['mean_cells'] for r in bb):.0f} cells   " + '  '.join(f"{100*r['worst_evolved']:6.2f}%" for r in bb)
      + f"   {np.mean([r['solver_seconds'] for r in bb]):6.1f} s on average ({min(r['solver_seconds'] for r in bb):.1f}-{max(r['solver_seconds'] for r in bb):.1f})")

print('\nChecks')
d = J(f'{CHECKS}/checks_derivatives.json'); t = J(f'{CHECKS}/checks_time_order.json')['rows']; ig = J(f'{CHECKS}/checks_integral.json')['rows']
print(f"  Jacobian / gradient / Laplacian against finite differences: {d['tangent_rel_error']:.1e} / {d['gradient_rel_error']:.1e} / {d['laplacian_rel_error']:.1e}")
print('  RK4 observed orders:', ', '.join(f"{r['order']:.2f}" for r in t[1:]), '  integral of u against the reference: within', f"{max(max(r['rel_difference']) for r in ig):.1e}")
gs = J(f'{CHECKS}/checks_throughput_gpu_single.json')['rows']; cs = {r['leaves']: r for r in J(f'{CHECKS}/checks_throughput_cpu1_single.json')['rows']}
print('  microseconds per leaf per RK4 step (GPU):', ', '.join(f"{r['leaves']}: {1e6*r['seconds_per_step']/r['leaves']:.0f}" for r in gs),
      '  one CPU core / GPU:', f"{np.mean([cs[r['leaves']]['seconds_per_step']/r['seconds_per_step'] for r in gs if r['leaves'] in cs]):.0f}x")
