"""Reproduce every number in the article from the raw files in data/raw.

Usage:  python run_all.py            (full run, about 10-20 minutes)
        python run_all.py --skip-verification

Each step's console output is saved in outputs/; tables go to outputs/tables/.
"""
import os, subprocess, sys, time

REPO = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.join(REPO, 'code')
OUT = os.path.join(REPO, 'outputs')
VER = os.path.join(CODE, 'verification')

STEPS = [
    # (script, working directory, output file, what it reproduces)
    ('nri_pipeline.py',        CODE, 'pipeline_console.txt',            'Data processing, construct screen, sub-indices, panel diagnostics, Models 1-5 (Tables 3, 4, 7, 9)'),
    ('stress_tests.py',        CODE, 'stress_tests_output.txt',         'Specification curves, sample exclusions, growth checks (Table S4.1)'),
    ('test_controls_all.py',   CODE, 'controls_output.txt',             'Development controls, decision rules for H1-H3 (Tables 5, 10)'),
    ('supplementary_checks.py',CODE, 'supplementary_checks_output.txt', 'Code reassignment, unscreened Access, Individuals split (Table 8)'),
    ('referee_checks.py',      CODE, 'referee_checks_output.txt',       'Exact Oster delta, Box-Cox, region exclusions, wild cluster bootstrap'),
    ('article_checks.py',      CODE, 'article_checks_output.txt',       'R-squared comparison (Table 6), Oster delta vs maximum R-squared'),
]
VERIFY = [
    ('indep.py',  VER, 'verification/independent_check_output.txt', 'Independent re-implementation of headline results'),
    ('indep2.py', VER, 'verification/independent_check_output.txt', 'Independent check: development controls'),
    ('indep3.py', VER, 'verification/independent_check_output.txt', 'Independent check: sub-indices and growth'),
    ('s4.py',     os.path.join(VER, 'section4'), 'verification/section4_output.txt', 'Independent recomputation of the screen (Table 3)'),
    ('names.py',  os.path.join(VER, 'section4'), 'verification/section4_output.txt', 'Indicator names by code and edition'),
    ('screen.py', os.path.join(VER, 'section4'), 'verification/section4_output.txt', 'Screen correlations -> screen_recomputed.csv'),
]

def run(steps):
    opened = set()
    for script, cwd, out, what in steps:
        path = os.path.join(OUT, out); os.makedirs(os.path.dirname(path), exist_ok=True)
        mode = 'a' if path in opened else 'w'; opened.add(path)
        print(f'-> {script:26s} {what}', flush=True); t = time.time()
        with open(path, mode) as f:
            f.write(f'\n===== {script} =====\n'); f.flush()
            r = subprocess.run([sys.executable, script], cwd=cwd, stdout=f, stderr=subprocess.STDOUT)
        print(f'   done in {time.time()-t:.0f}s -> outputs/{out}' + ('' if r.returncode == 0 else f'   FAILED (exit {r.returncode})'))
        if r.returncode != 0: sys.exit(r.returncode)

if __name__ == '__main__':
    # Step 0: confirm every raw file is the original, unmodified file (SHA-256)
    import hashlib
    sums = os.path.join(REPO, 'data', 'SHA256SUMS.txt')
    bad = []
    for line in open(sums):
        digest, name = line.split(maxsplit=1); name = name.strip()
        p = os.path.join(REPO, 'data', 'raw', name)
        if not os.path.exists(p): bad.append(f'missing: {name}'); continue
        if hashlib.sha256(open(p, 'rb').read()).hexdigest() != digest: bad.append(f'changed: {name}')
    if bad:
        sys.exit('Raw data check failed:\n  ' + '\n  '.join(bad))
    print('-> raw data check: all files in data/raw match data/SHA256SUMS.txt')
    os.makedirs(os.path.join(OUT, 'tables'), exist_ok=True)
    run(STEPS)
    if '--skip-verification' not in sys.argv:
        run(VERIFY)
    print('\nAll steps finished. Headline numbers: outputs/key_numbers.json; tables: outputs/tables/.')
