"""Numbers audit: every decimal number (and every integer >= 30 written with a thousands separator or
above 30) in the main text of paper/main.tex must appear, at the printed precision, in a deposited result
(results/headline.txt, the summary CSVs listed in STRICT, checks/dp_check_out*.json, results/palette_check.txt,
results/platform/local_vs_cluster.json). Numbers quoted from the earlier papers (LITERATURE) are listed separately:
they cannot be in the results and must be checked against the page (revision/lit/NOTES.md). TikZ coordinates are
ignored.
Prints the numbers that are not found; they need a manual check.

usage: python scripts/check_numbers.py
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
tex = (ROOT / 'paper' / 'main.tex').read_text()
body = tex[tex.index('\\begin{document}'):tex.index('\\section*{Computational details}')]
abstract = tex[tex.index('\\Abstract{'):tex.index('\\Keywords')]
text = abstract + body
text = re.sub(r'(?<!\\)%.*', '', text)
text = re.sub(r'\\(cite[pt]?|ref|label|eqref|includegraphics|path|code|url)\{[^}]*\}', ' ', text)
text = re.sub(r'\[[^\]]*width[^\]]*\]', ' ', text)
text = re.sub(r'\(\s*-?\d+(?:\.\d+)?\s*,\s*-?\d+(?:\.\d+)?\s*\)', ' ', text)   # TikZ coordinates
text = re.sub(r'(?:pos|shift|sep|distance|length)\s*=\s*-?\d+(?:\.\d+)?(?:mm|cm|pt)?', ' ', text)
text = text.replace('{,}', '')

src = ''
STRICT = ['inputs_ci.csv', 'sensitivity.csv', 'rho_dm_bins.csv', 'dm_linkage.csv', 'dm_timing.csv', 'dm_transport.csv',
          'calib_holdout.csv', 'calib_summary.csv', 'ident_check.csv',
          # revision 1: comparison with earlier models, ablation, grid, durations, sources of uncertainty
          'compare_annis.csv', 'compare_scenarios.csv', 'compare_option.csv', 'compare_factorial.csv',
          'compare_worked.csv', 'compare_performance.csv', 'compare_actions.csv', 'compare_actions_holdout.csv', 'compare_actions_start.csv',
          'compare_completed_fouls.csv', 'ablation_notes.json', 'ablation_curves.csv',
          'ablation_grid.csv', 'ablation_durations.csv', 'uncertainty_sources.csv']
for f in [ROOT / 'results' / c for c in STRICT] + [ROOT / 'results' / 'headline.txt', ROOT / 'results' / 'palette_check.txt',
                                                     ROOT / 'checks' / 'dp_check_out.json',
                                                     ROOT / 'checks' / 'dp_check_out_dist.json',
                                                     ROOT / 'results' / 'ablation_notes.json',
                                                     ROOT / 'results' / 'platform' / 'local_vs_cluster.json']:
    src += f.read_text() + '\n'
vals = [float(x) for x in re.findall(r'-?\d+\.\d+(?:e-?\d+)?|-?\d+', src)]


def found(tok):
    dec = len(tok.split('.')[1]) if '.' in tok else 0
    x = abs(float(tok))
    for v in vals:
        for y in (v, 100 * v):                    # shares printed as percentages
            if round(abs(y), dec) == x or (dec == 0 and abs(abs(y) - x) <= 0.5):
                return True
    return False


# quoted from Annis (2006), Kenter (2015) and McFarlane (2019): check against the page, not against the results
LITERATURE = {'0.135', '13.82', '10.32', '14.99', '23.06', '0.64', '0.9588', '0.8661', '9.3', '9.2', '92.5', '61', '36', '10.5'}
skip = set()
miss, lit = [], []
for m in re.finditer(r'(?<![\w.^_{])(\d+\.\d+|\d{2,})(?![\w-]*\d{2}\b)', text):
    tok = m.group(1)
    if '.' not in tok and (int(tok) < 30 or 1990 <= int(tok) <= 2030):
        continue                                  # small integers (seconds, counts of variants) and years
    ctx = text[max(0, m.start() - 50):m.end() + 30].replace('\n', ' ')
    if tok in LITERATURE:
        lit.append((tok, ctx))
    elif not found(tok):
        miss.append((tok, ctx))
for tok, ctx in miss:
    print(f'{tok:>10s}  ...{ctx}...')
print(f'{len(miss)} numbers not found in deposited results')
print(f'{len(lit)} numbers quoted from the earlier papers (check against the page): '
      + ', '.join(sorted({t for t, _ in lit}, key=float)))
