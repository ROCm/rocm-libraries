#!/usr/bin/env python3
"""Turn a freshly generated kernel .s into a hand-tuned version.

usage: apply_recipe.py <recipe_dir> <gen.s> [-o out.s] [--install TENSILE_OUT_DIR]

  e.g. after Tensile.sh mxf4_tn_maf.yaml <out>:
    apply_recipe.py asm_recipes/mxf4_tn_maf_tailDn6 \
        <out>/1_BenchmarkProblems/*/00_Final/caches/*/source/build_tmp/SOURCE/assembly/*.s \
        --install <out>

<recipe_dir> holds base.s (the unedited generator output the edits started
from) and target.s (the hand-tuned result). Label names carry a 16-char random
hash that changes on every generation, so all three files are compared with
those hashes normalized, and the output keeps the hashes of <gen.s>.

- gen == base (normalized): output is target.s, renamed to gen's labels.
- otherwise: the base -> target diff is applied to gen with `patch`; any
  rejected hunk aborts.

--install finds the single cache .s under TENSILE_OUT_DIR, keeps the original
as *.gen (.s, .o, .co), writes the output there and re-assembles the .o / .co.
"""
import argparse
import glob
import os
import re
import shutil
import subprocess
import sys
import tempfile

HASH = re.compile(r'\b(label_[A-Za-z0-9_]*?)_([A-Za-z0-9]{16})\b')


def label_map(text):
    """{(prefix, hash): canonical} numbered per prefix in first-appearance order."""
    seen, per = {}, {}
    for m in HASH.finditer(text):
        k = (m.group(1), m.group(2))
        if k not in seen:
            per[k[0]] = per.get(k[0], 0) + 1
            seen[k] = f'{k[0]}_H{per[k[0]]:04d}'
    return seen


def normalize(text):
    mp = label_map(text)
    return HASH.sub(lambda m: mp[(m.group(1), m.group(2))], text), mp


def denormalize(text, mp):
    back = {v: f'{p}_{h}' for (p, h), v in mp.items()}
    return re.sub(r'\blabel_[A-Za-z0-9_]*?_H\d{4}\b', lambda m: back.get(m.group(0), m.group(0)), text)


def kernel_name(text):
    m = re.search(r'^\.globl\s+(\S+)', text, re.M)
    return m.group(1) if m else None


def build(gen_text, base_text, target_text):
    gen_n, gen_map = normalize(gen_text)
    base_n, _ = normalize(base_text)
    tgt_n, _ = normalize(target_text)
    if gen_n == base_n:
        print('gen matches recipe base exactly (labels normalized): using target')
        out_n = tgt_n
    else:
        print('gen differs from recipe base: applying base->target diff with patch')
        with tempfile.TemporaryDirectory() as d:
            b, t, g = (os.path.join(d, n) for n in ('base.s', 'target.s', 'gen.s'))
            for p, s in ((b, base_n), (t, tgt_n), (g, gen_n)):
                open(p, 'w').write(s)
            diff = subprocess.run(['diff', '-u', b, t], capture_output=True, text=True).stdout
            r = subprocess.run(['patch', '--no-backup-if-mismatch', '-r', '-', g],
                               input=diff, capture_output=True, text=True)
            print(r.stdout.strip())
            if r.returncode != 0:
                sys.exit('patch failed; gen is too far from the recipe base')
            out_n = open(g).read()
    leftover = re.findall(r'\blabel_[A-Za-z0-9_]*?_H\d{4}\b', denormalize(out_n, gen_map))
    if leftover:
        sys.exit(f'labels without a gen counterpart: {sorted(set(leftover))[:5]}')
    return denormalize(out_n, gen_map)


def install(out_dir, text):
    s = glob.glob(os.path.join(out_dir, '1_BenchmarkProblems/*/00_Final/caches/*/source/build_tmp/SOURCE/assembly/*.s'))
    if len(s) != 1:
        sys.exit(f'expected one cache .s under {out_dir}, found {len(s)}')
    s = s[0]
    src = s.split('/build_tmp/')[0]
    o, co = s[:-2] + '.o', os.path.join(src, 'library/gfx1250/TensileLibrary_gfx1250.co')
    for p in (s, o, co):
        if not os.path.exists(p + '.gen'):
            shutil.copy2(p, p + '.gen')
    open(s, 'w').write(text)
    ac = '/opt/rocm/bin/amdclang'
    with tempfile.TemporaryDirectory() as d:
        to, tco = os.path.join(d, 'it.o'), os.path.join(d, 'it.co')
        subprocess.run([ac, '-x', 'assembler', '--target=amdgcn-amd-amdhsa', '-mcode-object-version=4', '-c',
                        '-Xclangas', '-target-feature', '-Xclangas', '+real-true16', '-mcpu=gfx1250',
                        '-mno-wavefrontsize64', s, '-o', to], check=True)
        subprocess.run([ac, '--target=amdgcn-amd-amdhsa', '-Xlinker', '--build-id=sha1', to, '-o', tco], check=True)
        shutil.copy2(to, o)
        shutil.copy2(tco, co)
    print(f'installed {s}\n  rebuilt {o}\n  rebuilt {co}\n  originals kept as *.gen')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('recipe')
    ap.add_argument('gen')
    ap.add_argument('-o', '--out')
    ap.add_argument('--install')
    a = ap.parse_args()
    base_text = open(os.path.join(a.recipe, 'base.s')).read()
    target_text = open(os.path.join(a.recipe, 'target.s')).read()
    gen_text = open(a.gen).read()
    if kernel_name(gen_text) != kernel_name(base_text):
        sys.exit('kernel name differs from the recipe base (different parameters?)')
    out = build(gen_text, base_text, target_text)
    if a.out:
        open(a.out, 'w').write(out)
        print(f'wrote {a.out}')
    if a.install:
        install(a.install, out)


if __name__ == '__main__':
    main()
