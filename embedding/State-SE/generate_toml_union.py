#!/usr/bin/env python3
"""Generate TOML for union-gene-aligned data."""
import os, anndata as ad

TRAIN_DIR = "/data1/redacted/combined_iid_union/scFoundation/train"
TEST_DIR = "/data1/redacted/combined_iid_union/scFoundation/test"
OUTPUT_TOML = "/data1/redacted/combined_iid_union/scFoundation/train_iid.toml"

os.makedirs(os.path.dirname(OUTPUT_TOML), exist_ok=True)

train_files = sorted([f for f in os.listdir(TRAIN_DIR) if f.endswith('.h5ad')])
test_files = sorted([f for f in os.listdir(TEST_DIR) if f.endswith('.h5ad')])

lines = ["[datasets]"]
for f in train_files:
    bid = f.replace('.h5ad', '')
    lines.append(f'"{bid}_train" = "{os.path.join(TRAIN_DIR, f)}"')
for f in test_files:
    bid = f.replace('.h5ad', '')
    lines.append(f'"{bid}_test" = "{os.path.join(TEST_DIR, f)}"')

lines.append("")
lines.append("[training]")
for f in train_files:
    bid = f.replace('.h5ad', '')
    lines.append(f'"{bid}_train" = "train"')

lines.append("")
lines.append("[zeroshot]")
for f in test_files:
    bid = f.replace('.h5ad', '')
    fpath = os.path.join(TEST_DIR, f)
    adata = ad.read_h5ad(fpath)
    cell_types = list(adata.obs['cell_type'].unique())
    ct = cell_types[0].replace('"', '\\"')
    lines.append(f'"{bid}_test.{ct}" = "test"')

lines.append("")
lines.append("[fewshot]")

with open(OUTPUT_TOML, 'w') as f:
    f.write('\n'.join(lines) + '\n')

print(f"TOML: {OUTPUT_TOML} ({len(train_files)} train + {len(test_files)} test)")
