#!/usr/bin/env python3
"""Generate TOML configuration files for IID ST model training and testing."""

import os
import anndata as ad

TRAIN_DIR = "/data1/redacted/combined_iid/scFoundation/train"
TEST_DIR = "/data1/redacted/combined_iid/scFoundation/test"
OUTPUT_TOML = "/data1/redacted/combined_iid/scFoundation/train_iid.toml"


def generate_toml():
    train_files = sorted([f for f in os.listdir(TRAIN_DIR) if f.endswith('.h5ad')])
    test_files = sorted([f for f in os.listdir(TEST_DIR) if f.endswith('.h5ad')])

    lines = []

    # [datasets] section
    lines.append("[datasets]")
    for f in train_files:
        bid = f.replace('.h5ad', '')
        lines.append(f'"{bid}_train" = "{os.path.join(TRAIN_DIR, f)}"')
    for f in test_files:
        bid = f.replace('.h5ad', '')
        lines.append(f'"{bid}_test" = "{os.path.join(TEST_DIR, f)}"')
    lines.append("")

    # [training] section
    lines.append("[training]")
    for f in train_files:
        bid = f.replace('.h5ad', '')
        lines.append(f'"{bid}_train" = "train"')
    lines.append("")

    # [zeroshot] section - test benchmarks' cell types go to test
    lines.append("[zeroshot]")
    for f in test_files:
        bid = f.replace('.h5ad', '')
        fpath = os.path.join(TEST_DIR, f)
        adata = ad.read_h5ad(fpath)
        cell_types = list(adata.obs['cell_type'].unique())
        # Use the first (should be the only) cell type
        ct = cell_types[0]
        # Escape double quotes in cell type names
        ct_escaped = ct.replace('"', '\\"')
        lines.append(f'"{bid}_test.{ct_escaped}" = "test"')
    lines.append("")

    # [fewshot] section (empty)
    lines.append("[fewshot]")

    # Write
    with open(OUTPUT_TOML, 'w') as f:
        f.write('\n'.join(lines) + '\n')

    print(f"Generated TOML: {OUTPUT_TOML}")
    print(f"Train datasets: {len(train_files)}")
    print(f"Test datasets: {len(test_files)}")


if __name__ == "__main__":
    generate_toml()
