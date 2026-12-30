import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

VC_DIR = Path(__file__).resolve().parent
if str(VC_DIR) not in sys.path:
    sys.path.insert(0, str(VC_DIR))

from common import compute_top_k_de_metrics


class TestTop50DEMetrics(unittest.TestCase):
    def test_perfect_match_and_opposite_sign(self):
        rng = np.random.default_rng(0)
        delta_real = rng.normal(size=120)
        delta_real[0] = 5.0
        delta_real[1] = -4.5

        f1, dir_acc = compute_top_k_de_metrics(delta_real, delta_real, top_k=50)
        self.assertAlmostEqual(f1, 1.0, places=12)
        self.assertAlmostEqual(dir_acc, 1.0, places=12)

        f1_neg, dir_neg = compute_top_k_de_metrics(delta_real, -delta_real, top_k=50)
        self.assertAlmostEqual(f1_neg, 1.0, places=12)
        self.assertAlmostEqual(dir_neg, 0.0, places=12)

    def test_partial_overlap_and_direction(self):
        # 10 genes; top-4 real are indices 0,1,2,3 (magnitudes 10, 9, 8, 7)
        # top-4 pred are indices 0,1,4,5 (magnitudes 10, 9, 8, 7)
        # overlap = {0, 1} -> F1 = 2*2 / (4+4) = 0.5
        # signs on {0,1,2,3}: idx 0 same (+/+), idx 1 opposite (-/+), idx 2 same (+/+), idx 3 zero pred (0 != -) -> 2/4 = 0.5
        dr = np.array([10.0, -9.0, 8.0, -7.0, 1.0, -1.0, 0.0, 0.0, 0.0, 0.0])
        dp = np.array([10.0, 9.0, 0.5, 0.0, -8.0, 7.0, 0.0, 0.0, 0.0, 0.0])
        f1, dir_acc = compute_top_k_de_metrics(dr, dp, top_k=4)
        self.assertAlmostEqual(f1, 0.5, places=12)
        self.assertAlmostEqual(dir_acc, 0.5, places=12)

    def test_edge_cases(self):
        zeros = np.zeros(20, dtype=np.float64)
        f1, dir_acc = compute_top_k_de_metrics(zeros, zeros, top_k=50)
        self.assertAlmostEqual(f1, 1.0, places=12)
        self.assertTrue(math.isnan(dir_acc))

        dr = np.zeros(20, dtype=np.float64)
        dr[:3] = [3.0, -2.0, 1.0]
        f1_z, dir_z = compute_top_k_de_metrics(dr, zeros, top_k=50)
        self.assertAlmostEqual(f1_z, 0.0, places=12)
        self.assertAlmostEqual(dir_z, 0.0, places=12)

        # Fewer non-zero genes than top_k (3 real vs 5 pred, 2 overlap -> 2*2/(3+5)=0.5)
        dp = np.zeros(20, dtype=np.float64)
        dp[:5] = [3.0, 2.0, -0.1, 5.0, -4.0]  # non-zero indices: 0,1,2,3,4; overlap with {0,1,2} is 3 -> 2*3/(3+5)=0.75
        f1_f, dir_f = compute_top_k_de_metrics(dr, dp, top_k=50)
        self.assertAlmostEqual(f1_f, 6.0 / 8.0, places=12)
        self.assertAlmostEqual(dir_f, 1.0 / 3.0, places=12)

        with self.assertRaises(ValueError):
            compute_top_k_de_metrics(dr, dp, top_k=0)

    def test_end_to_end_cli_consistency(self):
        with tempfile.TemporaryDirectory(prefix="test_vc_top50_") as tmp:
            tmp_path = Path(tmp)
            rng = np.random.default_rng(7)
            n_genes = 100
            genes = [f"G{i}" for i in range(n_genes)]

            # Construct synthetic control & treated matrices
            ctrl = np.abs(rng.normal(loc=1.0, scale=0.2, size=(12, n_genes)))
            real_shift = np.zeros(n_genes)
            real_shift[:60] = rng.choice([-1.0, 1.0], size=60) * np.linspace(2.0, 0.1, 60)
            pred_shift = real_shift.copy()
            # Flip 10 of top 50 signs and perturb last 25 of top 50
            pred_shift[:10] *= -1.0
            pred_shift[25:50] *= 0.01
            pred_shift[60:85] = 1.5

            real_x = np.vstack([ctrl, np.clip(ctrl + real_shift[None, :], 0.0, None)])
            pred_x = np.vstack([ctrl, np.clip(ctrl + pred_shift[None, :], 0.0, None)])
            obs = pd.DataFrame({"pert_name": ["CTRL"] * 12 + ["DRUG_A"] * 12}, index=[f"c{i}" for i in range(24)])
            var = pd.DataFrame(index=genes)

            real_h5 = tmp_path / "real.h5ad"
            pred_h5 = tmp_path / "pred.h5ad"
            ad.AnnData(X=real_x.astype(np.float32), obs=obs, var=var).write_h5ad(real_h5)
            ad.AnnData(X=pred_x.astype(np.float32), obs=obs, var=var).write_h5ad(pred_h5)

            gmt_path = tmp_path / "toy.gmt"
            gmt_path.write_text(
                "PW_1\tdesc\t" + "\t".join(genes[:25]) + "\n"
                "PW_2\tdesc\t" + "\t".join(genes[25:50]) + "\n",
                encoding="utf-8",
            )

            out_main = tmp_path / "out_main"
            subprocess.run(
                [
                    sys.executable,
                    str(VC_DIR / "run_vc_eval.py"),
                    "--adata-real", str(real_h5),
                    "--adata-pred", str(pred_h5),
                    "--outdir", str(out_main),
                    "--control-pert", "CTRL",
                    "--gmt-path", str(gmt_path),
                    "--gsea-n-perm", "50",
                    "--n-jobs", "1",
                ],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )

            out_mod = tmp_path / "out_mod"
            subprocess.run(
                [
                    sys.executable,
                    str(VC_DIR / "compute_de_metrics.py"),
                    "--adata-real", str(real_h5),
                    "--adata-pred", str(pred_h5),
                    "--outdir", str(out_mod),
                    "--control-pert", "CTRL",
                ],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )

            per_df = pd.read_csv(out_main / "vc_metrics_per_perturbation.csv")
            agg_df = pd.read_csv(out_main / "vc_metrics_aggregate.csv").set_index("metric")
            csv_json = json.loads((out_main / "csv_metrics.json").read_text(encoding="utf-8"))
            mod_df = pd.read_csv(out_mod / "metric_de.csv")

            for col in ("de_f1_top50", "top50_degs_dir_acc"):
                self.assertIn(col, per_df.columns)
                self.assertIn(col, agg_df.index)
                self.assertIn(col, mod_df.columns)
                self.assertAlmostEqual(float(per_df[col].iloc[0]), float(mod_df[col].iloc[0]), places=12)

            self.assertAlmostEqual(csv_json["metrics"]["DE F1 Top-50 Up"], float(per_df["de_f1_top50"].iloc[0]), places=12)
            self.assertAlmostEqual(csv_json["metrics"]["Top-50 DEGs Dir Acc Up"], float(per_df["top50_degs_dir_acc"].iloc[0]), places=12)

            # Verify against direct numpy formula
            dr = real_x[12:].mean(axis=0) - real_x[:12].mean(axis=0)
            dp = pred_x[12:].mean(axis=0) - pred_x[:12].mean(axis=0)
            exp_f1, exp_dir = compute_top_k_de_metrics(dr, dp, top_k=50)
            self.assertAlmostEqual(float(per_df["de_f1_top50"].iloc[0]), exp_f1, places=12)
            self.assertAlmostEqual(float(per_df["top50_degs_dir_acc"].iloc[0]), exp_dir, places=12)


if __name__ == "__main__":
    unittest.main()
