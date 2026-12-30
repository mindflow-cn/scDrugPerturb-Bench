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
from scipy.sparse import csr_matrix
from scipy.stats import ttest_ind

VC_DIR = Path(__file__).resolve().parent
if str(VC_DIR) not in sys.path:
    sys.path.insert(0, str(VC_DIR))

from common import (
    compute_top_k_de_metrics,
    compute_welch_ttest_sig_mask,
    group_means_and_stds,
)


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

    def test_sig_mask_filtering_and_fallback(self):
        # 8 genes: indices 0,1 have huge |delta| but are NOT significant;
        # indices 2,3,4,5 are significant with smaller |delta|.
        dr = np.array([10.0, -9.0, 4.0, -3.0, 2.0, -1.0, 0.5, -0.2])
        # Opposite sign on noisy genes 0,1; matching sign on significant genes 2,3,4,5.
        dp = np.array([-10.0, 9.0, 4.0, -3.0, 2.0, -1.0, 0.5, -0.2])
        sig_enough = np.array([False, False, True, True, True, True, False, False])

        # With >= k (4) significant genes: only {2,3,4,5} selected for real -> dir_acc = 1.0
        # Pred top-4 by |dp| is {0,1,2,3}, overlap with {2,3,4,5} is {2,3} -> F1 = 0.5
        f1, dir_acc = compute_top_k_de_metrics(dr, dp, top_k=4, sig_mask=sig_enough)
        self.assertAlmostEqual(f1, 0.5, places=12)
        self.assertAlmostEqual(dir_acc, 1.0, places=12)

        # With < k (3 < 4) significant genes: fallback to all non-zero genes {0,1,2,3}
        # Pred signs match on {2,3} and disagree on {0,1} -> dir_acc = 0.5; F1 = 1.0
        sig_few = np.array([False, False, True, True, True, False, False, False])
        f1_fb, dir_fb = compute_top_k_de_metrics(dr, dp, top_k=4, sig_mask=sig_few)
        self.assertAlmostEqual(f1_fb, 1.0, places=12)
        self.assertAlmostEqual(dir_fb, 0.5, places=12)

        with self.assertRaises(ValueError):
            compute_top_k_de_metrics(dr, dp, top_k=4, sig_mask=np.ones(3, dtype=bool))

    def test_welch_ttest_streaming_matches_scipy_dense_sparse_and_nan(self):
        rng = np.random.default_rng(123)
        n_ctrl, n_pert, n_genes = 25, 30, 80
        ctrl = rng.normal(loc=1.5, scale=0.6, size=(n_ctrl, n_genes))
        pert = rng.normal(loc=1.5, scale=0.9, size=(n_pert, n_genes))
        pert[:, :20] += 0.8  # truly shifted
        # Edge cases: constant equal, constant unequal, all-zero
        ctrl[:, 20] = 1.3
        pert[:, 20] = 1.3
        ctrl[:, 21] = 1.3
        pert[:, 21] = 2.0
        ctrl[:, 22] = 0.0
        pert[:, 22] = 0.0

        obs = pd.DataFrame(
            {"pert_name": ["CTRL"] * n_ctrl + ["P1"] * n_pert},
            index=[f"c{i}" for i in range(n_ctrl + n_pert)],
        )
        var = pd.DataFrame(index=[f"G{i}" for i in range(n_genes)])
        perts = np.array(["CTRL", "P1"], dtype=str)

        _, p_ref = ttest_ind(ctrl, pert, axis=0, equal_var=False, nan_policy="omit")
        mask_ref = np.isfinite(p_ref) & (p_ref < 0.05)

        # Dense with small chunk_size to exercise multi-chunk Chan combination
        ad_dense = ad.AnnData(X=np.vstack([ctrl, pert]), obs=obs, var=var)
        m_d, s_d, c_d = group_means_and_stds(ad_dense, "pert_name", perts, chunk_size=7)
        mask_d = compute_welch_ttest_sig_mask(m_d[0], s_d[0], c_d[0], m_d[1], s_d[1], c_d[1], 0.05)
        # Gene 20 is identical constant (1.3 vs 1.3): guard ensures False (while raw
        # scipy ttest_ind can spuriously report p<0.05 due to 1-ULP cancellation).
        self.assertFalse(bool(mask_d[20]))
        self.assertTrue(bool(mask_d[21]))
        self.assertFalse(bool(mask_d[22]))
        non_const_equal = np.arange(n_genes) != 20
        self.assertTrue(np.array_equal(mask_d[non_const_equal], mask_ref[non_const_equal]))

        # Sparse CSR (zero out 70% entries to mirror scRNA-seq sparsity)
        ctrl_sp = np.where(rng.random(ctrl.shape) < 0.7, 0.0, np.abs(ctrl))
        pert_sp = np.where(rng.random(pert.shape) < 0.7, 0.0, np.abs(pert))
        pert_sp[:, :20] += 1.0
        ctrl_sp[:, 20] = 0.0
        pert_sp[:, 20] = 0.0
        _, p_ref_sp = ttest_ind(ctrl_sp, pert_sp, axis=0, equal_var=False, nan_policy="omit")
        mask_ref_sp = np.isfinite(p_ref_sp) & (p_ref_sp < 0.05)
        ad_sp = ad.AnnData(X=csr_matrix(np.vstack([ctrl_sp, pert_sp])), obs=obs, var=var)
        m_s, s_s, c_s = group_means_and_stds(ad_sp, "pert_name", perts, chunk_size=9)
        mask_s = compute_welch_ttest_sig_mask(m_s[0], s_s[0], c_s[0], m_s[1], s_s[1], c_s[1], 0.05)
        self.assertTrue(np.array_equal(mask_s, mask_ref_sp))

        # Dense with NaNs (nan_policy='omit')
        ctrl_nan = ctrl.copy()
        pert_nan = pert.copy()
        ctrl_nan[0, :5] = np.nan
        pert_nan[1:4, 2:10] = np.nan
        _, p_ref_nan = ttest_ind(ctrl_nan, pert_nan, axis=0, equal_var=False, nan_policy="omit")
        mask_ref_nan = np.isfinite(p_ref_nan) & (p_ref_nan < 0.05)
        ad_nan = ad.AnnData(X=np.vstack([ctrl_nan, pert_nan]), obs=obs, var=var)
        m_n, s_n, c_n = group_means_and_stds(ad_nan, "pert_name", perts, chunk_size=7)
        mask_n = compute_welch_ttest_sig_mask(m_n[0], s_n[0], c_n[0], m_n[1], s_n[1], c_n[1], 0.05)
        self.assertFalse(bool(mask_n[20]))
        self.assertTrue(np.array_equal(mask_n[non_const_equal], mask_ref_nan[non_const_equal]))

        # n=1 edge case -> all False (not significant)
        mask_n1 = compute_welch_ttest_sig_mask(m_d[0], np.full(n_genes, np.nan), 1, m_d[1], s_d[1], c_d[1], 0.05)
        self.assertFalse(bool(mask_n1.any()))

    def test_end_to_end_cli_consistency(self):
        with tempfile.TemporaryDirectory(prefix="test_vc_top50_") as tmp:
            tmp_path = Path(tmp)
            rng = np.random.default_rng(7)
            n_genes = 100
            n_cells = 16
            genes = [f"G{i}" for i in range(n_genes)]

            # Construct synthetic control & two perturbations:
            # 1) DRUG_SIG: 55 significant genes (indices 10..64, low noise) +
            #    10 noisy non-significant genes (indices 0..9, huge variance & large delta).
            #    Pred flips sign on noisy genes 0..9 and on 10 of the 50 top significant genes.
            # 2) DRUG_FALLBACK: only 5 significant genes (< 50), so it falls back to all genes.
            ctrl = np.abs(rng.normal(loc=2.0, scale=0.05, size=(n_cells, n_genes)))

            # DRUG_SIG real cells
            drug_sig_real = ctrl.copy()
            # Noisy non-significant genes 0..9: single large outlier cell gives large mean shift
            # (+3.0 > max clean shift 1.5) yet huge variance so Welch's t-test p > 0.5 >> 0.05.
            drug_sig_real[:, :10] = 0.0
            drug_sig_real[0, :10] = 80.0
            # Significant genes 10..64: clean low-noise shifts
            sig_shifts = rng.choice([-1.0, 1.0], size=55) * np.linspace(1.5, 0.4, 55)
            drug_sig_real[:, 10:65] = np.clip(ctrl[:, 10:65] + sig_shifts[None, :], 0.0, None)

            # DRUG_SIG pred cells: wrong sign on noisy genes 0..9, wrong sign on 10..19, right on 20..64
            drug_sig_pred = drug_sig_real.copy()
            dr_sig_noisy = drug_sig_real[:, :10].mean(axis=0) - ctrl[:, :10].mean(axis=0)
            drug_sig_pred[:, :10] = np.clip(ctrl[:, :10] - dr_sig_noisy[None, :], 0.0, None)
            drug_sig_pred[:, 10:20] = np.clip(ctrl[:, 10:20] - sig_shifts[:10][None, :], 0.0, None)

            # DRUG_FALLBACK real & pred cells (only 5 truly significant genes)
            drug_fb_real = ctrl.copy()
            fb_shifts = np.array([1.2, -1.1, 1.0, -0.9, 0.8])
            drug_fb_real[:, :5] = np.clip(ctrl[:, :5] + fb_shifts[None, :], 0.0, None)
            drug_fb_real[:, 5:] = np.clip(
                ctrl[:, 5:] + rng.normal(0.0, 0.01, size=(n_cells, n_genes - 5)), 0.0, None
            )
            drug_fb_pred = drug_fb_real.copy()
            drug_fb_pred[:, :2] = np.clip(ctrl[:, :2] - fb_shifts[:2][None, :], 0.0, None)

            real_x = np.vstack([ctrl, drug_sig_real, drug_fb_real])
            pred_x = np.vstack([ctrl, drug_sig_pred, drug_fb_pred])
            obs = pd.DataFrame(
                {"pert_name": ["CTRL"] * n_cells + ["DRUG_SIG"] * n_cells + ["DRUG_FALLBACK"] * n_cells},
                index=[f"c{i}" for i in range(3 * n_cells)],
            )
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

            # Also run compute_effect_metrics.py before compute_de_metrics.py to verify
            # cache compatibility when _cache_means_*.npy pre-exists without stds/counts.
            out_mod = tmp_path / "out_mod"
            subprocess.run(
                [
                    sys.executable,
                    str(VC_DIR / "compute_effect_metrics.py"),
                    "--adata-real", str(real_h5),
                    "--adata-pred", str(pred_h5),
                    "--outdir", str(out_mod),
                    "--control-pert", "CTRL",
                ],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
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

            per_df = pd.read_csv(out_main / "vc_metrics_per_perturbation.csv").set_index("perturbation")
            agg_df = pd.read_csv(out_main / "vc_metrics_aggregate.csv").set_index("metric")
            csv_json = json.loads((out_main / "csv_metrics.json").read_text(encoding="utf-8"))
            mod_df = pd.read_csv(out_mod / "metric_de.csv").set_index("perturbation")

            for col in ("de_f1_top50", "top50_degs_dir_acc"):
                self.assertIn(col, per_df.columns)
                self.assertIn(col, agg_df.index)
                self.assertIn(col, mod_df.columns)
                for pert in ("DRUG_SIG", "DRUG_FALLBACK"):
                    self.assertAlmostEqual(
                        float(per_df.loc[pert, col]), float(mod_df.loc[pert, col]), places=12
                    )

            self.assertAlmostEqual(
                csv_json["metrics"]["DE F1 Top-50 Up"], float(per_df["de_f1_top50"].mean()), places=12
            )
            self.assertAlmostEqual(
                csv_json["metrics"]["Top-50 DEGs Dir Acc Up"],
                float(per_df["top50_degs_dir_acc"].mean()),
                places=12,
            )

            # Verify against direct scipy.stats.ttest_ind on float32-reloaded arrays
            ctrl_f32 = real_x[:n_cells].astype(np.float32)
            for pert, sl in (("DRUG_SIG", slice(n_cells, 2 * n_cells)), ("DRUG_FALLBACK", slice(2 * n_cells, 3 * n_cells))):
                r_pert = real_x[sl].astype(np.float32)
                p_pert = pred_x[sl].astype(np.float32)
                p_ctrl = pred_x[:n_cells].astype(np.float32)
                _, pvals = ttest_ind(ctrl_f32, r_pert, axis=0, equal_var=False, nan_policy="omit")
                sig_mask = np.isfinite(pvals) & (pvals < 0.05)
                dr = r_pert.mean(axis=0, dtype=np.float64) - ctrl_f32.mean(axis=0, dtype=np.float64)
                dp = p_pert.mean(axis=0, dtype=np.float64) - p_ctrl.mean(axis=0, dtype=np.float64)
                exp_f1, exp_dir = compute_top_k_de_metrics(dr, dp, top_k=50, sig_mask=sig_mask)
                self.assertAlmostEqual(float(per_df.loc[pert, "de_f1_top50"]), exp_f1, places=12)
                self.assertAlmostEqual(float(per_df.loc[pert, "top50_degs_dir_acc"]), exp_dir, places=12)

            # Confirm DRUG_SIG genuinely filtered out the 10 noisy genes (dir_acc = 40/50 = 0.8 vs 30/50 = 0.6 unfiltered)
            self.assertAlmostEqual(float(per_df.loc["DRUG_SIG", "top50_degs_dir_acc"]), 0.8, places=12)


if __name__ == "__main__":
    unittest.main()
