"""
Monkey-patches to fix cell_load dataloader issues for large datasets.

Fixes:
1. _sample_consecutive_controls: handle n_samples > pool_size
2. skip consecutive-group validation (merged files have non-consecutive groups)
3. __getitems__: always include 'ctrl_idx' key
4. _create_dataloader: use persistent_workers=False
"""
import numpy as np
import logging

logger = logging.getLogger(__name__)


def apply_patches():
    """Apply all monkey-patches. Call before creating PerturbationDataModule."""

    # ---- Fix 1: _sample_consecutive_controls ----
    from cell_load.mapping_strategies import random as rand_mod

    _original_sample = rand_mod.RandomMappingStrategy._sample_consecutive_controls

    def _fixed_sample_consecutive(self, pool, n_samples):
        pool_size = len(pool)
        if pool_size == 0 or n_samples <= 0:
            return np.array([], dtype=np.int64)
        if n_samples <= pool_size:
            return _original_sample(self, pool, n_samples)
        # When n_samples exceeds pool_size, sample with replacement
        return np.random.choice(pool, size=n_samples, replace=True).astype(np.int64)

    rand_mod.RandomMappingStrategy._sample_consecutive_controls = (
        _fixed_sample_consecutive
    )

    # ---- Fix 2: skip consecutive-group validation ----
    from cell_load.data_modules import samplers

    samplers.PerturbationBatchSampler._validate_file_level_consecutive_groups = (
        lambda self: None
    )

    # ---- Fix 3: __getitems__ always include ctrl_idx ----
    from cell_load.dataset import _perturbation as pert_mod

    _original_getitems = pert_mod.PerturbationDataset.__getitems__

    def _fixed_getitems(self, indices):
        samples = _original_getitems(self, indices)
        for s in samples:
            if "ctrl_idx" not in s:
                s["ctrl_idx"] = -1
        return samples

    pert_mod.PerturbationDataset.__getitems__ = _fixed_getitems

    # ---- Fix 4: persistent_workers=False in _create_dataloader ----
    from cell_load.data_modules import perturbation_dataloader as dl_mod

    _original_create_dataloader = dl_mod.PerturbationDataModule._create_dataloader

    def _fixed_create_dataloader(
        self, datasets, test=False, batch_size=None
    ):
        import torch
        from functools import partial
        from cell_load.dataset import PerturbationDataset, MetadataConcatDataset
        from cell_load.data_modules.samplers import PerturbationBatchSampler

        use_exp_counts = getattr(self, "exp_counts", False)
        collate_fn = partial(
            PerturbationDataset.collate_fn, exp_counts=use_exp_counts
        )

        ds = MetadataConcatDataset(datasets)
        use_batch = self.basal_mapping_strategy == "batch"
        batch_size = batch_size or (1 if test else self.batch_size)

        sampler = PerturbationBatchSampler(
            dataset=ds,
            batch_size=batch_size,
            drop_last=self.drop_last,
            cell_sentence_len=self.cell_sentence_len,
            test=test,
            use_batch=use_batch,
            use_consecutive_loading=self.use_consecutive_loading,
            downsample_cells=self.downsample_cells,
        )

        return torch.utils.data.DataLoader(
            ds,
            batch_sampler=sampler,
            num_workers=self.num_workers,
            collate_fn=collate_fn,
            pin_memory=True,
            prefetch_factor=2 if not test and self.num_workers > 0 else None,
            persistent_workers=False,  # FIXED: was causing deadlocks
            worker_init_fn=dl_mod._worker_init_fn
            if self.num_workers > 0
            else None,
        )

    dl_mod.PerturbationDataModule._create_dataloader = _fixed_create_dataloader

    logger.info("cell_load dataloader patches applied successfully")
