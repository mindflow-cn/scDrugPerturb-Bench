# scFM Embedding Code Archive

This directory archives the code files and Markdown description files that were **added or modified** when generating embeddings with each foundation model in the scFM project. It is intended to preserve the working record.

Archive source: model directories under `/home/user/redacted/scFM/`.

## Directory Structure

```
embedding_archive/
├── README.md                      # This document
├── emb_merge.md                   # Merge task description
├── merge_emb.py                   # Script for merging each model's embeddings (emb_iid -> emb_data)
├── merge_pca_emb.py               # PCA embedding merge script
├── Geneformer/                    # Geneformer embedding code and description
├── nicheformer/                   # nicheformer embedding code and description
├── scFoundation/                  # scFoundation embedding code and description
├── scgpt/                         # scGPT embedding code and description
├── scimilarity/                   # scimilarity embedding code and description
├── stack/                         # stack description file
├── State-SE/                      # State-SE description file and top-level preprocessing scripts
├── transcriptformer/              # transcriptformer embedding code and description
└── pca/                           # PCA baseline embedding code and description
```

## Archived Contents by Model

### Root Directory (Merge-Related)
- `emb_merge.md` - Merge task description file
- `merge_emb.py` - Merges each model's train/test embeddings under `emb_iid/` into `emb_data/`
- `merge_pca_emb.py` - Merges the train/test embeddings from `emb_iid/PCA` into `emb_data/PCA`

### Geneformer/
- `gene_extract_embeddings.py` - Single-process Geneformer embedding extraction script
- `gene_extract_embeddings_parallel.py` - Parallel version
- `gene_worker.py` / `gene_worker_fast.py` / `gene_worker_overflow.py` - Parallel worker scripts
- `emb_gen_geneformer.md` - Task description
- `tokenizer_MODIFIED.py` - **Modified version**: adapted version of `geneformer/geneformer/tokenizer.py` from the model repository (git status marker `M`)

### nicheformer/
- `generate_embeddings.py` - From `scripts/generate_embeddings.py`
- `emb_gen_nicheformer.md` - Task description

### scFoundation/
- `run_emb_gen.py` / `run_emb_gen_helper.py` - Embedding generation scripts; the latter is a GPU-subset batch-processing variant
- `emb_gen_scf.md` - Task description
- `load_MODIFIED.py` - **Modified version**: adapted version of `model/load.py` from the model repository (git status marker `M`)

### scgpt/
- `emb_gen.md` - Task description from the model repository
- `run_embedding.py` - scGPT embedding generation script located in the scFM root directory
- `run_emb_iid.py` - Control-group embedding generation for IID data
- `run_emb_iid_gt.py` - Ground-truth-group embedding generation for IID data

> The core scGPT embedding function, `scgpt/tasks/cell_emb.py`, is included in the original repository and was not modified, so it is not archived here.

### scimilarity/
- `generate_embeddings.py` - From `scripts/generate_embeddings.py`
- `emb_gen_sci.md` - Task description

### stack/
- `emb_gen_stack.md` - Task description
> stack reuses the existing `src/stack/cli/embedding.py` in its repository. No new code was added, so only the description file is archived.

### State-SE/
- `emb_gen_se.md` - Task description from `train_md/`
- `realign_genes_fast.py` / `realign_genes_union.py` - Gene-space realignment scripts using union alignment
- `prepare_combined_data.py` / `prepare_combined_scgpt.py` - Downstream training data preparation
- `merge_union_files.py` - Merges train/test files
- `generate_toml.py` / `generate_toml_scgpt.py` / `generate_toml_union.py` - Generates downstream training TOML configurations
- `launch_scf.py` / `launch_scgpt.py` - Launch scripts
- `monitor_bg.sh` / `monitor_progress.py` - Background monitoring
- `split_predictions.py` - Splits prediction results
- `patches/fix_dataloader.py` - Patch for fixing the dataloader
> Note: the `state` directory is not a git repository, so newly added files cannot be identified through git. The files above are judged by content to be newly added scripts related to embedding or downstream training.

### transcriptformer/
- `generate_embeddings.py` / `generate_embeddings_fast.py` - Embedding generation scripts; the latter speeds up processing by reading the MyGene cache from the former
- `launch_3gpu.sh` / `launch_multi_gpu.sh` - Multi-GPU launch scripts
- `emb_gen_tran.md` - Task description

### pca/
- `run_pca_embedding.py` - PCA baseline embedding generation script
- `emb_gen_pca.md` - Task description

## Notes

- This archive only contains copied files and does not affect files in the original model repositories.
- `*_MODIFIED.py` files are core files from the model repositories that were modified to support the embedding workflow. Their original names are retained for easier comparison.
- For embedding details of each model, including layers used, pooling, missing-gene handling, and gene-space alignment, see `embedding_details.md` in the project root.
