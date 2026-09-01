## Task Overview

Merge the train and test embeddings for the corresponding benchmarks under the same foundation model in `/data0/redacted_result/emb_iid/`.

## Data

The `/data0/redacted_result/emb_iid/` directory stores embedding data from different foundation models. Its directory structure is as follows:

```
/data0/redacted_result/emb_iid/
├── Geneformer
│   ├── test
│   └── train
├── nicheformer
│   ├── test
│   └── train
├── scFoundation
│   ├── test
│   └── train
├── scgpt
│   ├── test
│   └── train
├── scimilarity
│   ├── test
│   └── train
├── stack
│   ├── test
│   └── train
├── State-SE
│   ├── test
│   └── train
└── transcriptformer
    ├── test
    └── train
```

Each foundation model directory contains `train` and `test` folders. Subdirectories with the same names in both folders represent different benchmarks. Each benchmark directory contains drug perturbation embedding data, and each subdirectory contains three files:

    1. `control_emb.h5ad`: stores the expression-matrix embeddings for the control group.

    2. `ground_truth_emb.h5ad`: stores the expression-matrix embeddings after drug perturbation. The indices in the `orig.ident` column correspond to fields in the `test_case.json` file in the same directory: when `perturb_var` is `dose`, the values in `orig.ident` match the values in `dose_groups`; when `perturb_var` is `time`, the indices in `orig.ident` are the values in `time_groups`.

    3. `test_case.json`: stores metadata for the drug perturbation. `smiles` represents the SMILES string of the perturbing drug. `perturb_var` represents the perturbation parameter: when `perturb_var` is `dose`, the perturbation parameter for the case is dose, and the expression matrix for the corresponding dose perturbation is extracted using the values in `dose_groups`; when `perturb_var` is `time`, the perturbation parameter is time, and the expression matrix for the corresponding time perturbation is extracted using the values in `time_groups`. `relation` represents the direction of the key genes in the `target_gene` column.


## Operations and Output

1. Merge the train and test embeddings for the corresponding benchmarks under the same foundation model in `/data0/redacted_result/emb_iid/`. Merge `control_emb.h5ad` files from same-named subdirectories under the `train` and `test` directories into a single file. Merge `ground_truth_emb.h5ad` according to the indices in the `orig.ident` column, then save the merged data to the corresponding directory under `/data0/redacted_result/emb_data/`. For example, merge `/data0/redacted_result/emb_iid/Geneformer/train/32094658_01/control_emb.h5ad` and `/data0/redacted_result/emb_iid/Geneformer/test/32094658_01/control_emb.h5ad` according to the `"C"` values in `orig.ident`; the number of cells should equal the sum of train and test cells. The new file is saved to `/data0/redacted_result/emb_data/Geneformer/32094658_01/control_emb.h5ad`. Apply the same operation to `ground_truth_emb.h5ad`, and keep one copy of `test_case.json`.

2. Process the embedding data for each foundation model under `/data0/redacted_result/emb_iid/` in sequence.
