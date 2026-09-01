## Task Overview

Use the specified pretrained model to convert the data into embedding data.

## Data

The `/data0/redacted_result/iid/train/` directory stores expression matrices for all drug perturbation data. Each subdirectory contains three files:

    1. `control.h5ad`: stores the expression matrix for the control group.

    2. `ground_truth.h5ad`: stores the expression matrix after drug perturbation. The indices in the `orig.ident` column correspond to fields in the `test_case.json` file in the same directory: when `perturb_var` is `dose`, the values in `orig.ident` match the values in `dose_groups`; when `perturb_var` is `time`, the indices in `orig.ident` are the values in `time_groups`.

    3. `test_case.json`: stores metadata for the drug perturbation. `smiles` represents the SMILES string of the perturbing drug. `perturb_var` represents the perturbation parameter: when `perturb_var` is `dose`, the perturbation parameter for the case is dose, and the expression matrix for the corresponding dose perturbation is extracted using the values in `dose_groups`; when `perturb_var` is `time`, the perturbation parameter is time, and the expression matrix for the corresponding time perturbation is extracted using the values in `time_groups`. `relation` represents the direction of the key genes in the `target_gene` column.

The test set is located at `/data0/redacted_result/iid/test/`. Its directory structure and files are the same as those of the training set.

## Pretrained Model 

Model code: `/home/user/redacted/state`

Pretrained parameters for the SE-600M model: `/data0/zyh/hf_models/SE-600M`

## Embedding Output

1. Use the specified pretrained model to convert the h5ad data in all subdirectories under `/data0/redacted_result/iid/train/` into corresponding embedding data. After conversion, `control.h5ad` is saved as `control_emb.h5ad`, and `ground_truth.h5ad` is saved as `ground_truth_emb.h5ad`. The output is stored in `/data0/redacted_result/emb_iid/State-SE/train/`.

2. Use the specified pretrained model to convert the h5ad data in all subdirectories under `/data0/redacted_result/iid/test/` into corresponding embeddings. After conversion, `control.h5ad` is saved as `control_emb.h5ad`, and `ground_truth.h5ad` is saved as `ground_truth_emb.h5ad`. The output is stored in `/data0/redacted_result/emb_iid/State-SE/test/`.

3. The file structures under `/data0/redacted_result/emb_iid/State-SE/train/` and `/data0/redacted_result/emb_iid/State-SE/test/` are similar to the original directory structure. Each subdirectory has the same name as the corresponding original subdirectory and contains `control_emb.h5ad`, `ground_truth_emb.h5ad`, and `test_case.json`.
