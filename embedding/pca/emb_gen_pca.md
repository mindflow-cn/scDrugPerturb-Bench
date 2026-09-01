## Task Overview

Use the specified pretrained model to convert the data into embedding data.

## Data

The `/data0/redacted_result/iid/train/` directory stores expression matrices for all drug perturbation data. Each subdirectory contains three files:

    1. `control.h5ad`: stores the expression matrix for the control group.

    2. `ground_truth.h5ad`: stores the expression matrix after drug perturbation. The indices in the `orig.ident` column correspond to fields in the `test_case.json` file in the same directory: when `perturb_var` is `dose`, the values in `orig.ident` match the values in `dose_groups`; when `perturb_var` is `time`, the indices in `orig.ident` are the values in `time_groups`.

    3. `test_case.json`: stores metadata for the drug perturbation. `smiles` represents the SMILES string of the perturbing drug. `perturb_var` represents the perturbation parameter: when `perturb_var` is `dose`, the perturbation parameter for the case is dose, and the expression matrix for the corresponding dose perturbation is extracted using the values in `dose_groups`; when `perturb_var` is `time`, the perturbation parameter is time, and the expression matrix for the corresponding time perturbation is extracted using the values in `time_groups`. `relation` represents the direction of the key genes in the `target_gene` column.

The test set is located at `/data0/redacted_result/iid/test/`. Its directory structure and files are the same as those of the training set.


## Model

Pretrained PCA.  To create a ‘pretrained’ PCA approach, we first subset each pretraining dataset to just include HVGs found by using the scanpy package, and we then computed the top 50 principal components of the resulting matrix. For all tasks, each evaluation dataset was projected onto these 50 principal components, and the corresponding vectors were used as embeddings.

## Embedding Output

1. Use the specified model to convert the h5ad data in all subdirectories under `/data0/redacted_result/iid/train/` into corresponding embeddings, and save them to `/data0/redacted_result/emb_iid/PCA/train/`.

2. Use the specified pretrained model to convert the h5ad data in all subdirectories under `/data0/redacted_result/iid/test/` into corresponding embeddings, and save them to `/data0/redacted_result/emb_iid/PCA/test/`.

3. The file structures under `/data0/redacted_result/emb_iid/PCA/train/` and `/data0/redacted_result/emb_iid/PCA/test/` are similar to the original directory structure. Each subdirectory has the same name as the corresponding original subdirectory and contains embeddings for the control group, embeddings for `ground_truth.h5ad`, and the `test_case.json` file.
