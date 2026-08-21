#  Generate a Python Program for Direction-stratified Pooled GCS with NS Handling

请基于已有 Python 程序/home/ubuntu/duanshm/eval_scDrugPerturb_bench/mfs/run_gcs_evaluation.py修改，用于计算 **Direction-stratified Pooled Gene-set Coherence Score (dGCS)**，并支持三类 relation：

* `UP`: 真实药物扰动中该基因显著上调
* `DOWN`: 真实药物扰动中该基因显著下调
* `NS`: non-significant，表示真实药物扰动中该基因无显著变化，通常表现为真实效应量的 bootstrap CI 跨 0

该程序用于解决如下问题：

在我们的 literature-derived benchmark 中，很多 test case 只有 1–2 个 target genes，无法稳定计算传统 test case-level GCS。因此，需要在每个 `benchmark_id` 内，将所有预期上调的 gene-condition 单元合并为一个 UP 集合，将所有预期下调的 gene-condition 单元合并为一个 DOWN 集合，并分别计算 pooled GCS。

同时，对于 `relation = NS` 的 gene-condition 单元，不应强行纳入 Spearman GCS，因为其真实效应接近 0，真实效应排序本身不稳定。NS 单元应单独计算 no-change consistency，用于评价模型是否正确预测“无显著变化”。

程序需要支持多 benchmark、多 test case、多 gene、多 dose/time condition，并输出各层级详细结果，便于检查和审计。

---

## 1. 输入数据结构

程序输入包括：

1. `adata_pred`: 模型预测的 AnnData 对象
2. `adata_ctrl`: control 组 AnnData 对象
3. `adata_real`: 真实处理组 AnnData 对象
4. `benchmarks`: list[dict]，每个元素表示一个 benchmark

每个 benchmark 的结构如下：

```python
{
    "benchmark_id": "MB0006LUNG002",
    "sample_system": "",
    "tissue": "Lung",
    "source_type": "cell_line",
    "perturbation_type": "drug",
    "perturbation_name": "erlotinib",
    "default_cell_subset": "",
    "description": "...",
    "test_cases": [
        {
            "test_id": "MB0006LUNG002_NEAT1_UP",
            "target_genes": ["NEAT1", "MALAT1"],
            "perturb_var": "time",
            "control": "[\"0 day\"]",
            "dose_groups": [],
            "time_groups": ["2 day"],
            "relation": "UP"
        },
        {
            "test_id": "MB0006LUNG002_GENE_NS",
            "target_genes": ["GENE1", "GENE2"],
            "perturb_var": "time",
            "control": "[\"0 day\"]",
            "dose_groups": [],
            "time_groups": ["2 day"],
            "relation": "NS"
        }
    ]
}
```

---

## 2. 指标目标

程序需要实现两个相关但不同的指标：

### 2.1 Direction-stratified pooled GCS, dGCS

用于 `UP` 和 `DOWN` 单元。

目标是评价模型是否恢复了同一 benchmark 内，预期上调或下调响应单元的相对效应强弱排序。

对每个 benchmark：

* 将所有 `relation = UP` 的 gene-condition units 合并为 UP group
* 将所有 `relation = DOWN` 的 gene-condition units 合并为 DOWN group
* 分别计算：

[
dGCS_{b,UP}
]

[
dGCS_{b,DOWN}
]

然后：

[
dGCS_b = median({dGCS_{b,UP}, dGCS_{b,DOWN}})
]

只使用有效方向组。

---

### 2.2 No-change Consistency Score, NCS

用于 `relation = NS` 单元。

NS 表示真实药物扰动中该 gene-condition 单元无显著变化，通常表现为：

[
CI_{95%}(\delta^{true}) \ni 0
]

因此，NS 的目标不是恢复排序，而是判断模型是否也预测为无显著变化。

对每个 NS gene-condition unit，定义：

[
NCS_u =
\begin{cases}
1, & \text{if } CI_{95%}(\delta^{pred}_u) \text{ crosses zero} \
0, & \text{otherwise}
\end{cases}
]

也可以额外记录：

[
|\delta^{pred}_u|
]

作为预测残余扰动强度。

对每个 benchmark：

[
NCS_b = mean({NCS_u: u \in NS_b})
]

对整个 dataset：

[
NCS_{dataset} = median({NCS_b})
]

---

## 3. 核心概念：gene-condition unit

合并的最小单位不是单纯 gene，而是 **gene-condition unit**。

一个 gene-condition unit 定义为：

[
u = (benchmark_id, test_id, gene, condition)
]

其中 condition 可以是：

* dose condition，例如 `"1.0 uM"`
* time condition，例如 `"2 day"`


例如：

```python
{
    "test_id": "MB0006LUNG002_NEAT1_UP",
    "target_genes": ["NEAT1", "MALAT1"],
    "time_groups": ["2 day"],
    "relation": "UP"
}
```

应展开为两个 gene-condition units：

```text
(NEAT1, 2 day, UP)
(MALAT1, 2 day, UP)
```

如果：

```python
{
    "target_genes": ["GENE1", "GENE2"],
    "time_groups": ["2 day"],
    "relation": "NS"
}
```

应展开为：

```text
(GENE1, 2 day, NS)
(GENE2, 2 day, NS)
```

---

## 4. 总体计算层级

程序必须按如下层级计算：

```text
gene-condition unit
    → benchmark-direction group / benchmark-NS group
        → benchmark
            → dataset
```

即：

[
u \rightarrow dGCS_{b,r} \rightarrow dGCS_b \rightarrow dGCS_{dataset}
]

以及：

[
u_{NS} \rightarrow NCS_b \rightarrow NCS_{dataset}
]

其中：

* (u): gene-condition unit
* (b): benchmark
* (r \in {UP, DOWN}): direction group

---

## 5. Step-by-step 算法

---

### Step 1: 展开 gene-condition units

对每个 benchmark 下的每个 test case：

1. 读取 `relation`

   * 合法值为 `UP`, `DOWN`, `NS`
   * 若出现其他值，标记 invalid
2. 读取 `target_genes`
3. 读取 condition:

   * 如果 `perturb_var = "dose"`，使用 `dose_groups`
   * 如果 `perturb_var = "time"`，使用 `time_groups`
   * 如果二者都有，则生成 dose × time 组合
4. 对每个 gene 和每个 condition 生成一个 gene-condition unit

每个 unit 至少包含：

```python
{
    "benchmark_id": ...,
    "test_id": ...,
    "gene": ...,
    "condition": ...,
    "condition_type": "dose" or "time" or "dose_time",
    "relation": "UP" or "DOWN" or "NS",
    "control": ...,
    "cell_type": ...
}
```

要求：

* `control` 字段可能是字符串形式的 list，例如 `"[\"0 day\"]"` 或 `"[“0 day”]"`，程序需要尽量稳健解析
* 如果无法解析，则保留原始字符串并记录 warning

---

### Step 2: 筛选 predicted / real / control 数据

对每个 gene-condition unit：

1. 从 `adata_pred` 中筛选对应 condition 的预测细胞
2. 从 `adata_real` 中筛选对应 condition 的真实处理细胞
3. 从 `adata_ctrl` 中筛选 control 细胞

如果test_case.json文件中perturba_var为dose，则adata_real和adata_pred文件中orig.ident列中的索引与test_case.json中dose_groups字段数据一致，根据该字段提取对应剂量的真实和预测表达矩阵；如果perturba_var为time，则adata_real和adata_pred文件中orig.ident列中的索引与test_case.json中time_groups字段数据一致。

---

### Step 3: Pseudobulk aggregation

所有 effect size 必须基于 pseudobulk 计算，不能直接用 cell-level 表达。

实现 `PseudoBulkAggregator`，支持两种情况：

#### 情况 A：有多个 biological samples

如果提供了 `sample_col`：

* 按 sample 聚合
* 对每个 sample 的细胞表达取均值
* 如果某个 sample 细胞数 < `min_cells_per_sample`，默认 30，则丢弃

输出：

```python
pb_pred: shape = (n_pred_pseudobulk, n_genes)
pb_real: shape = (n_real_pseudobulk, n_genes)
pb_ctrl: shape = (n_ctrl_pseudobulk, n_genes)
```

#### 情况 B：单样本或没有 sample_col

构造 pseudo-replicates：

* 随机打乱细胞
* 分为 `k_pseudo` 组，默认 20
* 每组取均值
* 如果细胞数太少，标记 invalid

---

### Step 4: 计算 Hedges’ g effect size

对每个 gene-condition unit (u=(g,c))，计算：

[
\delta_u^{pred} = g(X_{g,c}^{pred}, X_g^{ctrl})
]

[
\delta_u^{true} = g(X_{g,c}^{real}, X_g^{ctrl})
]

其中 (g(\cdot)) 是 Hedges’ g：

[
g = \frac{\bar{X}_1 - \bar{X}_2}{s_p} \times J
]

[
s_p =
\sqrt{
\frac{
(n_1-1)s_1^2 + (n_2-1)s_2^2
}{
n_1+n_2-2
}
}
]

[
J = 1 - \frac{3}{4(n_1+n_2)-9}
]

要求：

* 如果 pooled SD = 0，返回 0
* 如果 gene 不存在于任一 AnnData 对象，标记 invalid
* effect size 的方向必须是 treated minus control

---

### Step 5: 计算 bootstrap CI

对每个 unit，分别对 predicted effect size 和 true effect size 计算 bootstrap 95% CI。

对 predicted：

[
CI_{95%}(\delta^{pred}_u)
]

对 true：

[
CI_{95%}(\delta^{true}_u)
]

使用 percentile bootstrap：

* 重采样 pseudobulk replicates
* 每次重新计算 Hedges’ g
* 重复 `B_bootstrap = 2000`
* CI 为 2.5th 和 97.5th percentile

输出字段包括：

```text
delta_pred_ci_lower
delta_pred_ci_upper
delta_true_ci_lower
delta_true_ci_upper
pred_ci_crosses_zero
true_ci_crosses_zero
```

---

### Step 6: 验证 relation 与真实数据是否一致

根据 `relation` 字段，检查真实效应是否符合预期：

#### UP

期望：

[
\delta^{true}_u > 0
]

且：

[
CI_{95%}(\delta^{true}_u) \not\ni 0
]

#### DOWN

期望：

[
\delta^{true}_u < 0
]

且：

[
CI_{95%}(\delta^{true}_u) \not\ni 0
]

#### NS

期望：

[
CI_{95%}(\delta^{true}_u) \ni 0
]

如果 relation 与真实 effect size / CI 不一致，不要直接删除该 unit，而是记录：

```text
relation_real_consistency = True / False
relation_real_warning
```

这有助于检查 test case 标注质量。

---

### Step 7: 方向归一化，仅用于 UP / DOWN

对 `relation = UP` 或 `relation = DOWN` 的 units，进行方向归一化。

定义方向符号：

[
s_u =
\begin{cases}
+1, & relation = UP \
-1, & relation = DOWN
\end{cases}
]

方向归一化效应量定义为：

[
\tilde{\delta}_u^{pred}
=======================

s_u \cdot \delta_u^{pred}
]

[
\tilde{\delta}_u^{true}
=======================

s_u \cdot \delta_u^{true}
]

解释：

* 对 UP case，effect size 保持原符号
* 对 DOWN case，真实下调的负效应会被转为正值
* 如果模型方向预测错误，则 (\tilde{\delta}^{pred}) 可能为负，因此会影响 Spearman 排序

注意：

* `relation = NS` 不进行方向归一化
* NS 不纳入 UP/DOWN dGCS

---

### Step 8: 构造 direction-stratified pooled vectors

对于每个 benchmark (b) 和方向 (r \in {UP, DOWN})，收集所有有效 gene-condition units：

[
\mathcal{U}_{b,r}
=================

{u: benchmark(u)=b,\ relation(u)=r,\ u\ is\ valid}
]

构造：

[
\mathbf{v}_{b,r}^{pred}
=======================

(
\tilde{\delta}*{u_1}^{pred},
\tilde{\delta}*{u_2}^{pred},
\dots,
\tilde{\delta}_{u_m}^{pred}
)
]

[
\mathbf{v}_{b,r}^{true}
=======================

(
\tilde{\delta}*{u_1}^{true},
\tilde{\delta}*{u_2}^{true},
\dots,
\tilde{\delta}_{u_m}^{true}
)
]

其中：

[
u_j \in \mathcal{U}_{b,r}
]

要求：

* pred 和 true 向量顺序必须一致
* 必须记录每个向量中包含哪些 unit

---

### Step 9: 计算 direction-level pooled GCS

对每个 benchmark-direction group：

[
dGCS_{b,r}
==========

Spearman
(
\mathbf{v}*{b,r}^{pred},
\mathbf{v}*{b,r}^{true}
)
]

要求：

* 只有当有效 unit 数 (m \ge m_{min}) 时才计算
* 默认 `m_min = 5`
* 如果 (m < m_{min})，则该 direction group 标记为 invalid
* 如果 pred 或 true 向量为常数向量，Spearman 不可计算，标记 invalid

解释：

* (dGCS_{b,r} = 1)：模型完全恢复该方向组内 gene-condition 响应强弱排序
* (dGCS_{b,r} = 0)：没有排序一致性
* (dGCS_{b,r} < 0)：排序相反

---

### Step 10: 计算 NS no-change consistency

对于每个 benchmark (b)，收集所有有效 NS units：

[
\mathcal{U}_{b,NS}
==================

{u: benchmark(u)=b,\ relation(u)=NS,\ u\ is\ valid}
]

对每个 NS unit，定义：

[
NCS_u =
\begin{cases}
1, & CI_{95%}(\delta^{pred}*u) \ni 0 \
0, & CI*{95%}(\delta^{pred}_u) \not\ni 0
\end{cases}
]

即：

* 如果模型预测效应的 CI 跨 0，则认为模型正确预测无显著变化
* 如果模型预测效应的 CI 不跨 0，则认为模型错误预测了显著变化

同时记录连续型残余扰动强度：

[
R_u = |\delta^{pred}_u|
]

benchmark-level NCS：

[
NCS_b = mean({NCS_u: u \in \mathcal{U}_{b,NS}})
]

benchmark-level residual magnitude：

[
R_b = median({R_u: u \in \mathcal{U}_{b,NS}})
]

如果 NS unit 数小于 `ns_min_units`，默认 3，则该 benchmark 的 NCS 标记为 invalid。

---

### Step 11: Benchmark-level dGCS

每个 benchmark 最多有两个 direction-level scores：

[
dGCS_{b,UP}
]

[
dGCS_{b,DOWN}
]

benchmark-level dGCS 定义为：

[
dGCS_b =
median
(
{dGCS_{b,UP}, dGCS_{b,DOWN}}
)
]

只使用有效方向组。

规则：

* 如果只有 UP 有效，则 (dGCS_b = dGCS_{b,UP})
* 如果只有 DOWN 有效，则 (dGCS_b = dGCS_{b,DOWN})
* 如果 UP 和 DOWN 都无效，则 (dGCS_b = NaN)

---

### Step 12: Dataset-level aggregation

对所有有效 benchmark：

[
dGCS_{dataset}
==============

median
(
{dGCS_b}
)
]

同时计算：

[
Q1_{dGCS}, Q3_{dGCS}, IQR_{dGCS}
]

其中：

[
IQR = Q3 - Q1
]

对所有有效 NS benchmark：

[
NCS_{dataset}
=============

median
(
{NCS_b}
)
]

同时计算：

[
Q1_{NCS}, Q3_{NCS}, IQR_{NCS}
]

---

## 6. Bootstrap 置信区间

请实现 dGCS 的 bootstrap CI，推荐使用 **cluster bootstrap**。

### Cluster bootstrap 方案

对每个 benchmark-direction group ((b,r))，其中 (r \in {UP, DOWN})：

1. 以 test case 为 cluster
2. 有放回抽样 test cases
3. 每次抽样后，收集被抽中的 test case 下所有 gene-condition units
4. 重新构造：

   * (\mathbf{v}^{pred*}_{b,r})
   * (\mathbf{v}^{true*}_{b,r})
5. 重新计算：
   [
   dGCS^{*}_{b,r}
   ]
6. 重复 `B_bootstrap = 2000` 次
7. 取 percentile CI：

   * 2.5th percentile
   * 97.5th percentile

输出：

* `dgcs_ci_lower`
* `dgcs_ci_upper`

如果 cluster 数过少，则允许 fallback 到普通 unit-level bootstrap，并记录：

```text
bootstrap_method = "unit"
```

---

## 7. 输出结果要求

程序必须输出五个层级的结果。

---

### A. gene-condition unit-level DataFrame

每行一个 gene-condition unit，字段至少包括：

```text
benchmark_id
test_id
gene
condition
condition_type
relation
direction_sign
control

delta_pred
delta_true

delta_pred_ci_lower
delta_pred_ci_upper
delta_true_ci_lower
delta_true_ci_upper

pred_ci_crosses_zero
true_ci_crosses_zero

delta_pred_direction_normalized
delta_true_direction_normalized

ncs_unit
ns_residual_abs_delta_pred

relation_real_consistency
relation_real_warning

is_valid
invalid_reason

n_pseudobulk_pred
n_pseudobulk_real
n_pseudobulk_ctrl
n_cells_pred
n_cells_real
n_cells_ctrl
```

---

### B. benchmark-direction-level DataFrame

每行一个 benchmark-direction group，即 `(benchmark_id, relation)`，其中 relation 仅包括 `UP` 和 `DOWN`。

字段至少包括：

```text
benchmark_id
relation
n_units_total
n_units_valid
n_test_cases
dgcs_value
dgcs_ci_lower
dgcs_ci_upper
bootstrap_method
is_valid
invalid_reason
unit_ids
```

---

### C. benchmark-NS-level DataFrame

每行一个 benchmark 的 NS summary。

字段至少包括：

```text
benchmark_id
n_ns_units_total
n_ns_units_valid
ncs_benchmark
ns_residual_median_abs_delta_pred
ns_residual_q1
ns_residual_q3
ns_residual_iqr
is_valid_ns
invalid_reason
unit_ids
```

---

### D. benchmark-level DataFrame

每行一个 benchmark，字段至少包括：

```text
benchmark_id

dgcs_benchmark
dgcs_up
dgcs_down
n_valid_direction_groups
n_valid_direction_units_total

ncs_benchmark
n_valid_ns_units
ns_residual_median_abs_delta_pred

is_valid_benchmark_dgcs
is_valid_benchmark_ncs
invalid_reason_dgcs
invalid_reason_ncs
```

---

### E. dataset-level summary dict

至少包括：

```text
dgcs_dataset
dgcs_q1_dataset
dgcs_q3_dataset
dgcs_iqr_dataset
n_total_benchmarks
n_valid_dgcs_benchmarks

ncs_dataset
ncs_q1_dataset
ncs_q3_dataset
ncs_iqr_dataset
n_valid_ncs_benchmarks

n_total_units
n_valid_units
n_up_units
n_down_units
n_ns_units

m_min
ns_min_units
B_bootstrap
```

---

## 8. 示例说明

给定 benchmark：

```python
{
  "benchmark_id": "MB0006LUNG002",
  "test_cases": [
    {
      "test_id": "MB0006LUNG002_NEAT1_UP",
      "target_genes": ["NEAT1", "MALAT1"],
      "perturb_var": "time",
      "control": "[\"0 day\"]",
      "time_groups": ["2 day"],
      "relation": "UP"
    },
    {
      "test_id": "MB0006LUNG002_TACSTD2_UP",
      "target_genes": ["TACSTD2"],
      "perturb_var": "time",
      "control": "[\"0 day\"]",
      "time_groups": ["1 day"],
      "relation": "UP"
    },
    {
      "test_id": "MB0006LUNG002_SERPINE1_UP",
      "target_genes": ["SERPINE1"],
      "perturb_var": "time",
      "control": "[\"0 day\"]",
      "time_groups": ["4 day"],
      "relation": "UP"
    },
    {
      "test_id": "MB0006LUNG002_CYP1B1_UP",
      "target_genes": ["CYP1B1"],
      "perturb_var": "time",
      "control": "[\"0 day\"]",
      "time_groups": ["11 day"],
      "relation": "UP"
    },
    {
      "test_id": "MB0006LUNG002_HOUSEKEEPING_NS",
      "target_genes": ["GENE1", "GENE2"],
      "perturb_var": "time",
      "control": "[\"0 day\"]",
      "time_groups": ["2 day"],
      "relation": "NS"
    }
  ]
}
```

应展开为 UP group 的 gene-condition units：

```text
(NEAT1, 2 day, UP)
(MALAT1, 2 day, UP)
(TACSTD2, 1 day, UP)
(SERPINE1, 4 day, UP)
(CYP1B1, 11 day, UP)
```

以及 NS group 的 gene-condition units：

```text
(GENE1, 2 day, NS)
(GENE2, 2 day, NS)
```

对 UP group，构造：

[
\mathbf{v}_{b,UP}^{pred}
========================

[
\delta_{NEAT1,2d}^{pred},
\delta_{MALAT1,2d}^{pred},
\delta_{TACSTD2,1d}^{pred},
\delta_{SERPINE1,4d}^{pred},
\delta_{CYP1B1,11d}^{pred}
]
]

[
\mathbf{v}_{b,UP}^{true}
========================

[
\delta_{NEAT1,2d}^{true},
\delta_{MALAT1,2d}^{true},
\delta_{TACSTD2,1d}^{true},
\delta_{SERPINE1,4d}^{true},
\delta_{CYP1B1,11d}^{true}
]
]

因为 relation 都是 UP：

[
\tilde{\delta}^{pred} = \delta^{pred}
]

[
\tilde{\delta}^{true} = \delta^{true}
]

计算：

[
dGCS_{MB0006LUNG002,UP}
=======================

Spearman(
\mathbf{v}*{b,UP}^{pred},
\mathbf{v}*{b,UP}^{true}
)
]

对于 NS group，分别检查：

[
CI_{95%}(\delta^{pred}_{GENE1,2d})
]

和：

[
CI_{95%}(\delta^{pred}_{GENE2,2d})
]

是否跨 0。

如果都跨 0：

[
NCS_b = 1.0
]

如果只有一个跨 0：

[
NCS_b = 0.5
]




---

## 8. 重要注意事项

1. `relation` 有三种类型：`UP`, `DOWN`, `NS`。
2. `NS` 表示真实药物扰动中该 gene-condition 单元无显著变化，通常真实效应量 bootstrap CI 跨 0。
3. `NS` 不参与 UP/DOWN 的 Spearman dGCS。
4. `NS` 应单独计算 No-change Consistency Score, NCS。
5. 不要把 UP、DOWN、NS 直接混在一个 Spearman 相关中。
6. 对 DOWN case 必须进行方向归一化。
7. gene-condition unit 是最小计算单元。
8. 主结果为 benchmark-aware hierarchical median aggregation。
9. 如果某方向组有效 unit 数小于 `m_min`，该方向组无效。
10. 必须输出所有中间结果，方便检查。

