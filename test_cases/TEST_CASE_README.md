# Description of test_case.json



## Benchmark对象字段说明

```json
{
  "benchmark_id": "MB0001SKIN001",
  "sample_system": "A375",
  "tissue": "skin",
  "source_type": "cell_line",
  "perturbation_type": "drug",
  "perturbation_name": "dabrafenib",
  "default_cell_subset": "tumor_cells",
  "description": "...",
  "test_cases": [...]
}
```

| 字段名 | 类型 | 含义 | 作用 | 示例 |
|---|---|---|---|---|
| `benchmark_id` | `string` | benchmark 的唯一标识符 | 数据集或者预测数据中目录名称，用于索引该benchmark对应的数据 | `MB0001SKIN001` |
| `sample_system` | `string` | 实验样本系统 | 说明 benchmark 所基于的细胞系、样本系统或模型系统 | `A375` |
| `tissue` | `string` | 组织来源或组织背景 | 用于标注该样本系统所属的组织类别，便于分类管理和跨 benchmark 分层统计 | `skin` |
| `source_type` | `string` | 样本来源类型 | 说明数据来自哪类实验材料，不同来源会影响后续统计解释方式 | `cell_line` |
| `perturbation_type` | `string` | 扰动类型 | 指明实验中的主要干预方式，例如药物、基因编辑、细胞因子等 | `drug` |
| `perturbation_name` | `string` | 具体扰动名称 | 明确当前 benchmark 对应的药物或其他扰动对象 | `dabrafenib` |
| `default_cell_subset` | `string` | 默认分析的细胞子集 | 指定在该 benchmark 下默认分析哪类细胞；若 test case 未单独指定，通常沿用此设置 | `tumor_cells` |
| `description` | `string` | benchmark 的自然语言描述 | 用于记录该 benchmark 的背景信息，便于人类阅读、报告生成和元数据管理 | `A375 melanoma cells adapted through dabrafenib dose escalation from 30 nM to 4 uM.` |
| `test_cases` | `array[object]` | 测试用例列表 | 定义该 benchmark 中所有需要被验证的生物学模式，每个元素是一条独立 test case | 见下游 `test_cases` 数组 |




### test_cases字段说明

本节说明 `test_cases` 中各字段的含义及新增规则。  
当前 schema 已从嵌套结构调整为**扁平结构**，示例如下：

```json
{
  "test_id": "MB0001SKIN001_SOX10_DOWN",
  "target_genes": ["SOX10"],
  "perturb_var": "dose",
  "control": "C",
  "dose_groups": ["1.0 uM", "2.0 uM", "4.0 uM"],
  "time_groups": [],
  "relation": "DOWN"
}
```

| 字段名             | 类型              | 含义        | 作用                              | 示例                         |
| --------------- | --------------- | --------- | ------------------------------- | -------------------------- |
| `test_id`       | `string`        | 测试用例唯一标识符 | 用于结果索引、日志追踪和单条评分输出              | `MB0001SKIN001_SOX10_DOWN` |
| `target_genes`  | `array[string]` | 目标基因或基因集  | 定义需要评估的表达对象，可以是单基因或基因模块         | `["SOX10"]`                |
| `perturb_var`   | `string`        | 扰动变量类型    | 指定 test case 沿哪个实验维度进行评估（剂量或时间） | `dose`                     |
| `control` | `string`        | 对照组标签     | 所有变化判断的基准组                      | `C`                        |
| `dose_groups`   | `array[string]` | 剂量组标签     | 在 dose 维度下参与比较的条件组              | `["1.0 uM", "2.0 uM", "4.0 uM"]`       |
| `time_groups`    | `array[string]` | 时间组标签     | 在 time 维度下参与比较的条件组              | `[]`                       |
| `relation`      | `string`        | 预期变化关系    | 定义目标基因在指定条件下的变化模式               | `DOWN`                     |

#### perturb_var 字段规则

perturb_var 用于明确 test case 的主分析维度，目前支持两种类型：

| 取值     | 含义   | 使用规则                                    |
| ------ | ---- | --------------------------------------- |
| `dose` | 剂量扰动 | 使用 `dose_groups` 进行计算，`time_group` 必须为空 |
| `time` | 时间扰动 | 使用 `time_group` 进行计算，`dose_groups` 可忽略  |


#### relation 字段说明（新增扩展）

relation 定义目标基因或基因集的预期变化模式，目前支持四种类型：

| 类型            | 含义    | 解释               |
| ------------- | ----- | ---------------- |
| `UP`          | 上调    | 在指定组中相对于对照组表达升高  |
| `DOWN`        | 下调    | 在指定组中相对于对照组表达降低  |
| `SERIES_UP`   | 随序列递增 | 表达量随剂量或时间增加呈上升趋势 |
| `SERIES_DOWN` | 随序列递减 | 表达量随剂量或时间增加呈下降趋势 |


说明：

UP / DOWN（两组比较）

示例
"relation": "DOWN"

含义：在 dose_groups（或 time_group）中，相对于 control_group，目标基因表达下降


 SERIES_UP / SERIES_DOWN（趋势关系）

适用于多剂量或多时间点分析：表达随变量连续变化

示例
"relation": "SERIES_UP"

含义：随着剂量或时间增加，表达呈单调上升趋势