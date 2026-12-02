# 第一步：Ali-CCP 小规模数据审计

执行时间：2026-11-11T15:22:48+08:00。Python：`/home/wy/miniconda3/envs/llmrec/bin/python`。

范围：每个 CSV 的前缀，未随机抽样，未修改或过滤原文件；这些结果不代表全量分布。
比例只以成功解析的样本行为分母，解析失败行单独计数。

## 1. 文件解析

| 文件 | 读取行数 | 解析失败 | 前缀内重复键行数 | 平均特征条目数 |
| --- | ---: | ---: | ---: | ---: |
| `common_features_train.csv` | 10,000 | 0 | 0 | 515.9293 |
| `sample_skeleton_train.csv` | 100,000 | 0 | 0 | 13.6762 |
| `common_features_test.csv` | 10,000 | 0 | 0 | 544.8065 |
| `sample_skeleton_test.csv` | 100,000 | 0 | 0 | 13.6473 |

## 2. 样本表标签

| 原始分包 | (0,0) | (0,1) | (1,0) | (1,1) | 点击率 | 转化标签正例占比 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| train | 95,586 | 3 | 4,370 | 41 | 4.411000% | 0.044000% |
| test | 95,181 | 0 | 4,777 | 42 | 4.819000% | 0.042000% |

`(0,1)` 是链路异常组合。这里的转化正例占比是曝光空间统计，不是点击条件下的 CVR。

## 3. 与公共特征的关联

| 原始分包 | 已核验关联的样本行 | 公共前缀未覆盖（未核验） | 公共前缀存在重复键（关联歧义） |
| --- | ---: | ---: | ---: |
| train | 1,243 | 98,757 | 0 |
| test | 1,083 | 98,917 | 0 |

未核验数量不能解释为原数据缺失率。完成全量公共键索引后才能检查全量关联完整性。

train 的首个实际关联例子：

```json
{
  "sample_line": 4111,
  "sample_id": "4111",
  "common_feature_id": "0512cae6012a91c0",
  "common_line": 2561,
  "user_ids": [
    "393950"
  ],
  "item_ids": [
    "4083854"
  ],
  "click": 0,
  "conversion": 0,
  "sample_feature_count": 12,
  "common_feature_count": 827,
  "joined_feature_count": 839
}
```

test 的首个实际关联例子：

```json
{
  "sample_line": 520,
  "sample_id": "520",
  "common_feature_id": "6f82e35b6e274fd9",
  "common_line": 7688,
  "user_ids": [
    "178692"
  ],
  "item_ids": [
    "4549351"
  ],
  "click": 0,
  "conversion": 0,
  "sample_feature_count": 15,
  "common_feature_count": 319,
  "joined_feature_count": 334
}
```

## 4. 链路异常与字段缺失

| 原始分包 | 样本表 (0,1) | 公共表缺用户 ID 域 | 样本表缺商品 ID 域 |
| --- | ---: | ---: | ---: |
| train | 3 | 32 | 1 |
| test | 0 | 26 | 1 |

链路异常：`sample_skeleton_train.csv` 第 27,547 行，`sample_id=27547`。

链路异常：`sample_skeleton_train.csv` 第 52,731 行，`sample_id=52731`。

链路异常：`sample_skeleton_train.csv` 第 53,713 行，`sample_id=53713`。

字段缺失不等于格式错误；本轮只记录，保留全部原始记录。缺失项的示例行号见 JSON 中的 `issue_examples`。

## 5. 当前结论边界与下一步

- JSON 报告另含逐域出现行数、多值、未知域、缺少用户/商品 ID、权重及解析错误详情。
- 格式通过不等于建模可用；异常和缺失项需要逐项解释，当前没有自动清洗。
- 本轮未做全量标签统计、全量唯一性或关联检查，也未做训练划分、负采样和特征编码。
- 当前表结构没有显式时间戳，不能依据样本编号、行号或历史特征排列构造时间切分。
- 前缀仅用于调试；正式实验应另外固定数据子集和 train/validation/test 协议。
- 下一步：固定切分与采样配置，再实现公共特征索引及分片 Parquet 预处理。
