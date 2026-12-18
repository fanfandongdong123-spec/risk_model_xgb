# risk_model_xgb

风控二分类与回归 XGBoost 建模工具：关联样本与特征 → 划分 Dev/Val → 过滤变量 → 按 gain 选 Top N → 保存数据 → 训练并输出指标。全程显示阶段进度与耗时。

## 环境

需要 pandas、NumPy、SQLAlchemy、XGBoost 和 Parquet 引擎（推荐 `pip install pyarrow`）。从 Presto 取数还需要对应的 SQLAlchemy 驱动及内部 `titan.common.data_download.hdfs_to_local`。

连接配置见 [config.py](risk_model_pipeline/config.py)。默认运行时隐藏输入密码，不要在代码中写入密码。

## 快速使用

```python
from risk_model_pipeline import PipelineConfig, RiskModelPipeline

config = PipelineConfig(
    sample_table="hive_store.risk_model.your_sample_table",
    feature_table_list=["hive_store.risk_model.your_feature_table"],
    target_col="fpd15",
    join_key_sample="po_id",
    join_key_feature="main_iou_id",
    split_by_person=True,  # False：按样本行随机划分
    top_n_feature=300,
    output_dir="./data",
)

pipeline = RiskModelPipeline(config)
result = pipeline.run()

model = result.model
selected_vars = result.selected_vars
print("Dev / Val KS:", result.ks_dev, result.ks_val)
print("Parquet:", result.selected_data_path)
```

只关联选中特征的表，零特征表直接跳过，不参与样本过滤；预过滤和直接关联模式均如此。默认先生成去重样本键集合，每张参与关联的特征表只选关联键和所需特征，并用样本键做 `INNER JOIN` 预过滤，再拼回样本。最终仍使用 `INNER JOIN`，仅保留在这些表中全部匹配成功的样本；关联键不唯一时可能放大行数。

设置 `config.prefilter_features=False` 可切回直接关联，便于对比。CTE 不保证物化或提速；可用 `sql, _, _ = pipeline.build_sql(var_lst)` 和 `print(sql)` 预览SQL，再在集群测试。

## 常用设置

| 设置 | 默认行为 |
| --- | --- |
| 候选变量 | 未指定列表时，读取 `mf_` 前缀特征 |
| 取数 | `prefilter_features=True`，先按样本键预过滤各特征表 |
| 特征类型转换 | `convert_feature_types=False`，默认保留原类型；设为 `True` 时转数值并压缩为 `float32` |
| 变量过滤 | 删除缺失率或单一值占比大于 95% 的变量 |
| Top N | 初筛模型按 gain 排序，最多取 `top_n_feature=300` 个 |
| 训练 | `num_boost_round=800`；参数通过 `config.xgb_params` 调整 |
| 进度 | `feature_log_interval=100` 个特征，`verbose_eval=100` 轮。初筛、正式训练和单独训练默认每完成 100 轮输出进度，最后一轮也会输出。 |

已有 `seg_v` 时沿用其中的 `dev` / `val` 分组；否则默认随机抽取约 70% 的用户作为 Dev，其余作为 Val，同一用户保持同组。设置 `split_by_person=False` 则按行随机划分，不需要 `person_uuid`，同一用户可能出现在两组。

默认跳过逐列特征类型转换，输入特征需已具备模型可使用的数值类型。如需沿用原来的自动数值转换和压缩，设置 `config.convert_feature_types=True`。标签校验仍正常执行。

随机种子默认 `random_seed=42`；复现划分还要求数据和行顺序一致。如需自定义比例或覆盖已有分组：

```python
split = pipeline.split_dataset(df_input, train_frac=0.8, random_state=42)
result = pipeline.run(df=split.data)
```

## 数据保存与其他调用

`run()` 在选出 Top N 后、正式训练前自动保存样本字段、标签、`seg_v` 和入选特征。目录相对于 Python 当前工作目录，自动创建，文件名带时间戳：

```text
./data/selected_data_top300_时间戳.parquet
```

设置 `save_selected_data=False` 可关闭保存。文件保存不要求 `return_data=True`；后者用于同时通过 `result.data` 返回筛选后的 DataFrame。

```python
# 直接使用已有 DataFrame，跳过 Presto
result = pipeline.run(df=df_input, return_data=True)

# 指定候选变量；weight 列只用于 Dev 训练，不用于 Val 评估
result = pipeline.run(var_lst=var_lst, df=df_input, weight_col="weight")

# 单独训练，不执行 Top N 筛选和自动保存
train_result = pipeline.train_model(df=df_input, feature_names=var_in)
```

## 回归模型

按 `objective` 自动识别任务。默认二分类；回归标签保留数值精度，输出 RMSE、MAE、R²，`ks_dev/ks_val` 为 NaN：

```python
config.target_col = "delq_d30_cnt"
config.xgb_params.update({"objective": "reg:squarederror", "eval_metric": "rmse"})
pipeline = RiskModelPipeline(config)
result = pipeline.run(df=df_input, weight_col="weight")
print(result.metrics_dev, result.metrics_val)
```

`run()` 按 `num_boost_round` 固定轮数完成初筛及正式训练。需要验证集早停时，使用 `train_model()`；回归按验证集内置指标最小化早停，不计算 KS，返回指标按最佳轮数预测。二分类仍按 KS 最大化早停。目标字段须为有限数值，二分类须为 0/1。

## 循环跑批：分批筛选特征并训练金额回归模型

每批最多载入 4,000 个候选特征，按 gain 最多选 300 个。合并后再筛选最多 200 个，只有最终一轮保存 Parquet。先准备特征表名列表 `hs_fea_tb_lst_device`，将样本表和用户名替换为自己的配置。首次读取表结构时按提示输入密码。

已有候选特征列表 `mf_all` 时直接运行下方示例。根据是否需要逐批评估，选择一种模式。

| 模式 | 每批处理 | N 批加最终训练的拟合次数 |
| --- | --- | --- |
| `FAST_SCREEN = True`（默认） | 只用 Dev 训练初筛模型，保留特征名单，最终统一评估 RMSE | N + 2 |
| `FAST_SCREEN = False` | 每批初筛后再用入选特征训练，额外报告每批 Dev / Val RMSE | 2N + 2 |

```python
import xgboost as xgb
from risk_model_pipeline import PipelineConfig, RiskModelPipeline

BATCH = 4000
PER_BATCH_TOPN = 300
FINAL_TOPN = 200
FAST_SCREEN = True

config = PipelineConfig(
    sample_table="hive_store.risk_model.your_sample_table",
    feature_table_list=hs_fea_tb_lst_device,
    presto_user="your_user",
    target_col="bill_principal",
    join_key_sample="application_id",
    join_key_feature="main_iou_id",
    split_by_person=True,
    top_n_feature=PER_BATCH_TOPN,
    save_selected_data=False,
    output_dir="./data",
    verbose_eval=100,
)
# 其余树参数沿用 PipelineConfig 默认值
config.xgb_params.update({
    "objective": "reg:squarederror",
    "eval_metric": "rmse",
    "learning_rate": 0.2,
    "max_bin": 7,
})
pipeline = RiskModelPipeline(config)

# 分批前按原顺序去重。要遍历全部 mf_ 特征，可改用 pipeline.get_all_features()
features = list(dict.fromkeys(mf_all))
if not features:
    raise ValueError("候选特征为空，请检查特征表和字段前缀")

def screen_batch(chunk):
    if not FAST_SCREEN:
        res = pipeline.run(var_lst=chunk)
        print("本批 Dev / Val RMSE", res.metrics_dev["rmse"], res.metrics_val["rmse"])
        return dict(selected_vars=res.selected_vars, lost_vars=res.lost_vars,
                    dev_rmse=res.metrics_dev["rmse"], val_rmse=res.metrics_val["rmse"])

    df, _, lost, cols = pipeline.load_dataset(chunk, include_all_sample_cols=False)
    cols = pipeline.filter_by_missing(df, cols)
    cols = pipeline.filter_by_single_value(df, cols)
    if not cols:
        raise ValueError("本批过滤后没有可用特征，请检查缺失率和单一值占比")
    dev = df[config.seg_col].eq(config.dev_value)
    if not dev.any() or not df[config.seg_col].eq(config.val_value).any():
        raise ValueError("请检查本批 Dev / Val 样本覆盖情况")
    train = xgb.DMatrix(df.loc[dev, cols], label=df.loc[dev, config.target_col])
    del df
    booster = xgb.train(config.xgb_params, train, num_boost_round=config.num_boost_round)
    importance = pipeline.get_importance_df(booster, cols)
    return dict(selected_vars=importance.head(PER_BATCH_TOPN)["feature"].tolist(),
                lost_vars=lost)

merged = []
batch_result = {}
n_batches = (len(features) + BATCH - 1) // BATCH
for i, start in enumerate(range(0, len(features), BATCH), 1):
    chunk = features[start:start + BATCH]
    print(f"批次 {i}/{n_batches}，候选特征 {len(chunk)} 个")
    summary = screen_batch(chunk)
    batch_result[i] = summary  # 不保留每批模型和训练数据
    merged.extend(summary["selected_vars"])
    print("选中特征数", len(summary["selected_vars"]), "未匹配数", len(summary["lost_vars"]))

merged = list(dict.fromkeys(merged))
print("合并后候选特征数", len(merged))
pipeline.config.top_n_feature = FINAL_TOPN
pipeline.config.save_selected_data = True
final_result = pipeline.run(var_lst=merged)
model = final_result.model
selected_vars = final_result.selected_vars
print("最终选中特征数", len(selected_vars))
print("Dev / Val RMSE", final_result.metrics_dev["rmse"], final_result.metrics_val["rmse"])
print("Parquet", final_result.selected_data_path)
```

复用同一个 `pipeline` 可以缓存表结构。两种模式都会逐批取数，合并后重新取数并执行完整的 `run()`。快速模式适用于上面的无权重金额回归，批内直接调用 XGBoost，不输出每 100 轮的进度。分批筛选可能遗漏跨批次才有增益的特征，结果与一次性全量筛选可能不同。

建议在样本表中预先固定 `seg_v`（`dev` / `val`），并确认标签为有限数值。各批按参与的特征表做内连接，先核对关联键唯一性和各批样本覆盖率。验证样本不一致时，不能直接用各批 RMSE 判断哪批特征更好。

## 独立计算 PSI / IV

[psi_iv_xgb.py](psi_iv_xgb.py) 不依赖 Pysam，按模型切分阈值输出每个变量、每个分组的 PSI / IV：

```python
from psi_iv_xgb import calc_psi_iv_by_group

result = calc_psi_iv_by_group(
    df=df_psi, xgb_mod=model, target="y_payamt",
    group_var="t0_date", date_base="2025-01",
)
psi_table = result.pivot(index="Variable", columns="t0_date", values="PSI")
iv_table = result.pivot(index="Variable", columns="t0_date", values="IV")

# 任意一个分组的 PSI > 0.05，就保留该变量的整行（所有分组）。
psi_over_005 = psi_table.loc[psi_table.gt(0.05).any(axis=1)]

# 同时查看这些变量对应的 IV。
iv_over_005 = iv_table.reindex(psi_over_005.index)
```

`psi_over_005` 保留的是任意分组 PSI 严格大于 0.05 的变量，不是所有分组都必须大于 0.05。筛选不修改原始 `result`、`psi_table` 或 `iv_table`。

`date_base` 必须与实际分组值一致，日粒度需传具体日期。模型阈值和数据按 `float32` 处理，区间左闭右开，缺失值单独一箱；沿用本地 Pysam 的 `EPS=1e-30` 和 WOE 截断 `[-3, 3]`。标签须为 0/1，缺失标签只排除出 IV；单一类别组的 IV 返回 NaN。设置 `return_detail=True` 返回 `(result, bin_detail)`。支持数值树分裂，暂不支持原生类别分裂。

完整流水线调用见 [示例脚本](example_risk_model_pipeline_usage.py)。本地小样本测试：`python -m unittest discover -s tests -v`。可设置 `PYSAM_SOURCE_ROOT` 为本地 Pysam 源码根目录，额外运行源码对照测试。
