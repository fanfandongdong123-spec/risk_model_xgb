from risk_model_pipeline import PipelineConfig, RiskModelPipeline


config = PipelineConfig(
    sample_table="hive_store.risk_model.your_sample_table",
    feature_table_list=[
        "hive_store.risk_model.your_feature_table_1",
        "hive_store.risk_model.your_feature_table_2",
        "hive_store.risk_model.your_feature_table_3",
    ],
    presto_user="denghf10",
    presto_host="elacpresto.akulaku.com",
    join_key_sample="po_id",
    join_key_feature="main_iou_id",
    target_col="fpd15",
    seg_col="seg_v",
    split_by_person=True,  # False: 按样本行随机划分；已有 seg_v 时沿用原分组
    top_n_feature=300,
    miss_threshold=0.95,
    single_value_threshold=0.95,
    num_boost_round=800,
    output_dir="./data",  # 相对于运行时工作目录
    save_selected_data=True,  # Top N 选出后、正式训练前自动保存 Parquet
    feature_log_interval=100,  # 每处理100个特征输出一次进度
    prefilter_features=True,  # 先按样本键预过滤特征表；False 可切回原方式对比
    convert_feature_types=False,  # 默认跳过特征数值转换和 float32 压缩
    xgb_params={
        "booster": "gbtree",
        "objective": "binary:logistic",
        "learning_rate": 0.03,
        "disable_default_eval_metric": 1,
        "validate_parameters": True,
        "gamma": 1,
        "max_depth": 3,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "tree_method": "hist",
        "max_bin": 6,
        "min_child_weight": 100,
        "seed": 12345,
    },
)

pipeline = RiskModelPipeline(config)

# Preview the prefilter SQL without downloading the dataset:
# sql, lost_vars, table_vars = pipeline.build_sql(["mf_xxx_1", "mf_xxx_2"])
# print(sql)

# Option 1: use all features with the configured prefix, such as mf_
result = pipeline.run()

# Option 2: use selected features only
# var_lst = ["mf_xxx_1", "mf_xxx_2"]
# result = pipeline.run(var_lst)

# Option 3: train directly from an existing pandas DataFrame (skip Presto)
# result = pipeline.run(df=df_input)
# result = pipeline.run(var_lst=["mf_xxx_1", "mf_xxx_2"], df=df_input)

# Option 4: optionally return all sample-table columns + final model features
# result = pipeline.run(df=df_input, return_data=True)
# model_data = result.data

# Option 5: train separately; missing seg_v is split using config.split_by_person
# For a count/continuous target, first select a regression objective:
# config.xgb_params.update({"objective": "reg:squarederror", "eval_metric": "rmse"})
# train_result = pipeline.train_model(
#     df=df_input,
#     feature_names=["mf_xxx_1", "mf_xxx_2"],
#     target_col="delq_d30_cnt",
#     weight_col="weight",
#     num_boost_round=2000,
#     early_stopping_rounds=70,
#     train_frac=0.7,
#     random_state=42,
# )
# df_with_seg = train_result.data
#
# Or split explicitly before training
# split_result = pipeline.split_dataset(df_input, train_frac=0.7, random_state=42)
# df_with_seg = split_result.data
# train_df = split_result.train
# val_df = split_result.val
#
# To split rows randomly instead of grouping by person_uuid:
# config.split_by_person = False
# split_result = pipeline.split_dataset(df_input, train_frac=0.7, random_state=42)
# df_with_seg = split_result.data
#
# train_result = pipeline.train_model(
#     df=df_with_seg,
#     feature_names=["mf_xxx_1", "mf_xxx_2"],
#     target_col="delq_d30_cnt",
#     weight_col="weight",  # only applied to the Dev training set
#     params=config.xgb_params,
#     num_boost_round=2000,
#     early_stopping_rounds=70,
#     verbose_eval=100,
# )
# xgb_model = train_result.model
# train_ks = train_result.ks_dev
# val_ks = train_result.ks_val
# evals_result = train_result.evals_result

# Option 6: use row-level random splitting throughout the pipeline
# config.split_by_person = False
# config.random_seed = 42
# pipeline = RiskModelPipeline(config)
# result = pipeline.run()  # an existing seg_v still takes precedence
#
# To override an existing seg_v or customize the split ratio:
# split_result = pipeline.split_dataset(df_input, train_frac=0.8, random_state=42)
# result = pipeline.run(df=split_result.data)

# Option 7: full regression pipeline (retains decimals/large target values)
# config.target_col = "delq_d30_cnt"
# config.xgb_params.update({"objective": "reg:squarederror", "eval_metric": "rmse"})
# config.save_selected_data = False
# pipeline = RiskModelPipeline(config)
# regression_result = pipeline.run(df=df_input, weight_col="weight", return_data=True)
# print("Dev metrics:", regression_result.metrics_dev)
# print("Val metrics:", regression_result.metrics_val)

xgb_model = result.model
selected_vars = result.selected_vars
importance_df = result.importance_df

print("Dev KS:", result.ks_dev)
print("Val KS:", result.ks_val)
print("Selected vars:", selected_vars[:20])
print("Selected data Parquet:", result.selected_data_path)

# Read the saved sample columns + seg_v + selected features:
# import pandas as pd
# selected_data = pd.read_parquet(result.selected_data_path)
