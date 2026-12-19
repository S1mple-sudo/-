# best_weight — 后羿模型 LoRA 微调权重

这是使用官方训练包在 12 GB 显卡上训练 6 个 epoch 得到的 LoRA adapter（PEFT）：

| 文件 | 说明 |
|---|---|
| `adapter_config.json` | PEFT LoRA 配置：r=8、lora_alpha=16、target_modules=`[value, key, query]`、modules_to_save=`[classify_branch, regress_branch]` |
| `adapter_model.safetensors` | 适配器权重（约 1.8 MB） |
| `optimizer.pth` | 优化器状态（约 3.8 MB，训练续跑用；纯推理不需要） |
| `data_config.json` | 推理数据配置：sample_len=2000、time_step=80、max/min sample time 80/70、elev 0–90、az −180/360 |
| `metrics.json` | 测试集指标：classify_accuracy 0.9986、classify_recall 0.9963 |
| `README.md` | 本说明 |

## 说明

- `auto_mapping` 指向基础模型类 `model_association.point_cc.model.bert_based.PointClassifyAndClusterModel`，推理时必须先安装对应的基础模型环境。
- adapter 需要配合基础模型权重使用，**基础模型（「后羿」）不在本仓库内**。
- 这些是分类/召回指标，不等于赛题跟踪总分；实测该模型"认快不认慢"，作为跟踪器判别器的收益有限（见 `docs/05_A线实验结果_v4.md`）。
- 原 README 为 Hugging Face 模板，已替换为本说明。
