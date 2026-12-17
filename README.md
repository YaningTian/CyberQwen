# CyberQwen

CyberQwen 是基于 Qwen3-8B 的网络安全领域模型项目。主线先构建可追溯的监督数据，用 4-bit QLoRA 做 SFT，再通过可自动核验的奖励进行两阶段 GRPO。仓库收录数据构建、训练、奖励、评测、审计和模型选择代码，以及少量结果摘要。

![完整 SFT loss 曲线](experiments/reports/sft_full_v2_loss_curve_stamped.png)

图中浅蓝线为每 10 步记录的训练 loss，深蓝线为滑动平均，橙线为 2,000 条周期开发集的验证 loss。完整 SFT 共 3,846 个更新步；绘图数据见 [CSV](experiments/reports/sft_full_v2_loss_points.csv)，脚本见 [plot_sft_full_v2_loss.py](experiments/scripts/plot_sft_full_v2_loss.py)。

## 数据与训练路线

```text
NVD / MITRE / 安全领域数据集 + UltraChat / 中文对话
    → 规范化、质量过滤、去重、评测题排除、任务配额
    → Qwen3-8B 的 QLoRA SFT
    → GRPO Stage A：CWE、严重度、攻击技术、选择题、安全分类
    → GRPO Stage B：安全代码结构化标签、缓解措施选择题
    → 固定评测、质量门槛、模型选择
```

SFT 数据为 108,919 条，其中通用 81,689 条、安全 27,230 条；训练集 92,300 条，验证集 16,619 条。GRPO 数据共 20,000 条：Stage A 训练/开发为 14,221/779，Stage B 为 4,750/250。数据数量和哈希分别见 [SFT 清单](data/dataset_manifest.json)与 [GRPO 清单](data/grpo_v2/manifest.json)。构建流程还生成了 108,919 对 DPO 数据，但下表所示主线模型没有使用 DPO 训练。

SFT 的主配置是 [sft_full_v2.yaml](experiments/configs/sft_full_v2.yaml)：4-bit NF4、LoRA rank 64、最大长度 4,096、3 张 RTX 4090、3,846 步。GRPO 使用 [grpo_v2_large.json](experiments/configs/grpo_v2_large.json) 和 TRL 的 GRPOTrainer：Stage A 每题生成 4 个短答案，Stage B 每题生成 2 个较长答案；规则奖励实现位于 [cyber_reward_v2.py](experiments/rewards/cyber_reward_v2.py)。安全代码 verifier 比较 JSON 标签，不执行编译或测试。

## 评测思路与结果

固定评测集共 25,810 条，来自 CyberMetric、SecBench、CTI-Bench 和 C-Eval。每个阶段用相同的生成与评分脚本评测；选择题与编号题主要看准确率，CTI 的抽取、CVSS 和归因任务还使用各自的官方指标。训练过程另用 SFT 周期开发集及 GRPO 阶段开发集观察 loss、奖励、可解析率和截断率。

| 指标 | Base | SFT | Stage A | Stage B |
|---|---:|---:|---:|---:|
| C-Eval 总体 | 59.05% | 65.58% | 66.16% | 66.13% |
| C-Eval 计算机网络 | 65.26% | 72.63% | 72.11% | 73.68% |
| CyberMetric | 82.24% | 84.27% | 85.28% | 85.29% |
| CTI 多选题 | 71.63% | 76.21% | 77.62% | 77.41% |

以上为单次固定评测的四舍五入值，原始计数和精度见 [结果摘要](experiments/results/)。Stage B 通过项目定义的质量与晋升门槛，最终[选择报告](experiments/results/grpo_v2_large/final_report.json)选中 Stage B。该固定评测集参与了阶段选择，因此结果代表项目内比较；若要估计未参与选择的新任务表现，还需要独立终局测试。CTI-ATE micro-F1 为 6.39%，CTI-TAA 正确率为 2.00%，显示结构化情报任务仍有较大改进空间。

### 扩展同协议评测

2026 年 12 月，Qwen3-8B 基座与 CyberQwen Stage B（SFT 后完成两阶段 GRPO）分别完成下表的 9,453 道题。主线 SFT 检查点当前不可用，因此该列保留待补。上表为历史固定评测，数据划分与下表不同。

| 评测 | 题量 | Qwen3-8B | CyberQwen SFT | CyberQwen Stage B |
|---|---:|---:|---:|---:|
| CyberMetric 防御子集 | 139 | 71.22% | 待补 | 84.17% |
| C-Eval `val` | 1,346 | 40.79% | 待补 | 56.98% |
| GSM8K `main/test` | 1,319 | 46.63% | 待补 | 70.36% |
| BBH 零样本 | 6,511 | 10.63% | 待补 | 21.36% |
| CISSP 练习题（ByteBar） | 18 | 77.78% | 待补 | 94.44% |
| 独立中文防御集，结论与证据同时正确 | 120 | 76.67% | 待补 | 62.50% |

- 两个模型使用相同的题目、提示和评分规则，以 4-bit NF4 加载权重、BF16 计算、零样本贪心解码。无法解析的回答计错。BBH 覆盖 27 个官方任务文件，表中是逐题微平均。CISSP 采用 ByteBar 原创练习题的 18 道防御题，覆盖 5 个领域。[BBH 官方题库](https://github.com/suzgunmirac/BIG-Bench-Hard/tree/9ee07bd481feebf959a6b59d61ea57bdcf30964d) · [ByteBar 练习题](https://huggingface.co/datasets/bytebarhq/bytebar-free-exam-questions/tree/309632db7e30f13e6f53f202cd08997d8a758ad9)
- Stage B 在公开题上的输出可解析率更高，例如 GSM8K 从 49.36% 升至 88.55%。表中成绩同时反映答案正确性和输出格式遵循。
- 独立中文防御集包含 20 个新编场景及其变体，共 120 题。两模型输出均可解析。Stage B 的结论准确率从 96.67% 降至 95.00%，证据 F1 从 90.00% 降至 83.47%。这组结果反映了模型在所测防御场景中的证据选择表现。

## 网页对话演示

这段录屏展示 CyberQwen Stage B 如何研判登录告警。第一轮区分观测事实和待核验证据，第二轮加入企业 VPN 与密码重置的信息，请模型更新判断。两轮回复均由本地模型实时生成。

[![CyberQwen Stage B 网页对话视频预览](experiments/reports/cyberqwen_stage_b_chat_preview.png)](https://github.com/YaningTian/CyberQwen/raw/refs/heads/main/experiments/reports/cyberqwen_stage_b_chat.mp4)

[观看或下载 MP4](https://github.com/YaningTian/CyberQwen/raw/refs/heads/main/experiments/reports/cyberqwen_stage_b_chat.mp4)

## 代码目录

| 路径 | 内容 |
|---|---|
| `cyberqwen/`、`scripts/`、`configs/`、`schemas/` | 来源规范化、任务构建、过滤、去重、DPO 构造、划分和审计 |
| `experiments/scripts/build_grpo_v2_data.py` | 两阶段 GRPO 数据生成与分组划分 |
| `experiments/scripts/prepare_sft_full_v2.py`、`run_sft_full_v2.py` | 完整 SFT 数据准备和训练入口 |
| `experiments/scripts/run_grpo_v2.py`、`experiments/rewards/` | GRPO 训练和规则奖励 |
| `experiments/evaluation/`、`experiments/scripts/score_cti_bench_official.py` | 固定评测与 CTI 官方指标复算 |
| `experiments/scripts/run_full_v2_large_pipeline.sh` | SFT、GRPO、评测及模型选择的主流水线 |
| `experiments/secure_patch/` | 后续安全代码修复试点的独立研究代码 |
| `tests/`、`experiments/tests/` | 数据与奖励的轻量测试 |

## 运行说明

主流水线入口为 `bash experiments/scripts/run_full_v2_large_pipeline.sh`。数据构建从 `scripts/01_download_sources.py` 到 `scripts/16_finalize_advanced_audit.py`，各阶段按编号执行。训练需要自行放置 Qwen3-8B、原始数据快照及评测原始题目，并根据本机环境调整配置中的 `/disk/yaningtian/...` 路径、GPU 选择和依赖位置。项目运行时复用了 LLaMA-Factory、Transformers、PEFT、TRL 等第三方框架；这些框架及其本地安装副本不包含在本仓库中。

本仓库不上传原始数据、训练样本、评测逐题预测、模型权重、缓存或长训练日志。数据来源中的许可证要求仍适用于重建的数据和模型使用方式。代码与少量清单、统计报告和结果摘要可用于检查流程与指标口径。
