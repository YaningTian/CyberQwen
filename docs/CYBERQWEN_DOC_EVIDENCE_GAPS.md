# CyberQwen 文档证据与缺口清单

“已核实”表示可由当前仓库文件直接支持，不表示外部复现或业务能力保证。

| 事项 | 修改后主张或缺口 | 证据文件/函数 | 状态 | 下一步 |
|---|---|---|---|---|
| 165,335 → 108,919 | 9,122 条先被精确/8-gram benchmark 排除，再按固定任务配额选 108,919；高级修复 4,761 条不能直接相加 | build.py 的 stage_contamination/stage_sft；相关 reports | 已核实 | 输出逐阶段、按任务的淘汰/保留计数 |
| SFT train/valid 关联 | 最终按 domain 随机切片；未见 CVE/source-document/entity group split | build.py 的 stage_split | 已核实（局限） | 增加实体与原始文档组键和重叠报告 |
| SFT/GRPO 交叠 | 没有独立的跨数据集样本、来源或语义交叠报告 | 无专用报告 | 待补 | 建立 ID、source、prompt/content hash 与近似匹配审计 |
| Frozen eval | 精确/8-gram、MinHash 0.85、embedding 0.92 后报告为 0 命中；不证明无语义关联 | contamination_report.json、advanced_similarity_report.json | 已核实（限定） | 记录版本化阈值、人工复核和更强语义审计 |
| Stage A/B 选择 | A 质量 PASS、晋升 FAIL；B 两门禁 PASS，最终选 B | quality_gate、promotion_gate、final_report | 已核实 | 用独立终局 test，避免冻结集兼作选择集 |
| Reward 零方差 | A 65.80%，B 74.37%；日志不能区分全对、全错或同部分分 | quality_gate.json、summarize_grpo_v2_run.py | 已核实（构成待补） | 保存 rollout 与每项 Reward，按任务族诊断 |
| Reward 边界 | v3 是 correctness、contract、termination、taxonomy 之和；错误自然结束可得 +0.05；冲突惩罚 | cyber_reward_v2.py、test_cyber_reward_v2.py | 已核实 | 导出真实 rollout 级案例，增加组合边界测试 |
| Secure Code verifier | 3,000 条均为 static_analysis_json，不是可执行测试或真实 SAST；v3 用严格集合等值 | GRPO manifest、cyber_reward_v2.py | 已核实 | 加容器化执行和独立 SAST 评测 |
| Dr.GRPO / Reference / KL | loss_type=dr_grpo、scale_rewards=false；参考为冻结初始化 adapter；beta 传给 TRL | run_grpo_v2.py、grpo_v2_large.json | 已核实（TRL 公式待补） | 锁定 TRL 实现，补实际优势公式和长度机制 |
| thinking 设置 | 评测 chat template 明确 enable_thinking=False；GRPO 训练调用未直接核到该参数 | evaluation/common/evaluate.py | 待补 | 明确训练 template 参数和生成 trace |
| Gloo DDP | SFT 与 GRPO 均明确配置 Gloo；无完整性能比较 | configs 与 run scripts | 已核实（性能待补） | 记录原因、吞吐和 NCCL 对照 |
| Checkpoint 恢复 | .complete、fingerprint、临时目录 + 原子替换已实现；状态覆盖范围未逐项核实 | run_sft_full_v2.py、run_grpo_v2.py、pipeline | 已核实（覆盖待补） | 清点 model/optimizer/scheduler/RNG/sampler，做恢复测试 |
| 消融、成本、显著性 | 有少量变体文件，但主结论未以其宣称最优；GPU 小时、显存、吞吐、重复 seed CI 缺失 | configs/results 目录 | 待补 | 预注册消融，记录资源日志，做多 seed 或置信区间 |
