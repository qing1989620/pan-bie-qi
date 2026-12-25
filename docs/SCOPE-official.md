# SkillRouter Hard · 复现与超过基线的证据

**双池主实验已完成。** [双池结果与逐题统计](SCOPE-live.md)显示，未使用 Fabric 最终预测的双路方案在 Hard 池前十找全 41/75，低于论文的 45/75。下表专门比较此前的高预算方案。

**高预算方案**使用 Fabric 已发布的三份 Top10 路由清单，并增加一份由本地 SR-Rank 生成的清单。官方 SkillRouter 评分器确认，75 题中有 46 题在前十找到全部必要技能。论文报告的 60% 折算为 45 题。差距只有一题，且计算预算不同，尚不足以宣布 SOTA。

|方案|召回@5|找全@5|召回@10|找全@10|
|---|---:|---:|---:|---:|
|Fabric 论文 v3|67.91|49.33|74.80|60.00|
|Fabric 已发布三次运行，按各自 K 取均值|66.08|48.00|72.11|55.56|
|Fabric 原生 K=5 或 K=10 三次投票|67.69|49.33|75.69|61.33|
|Fabric 三次 K=10 投票后截取|69.80|52.00|75.69|61.33|
|三次 K=10 加本地 SR-Rank 分支|**70.45**|**53.33**|**77.24**|**61.33**|
|仅融合检索后由 SR-Rank 排序 50 项|63.75|49.33|69.81|52.00|
|融合检索顺序与 SR-Rank 再投票|62.15|44.00|70.41|56.00|

数值为百分比。后两行未使用 Fabric 最终预测，仍依赖官方离线候选。所有投票均按各列表中名次 r 从 1 开始，累加 1/(10+r)，同分沿用首次出现顺序。只用预测 ID 与排序，评分时才读取参考标签。官方记录不能替代线上新任务的实时检索。

## 拆解提升

- **候选阶段**　用上游加载器验证候选排名和任务对应关系。按照 Fabric 的标识散列后缀与 Hard 库做一一映射。用 1/(60+r) 融合 Fabric 候选和本地词法排名。原词法、单路 Fabric 候选、融合的找全@200 依次为 68%、72%、76%。融合后仍有 18 题在前 200 缺必要技能。
- **重排阶段**　对融合前 50 项逐题运行 SR-Rank，共 3,750 个任务和技能对。重排前 20 与前 50 时找全@10 分别为 49.33% 和 52.00%。这一路独立结果低于 Fabric 论文。
- **投票阶段**　三次 Top10 投票已经能找全 46 题。再加本地分支，前十新增成功 1 题、失去 1 题，召回提高 1.56 个百分点。按任务配对重采样一万次，新增分支的前十召回差 95% 区间为 [−0.56, 4.78]，找全差为 [−4.00, 4.00] 个百分点。未证明分支自身稳定优于单纯投票。前五由 39 题增至 40 题。所有区间为探索性，未对多次尝试校正。
- **多技能**　51 道多技能题中，三次 K=10 投票加本地 SR-Rank 的高预算方案前十找全 23 题，找全率 45.10%，召回率 68.50%。这与两个难度池的平均值不可直接比较。
- **计算预算**　额外使用三次公开推理和本地打分。本次未重新支付三次推理费用。未对齐单次请求成本，也没有新的 Agent 执行成功率数据。下一次应改用独立任务和等成本对照。

## 对照来源与复跑边界

1. [SkillRouter 官方仓库](https://github.com/zhengyanzhao1997/SkillRouter/tree/2f0c69fe6786bfee6312a1ab5d5f69abdc6bd245) 的格式化、模型加载、编码、重排与评分函数直接调用。[官方数据](https://huggingface.co/datasets/pipizhao/SkillRouter-Eval-Core/tree/20a03920e7f08d76b67af367350d25ef4468198e) 两池文件按 SHA-256 校验，已验证共有 ID 的名称、描述、正文相同。使用 [SR-Emb](https://huggingface.co/pipizhao/SkillRouter-Embedding-0.6B/tree/c03c9bcee9fce92ab0262bb6dcf54d174a8ba558) 与 [SR-Rank](https://huggingface.co/pipizhao/SkillRouter-Reranker-0.6B/tree/78986e1142d12857cfd85b8005e62902cd42d858)。以本地分批及断点缓存适配 6GB 显存，复用相同文本输入，只保留最后一个位置的 logits。
2. [Fabric 仓库](https://github.com/zjunlp/SkillNet-Fabric/tree/d82228c24bfe5d14032533000368666b2182e1ea) 与 [SkillNet 论文 v3](https://arxiv.org/html/2603.04448v3) 分列。复算了 K=5 和 10 各三轮 75 题，450 条记录全部匹配。Windows 适配仅替换 Linux 文件读取函数。未配置原实验所需 BGE-M3 服务与指定 Responses 模型，未重跑 Explorer。
3. [DSR 论文](https://arxiv.org/html/2609.05824v1) 按式 (8) 实现平移余弦核，残差混合 0.85。100 个随机小矩阵的增量 Cholesky 贪心顺序与直接求行列式一致。针对每个 K 取贪心前缀，选出后按质量重排不改变该 K 的集合指标。未获得原作者代码。之前用未平移核与词法向量的实验保留为单独对照。

[双池运行结果](SCOPE-live.md) · [官方评分器输出](results/sr-high-budget-official.json) · [逐题预测](results/sr-high-budget.json) · [候选对照](results/scope-replay.json) · [配对统计](results/sr-paired.json)

复跑入口为 scripts/scope_run_dense.ps1。已下载的权重、原始数据和缓存放在 tmp 下。scripts/scope_upstream.py fusion 运行融合候选的重排，dense 运行完整编码、双池检索与 DSR。scripts/scope_ensemble.py 和 scripts/scope_paired_replay.py 生成投票与配对统计。未推送或提交榜单。
