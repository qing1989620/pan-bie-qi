# 在本地复跑 SCOPE 推荐实验

本仓库保存实验逻辑、预测 ID 与评测结果。上游代码、模型和数据需从各自官方发布地址获取，遵守相应许可。请在独立 Python 3.12 环境中操作。完整运行需要 CUDA 显卡、足够的磁盘空间及可解压 zstd 的 tar。以下命令在仓库根目录的 PowerShell 中执行。

## 只验证公开评分

1. 按下方环境准备步骤下载输入。只需要评分时，可仅按 SkillRouter 官方说明取得对应版本的 data/eval_core，确保目录中含 hard/*.jsonl.gz、tasks.jsonl、relevance.json。
2. 运行官方评测脚本。输出应覆盖 75 题，其中多技能 51 题。建议先比对 docs/results/sr-high-budget-official.json。输入是三次公开预测融合本地重排的实验文件，不代表单次推理。

~~~powershell
$env:PYTHONPATH = 'tmp/sr-official'
python -X utf8 -m src.evaluate_predictions --data_root tmp/sr-data --tier hard --predictions docs/results/sr-high-budget.json
~~~

## 环境与完整流程

安装适合显卡的 PyTorch。本机使用 torch 2.5.1+cu121。安装以下依赖后，确认 torch.cuda.is_available() 为 True。

~~~powershell
python -m pip install -e ".[dev]"
python -m pip install numpy==2.2.6 scipy==1.13.1 scikit-learn==1.9.1 transformers==4.57.6 huggingface-hub==0.36.2 safetensors==0.8.0
python -X utf8 scripts/scope_fetch.py
./scripts/scope_run_dense.ps1
~~~

下载脚本固定两个 Git 提交、两个模型和两个数据快照。运行脚本校验 SHA-256 和双池共有文本，运行词法候选、官方发布记录复算、融合候选重排与双池编码，随后由 scripts/scope_verify_dual.py 调用官方评分器、检查候选和任务覆盖、计算分组配对区间，最后更新集成结果。可在已准备好双池输入与预测文件时单独运行该脚本。缓存按 256 条一批写入 tmp/sr-run，固定版本中断后可重跑。改变权重、模型精度、排序方法或上游输入时须使用全新的工作目录以避免旧缓存。本轮前 31,744 条使用原分批缓存，后续在每 256 条内按 token 长度分组，单次最多 8 条，填充后最多 8,192 个 token，再还原顺序。全新复跑会全程按长度分组，批量和库版本可能影响浮点同分顺序。首次运行耗时较长。官方 Explorer 在线运行需要另外配置服务，未包含在此流程。

## 实验和产品的分界

- src/skill_discriminator/route_fusion.py 提供统一标识下的倒数排名融合。在调用前应完成版本核验和准入控制。该实验未将高成本多次投票设置为线上默认。
- scripts/scope_ensemble.py 中 vote 为 Fabric 三个 K=10 结果投票。vote+fusion50 额外使用融合候选前 50 的 SR-Rank 输出。local+fusion50 只组合候选原序和重排，不调用 Explorer。
- scripts/scope_paired_replay.py 计算与官方均值及投票的逐题差值。区间不包含模型随机性等全部不确定性。
- 早期分组训练和迁移试验在 SCOPE-validity.md 单列。它们使用其他公开材料与独立缓存，不属于上面的双池复现步骤。docs/results/scope-blend-*.json 每行按任务 ID、分组、参考技能数、词法指标、模型指标、残差选择指标、融合指标、各阶段累计毫秒排列。四项指标依次为 Recall@5、Recall@10、FC@5、FC@10。

原始 SKILL.md 与第三方权重未纳入 git。实验只读取文档，不执行其中代码或命令。
