# SCOPE 第二轮 · 语义召回与候选互补

## 固定比较

研究问题是加入独立的语义检索路径能否提高候选池的可找全率，并在相同输出数量下改善排序。比较三套公开测试数据，共 15,488 个请求。输入哈希见 scope-round1.json。测试集已使用过，本轮全部标为探索。保留每种配置，不以最高测试分选择模型。

1. 每个基准用 SkillRouter-Embedding-0.6B 的本地权重 c03c9bcee9fce92ab0262bb6dcf54d174a8ba558，核对权重 SHA256，使用原项目 format_query、format_skill、encode_texts。编码参数 BF16，查询至多 8000 字符、2048 token。模型提示包含 coding task，跨域迁移可能受影响。
2. short 使用名称及前 500 字符简介，限 512 token。full 再加入正文前 8000 字符，总长限 4096 token。这里比较输入范围，不能据此声称复现了作者在其他论文中的完整参数。
3. 每路保留前 50 项。base 为上一轮的固定配置，SkillRet 与 SRA 取 dependency，R3 取 locked。主比较使用 rrf10_w1.0，候选分为语义与基线两路的 1/(10+名次) 之和，缺席贡献零。另做平滑常数 10、60 与基线权重 0.5、1、2 的组合消融。full 额外比较两种输入的融合和再与基线融合。每套基准 18 行，包含重复基线，三套合计 54 行。相同输出数量不代表相同计算预算。
4. 检查前 50 找全率、前 10 召回、前 10 找全率、nDCG@10、首位命中和多技能集合命中。指标使用二值标签。R3 和 SRA 对照固定官方函数。SkillRet 使用本地 qrels，功能等价映射待复核。未作正式榜单提交。

## 运行与恢复

从仓库根目录使用现有离线环境。先检查 tmp/round2/pid 和 run.log。运行中的队列有 Windows 文件锁，不能重复启动。STOP 文件会使编码在分片边界暂停。恢复前请尊重用户暂停指令，保留上一轮日志。

~~~powershell
$env:PYTHONPATH="tmp/sr-official;src"
$env:HF_HUB_OFFLINE="1"
$env:PYTHONUTF8="1"
$env:OPENBLAS_NUM_THREADS="2"
tmp/pt-2026-reproduction/torch-env/Scripts/python.exe -u scripts/scope_round2.py
~~~

分片在 tmp/round2 下，每 32 条原子写入，按输入与模型版本验证指纹，重新运行会跳过已有分片。各模式的排名保存在对应目录的 npz。评测失败后可单独执行 scripts/scope_round2_eval.py SkillRet short 等，先完成 short 再执行 full。报告保存在 docs/results/scope-round2-基准-模式.json。CPU 检索计时不含编码、融合与网络耗时。run.log 记录编码进度、用时和 PyTorch 峰值分配量，error.log 保存错误。

## 首批结果

SkillRet short 全部 4,392 题已完成，6,006 个候选。主比较 nDCG@10 为 76.90，超过旧基线 66.89 和纯语义 74.13。前十找全率从 61.50% 提高到 72.24%，多找全 550 题，同时损失 78 题，净增 472 题。前五十找全率达到 83.22%。目前仍需补充召回并做独立验证。

用 .venv/Scripts/python.exe scripts/scope_round2_pairs.py SkillRet short 复核。按共享正确技能连通分量配对重采样 2,000 次，nDCG@10 对旧基线差值为 10.01 分，95% 区间为 [9.33,10.71]。其他模式完成后以相同命令替换基准和模式。

R3 short 全部 5,696 题也完成。原 R3 前十内重排为 81.70，新增语义路单独为 59.38，等权融合为 73.09。相对原方案差值 −8.61 分，分组 95% 区间 [−9.37,−7.90]。前十找全净损失 200 题。所有六个权重组合均退步。下一步以加入正文的固定对照检验输入信息量，并在独立开发数据上研究何时跳过弱召回路径，不能按测试集名称切换至最优结果。
