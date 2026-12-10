# PT 框架

启动服务后进入找 Skill 页面，输入目标与限制。例如输入「用 Matplotlib 生成散点图并导出 SVG」。推荐卡展示匹配能力、判别器的结论及采用条件，展开后可查看六维评分和依据。「查看完整评估」打开同一固定版本的判别详情。[找 Skill](http://127.0.0.1:8853/recommend)

## 任务到推荐

[中文双栏论文与 Xinxin 接入案例](pt-framework-paper.pdf) · [PT 1.9.3 可编辑机制图](figures/pt-framework-v1.9.3.pptx) · [机制图矢量 PDF](figures/pt-framework-v1.9.3.pdf)

| 模块 | 输入 | 返回 |
| --- | --- | --- |
| 搜索 `pt_discovery.py` | 从任务识别的格式和操作，经中英文规则得到的短查询 | skills.sh、参考目录及可选 DeepSeek 联网工具的候选与查询状态 |
| 判别 `pt.py` 和 `service.py` | 固定提交的说明、许可、清单与可读取的包内文本 | 证据行、硬性不匹配、六项判别结果及可绑定的历史实测 |
| 推荐 `pt.py` | 有依据的候选及尚未覆盖的能力 | 优先补齐任务能力的几项选择、适用条件、替代项与缺口 |

搜索侧使用最多四组初始查询词，最多核查十个公开候选。不同能力的候选交替进入核查列表。候选先通过说明、许可和任务匹配初筛，再读取固定提交的包内文本，调用单链接评估也使用的 `service.assess_imported`。判别器可以发现文档命令与脚本参数声明不一致等问题，并给出筛除依据。含 `[--flag]` 等可选参数记号的命令会标为未核实。读取超时、材料不全或版本不一致均有独立状态。覆盖是对说明证据的判断，历史实测绑定发布版本和测试范围。

明确指定工具、操作和交付格式时，判别核查这些要求对应的来源行。例如，将 Mermaid 作为输入的转换器无法同时满足生成 Mermaid 的条件。推荐在同一数量预算下比较候选集合的能力并集。覆盖不增加时保留原排名。历史配对结果注明任务和运行环境，参与同等覆盖时的排序需要当前任务匹配证据。实际串联效果仍需使用当前输入验证。

PT 1.9.3 为含附加交付条件的能力核对证据归属。判别先区分同一行中的不同陈述，再用 ATX 或下划线式 Markdown 标题定位工作流。通用规则继承所属章节的适用范围。正文中明确的操作、产物和适用限制优先于简介。确定覆盖需要明确归属于当前工具、图表类型和工作流的操作及交付证据。确认后保留固定提交中的出处。

## Agent 接口

PT 1.9 新增 `POST /api/discriminator/task-plan`。宿主提交任务和已确认可用的本机工作流 ID，可选 `input_kind` 表示附件类型。计划接口只返回路线和经过脱敏的能力要求。省略 `available_workflows` 时，返回需要核对的能力。外部工具与输入不明确时，宿主可沿现有 Agent 路线处理。

| 已支持的工作流 ID | 输入条件 | 交付与校验 |
| --- | --- | --- |
| `mermaid_sequence` | 「用 Mermaid 画流程图：步骤 A → 步骤 B」 | Mermaid 源码，核对节点和顺序连线 |
| `delimited_table` | 核对一个 1 MiB 以内的 CSV 或 TSV | 检查表头、列数、空单元格和重复记录 |
| `unified_diff` | 核对一个 1 MiB 以内的 `.diff` 或 `.patch` | 核对 hunk 行数和变更范围，统计新增行中的冲突标记与行末空白 |

Python 宿主可调用 `pt_workflows.run_workflow`，传入所选文件的已授权字节。三个流程都使用确定性检查。Mermaid 检查限定生成的顺序语法，补丁检查限定文本变更。未通过输入检查时触发明确的补充提示。公开 Skill 选型继续使用相同的来源核查与许可规则。

PT 1.9.2 扩展了三个本机流程支持的任务说法，例如「生成 Mermaid 流程图：提交 → 测试 → 发布」和「查一下这份 TSV 有没有空值」。明确指定 CSV 或 TSV 时，宿主确认的文件类型必须匹配。只说「表格」时，两种分隔文本都可以。

本机顺序图只处理用箭头给出的 2 至 20 个节点。需要在节点中保留逗号或「然后导出」等字面内容时，用引号包住整个节点，例如 `构建 → 「归档，然后导出 PDF」 → 通知`。追加导出、渲染和上传等要求的请求交回宿主。规划和执行共用输入约束，宿主仍负责权限和显式 Skill 选择。

调用 `POST /api/discriminator/recommend`。默认返回最多三项。

```json
{
  "task": "用 Matplotlib 生成散点图并导出 SVG",
  "environment": {"network_allowed": false},
  "limit": 3,
  "search_online": true,
  "use_model": false
}
```

`network_allowed` 表示目标 Agent 的运行环境。`search_online: false` 关闭公开目录搜索，仍会尝试从 GitHub 核查参考链接。使用内置参考候选的请求也保留来源与读取状态。

如第一轮仅找到部分能力，提交原 `task` 与 `focus` 列表再查。`focus` 只接受当前任务的能力 ID，查询、证据匹配及排序均限定于这些项。例如点云任务可将 `point_cloud_ply` 和 `point_cloud_error` 作为补查目标。宿主可保留首轮结果，便于逐项复核来源。

- `requirements` 说明需要哪些能力、结果里哪些有匹配依据。
- `recommendations[].matches` 提供匹配说明及固定提交中的行链接。如果主要操作和产出依据位于不同行，`output_evidence` 提供第二处链接。`conditions_to_check` 给出采用前的条件。
- `recommendations[].assessment` 提供同一个判别器的结论、六维评分、评分理由和文件读取范围。`scope: package_text_partial` 表示包内材料有未检查项。
- `recommendations[].assessment.task_evidence` 保留测试范围、得分和出处，`applies_to_current_task` 表明实测是否覆盖当前任务条件。
- `pipeline` 提供搜索、筛除及来源未核全的记录。已确认的包内问题提供固定提交的证据行。`no_supported_candidates` 是正常返回。

可以把这个 HTTP 接口注册为模型宿主的只读工具。宿主用 `source.commit`、`source.skill_path` 和 `document_sha256` 保存版本，用 `requirements` 选择或补充能力。之后的安装、配置和运行由宿主管理。部署时可用已有的 `PAN_BIE_QI_TOKEN` 保护接口。

## 模型接入

Xinxin 在用户点击查找后调用 Python 接口 `pt.recommend`，仅在宿主配置官方 DeepSeek 服务时，从后端注入 `deepseek_api_key`。PT 最多发起一次 `deepseek-flash` 请求，从实际完成的 `deepseek_web_search` 工具结果读取 GitHub 链接。公开目录与参考候选可独立提供结果。Xinxin 最多展示三项建议，选用后按固定版本作为本轮引用。[宿主集成实测与说明](https://github.com/qing1989620/xinxin-local/blob/5c870edfb649409f876b04ce364c8f8ab1f17009/docs/pt-chat-recommendations.md)

默认使用本地任务规则、公开目录和可复核的匹配证据。要使用 DeepSeek 补充关键词，在本地服务进程设置 `PAN_BIE_QI_DEEPSEEK_API_KEY`，然后在网页或请求中选择启用。适配器调用 `deepseek-flash`，单个请求最多尝试一次，最多生成 140 token。模型接收任务描述并返回词表。认证、余额、超时和输出错误会回退到本地检索。[DeepSeek API](https://api-docs.deepseek.com/api/create-chat-completion/)

本地多语言 E5 为实验选项。安装 `python -m pip install ".[semantic]"` 后，将固定导出的 `tokenizer.json` 和 `onnx/model_quantized.onnx` 放在本机目录中，模型文件使用 `model_quantized.onnx` 文件名。环境变量 `PAN_BIE_QI_E5_DIR` 指向该目录。程序在加载时核对 SHA-256。对照结果支持默认沿用简洁文本检索和证据门控。[固定 ONNX 导出](https://huggingface.co/Xenova/multilingual-e5-small/tree/761b726dd34fb83930e26aab4e9ac3899aa1fa78)

## 复核

### 复合证据对照

- **Skill++** 区分相似 Skill 替代与候选挤占。其方法从正文提取能力差异和排除范围。PT 用固定版本正文和章节归属核实当前要求，无需改写来源或训练路由器。[Skill++ 方法与消融](https://arxiv.org/html/2611.00544v1#S3.SS2)
- **What Makes an Agent Skill Effective?** 从同一 Skill 派生只变动一个章节的试验，附带重复执行和轨迹检查。PT 用同一操作及产物文字，仅改变章节结构做反事实对照，并用单独关闭章节约束的消融定位误判。[论文第 3 节](https://arxiv.org/html/2612.12725v1#S3)
- **SkillBuffBench** 提出固定输入与验证器，按任务配对并估计不确定性。PT 冻结任务、原文字节、标签和基线，按任务模板或源仓库族重采样。该预印本当前公布的是协议与任务设计。[SkillBuffBench 第 2 节](https://arxiv.org/html/2611.22017v1#S2)
- **Skill Adapter** 在实际输入确定后复查预取 Skill 的适用性。PT 对同一固定源的初筛与包内复核使用相同的证据归属条件，推荐卡保留对应的行号。[Skill Adapter 方法](https://arxiv.org/html/2611.17007v1#S3)

先冻结 52 条构造用例与 15 个公开任务—文档配对，再比较 `2443dd2` 与新版。公开配对来自 11 份固定提交的 Skill 说明。人工核对哪种操作及产物有文本依据。对照核验同一批文件的 SHA-256，按固定标签评分，关闭模型。

| 指标 | PT 1.9.2 | PT 1.9.3 | 1.9.3 取消跨章节配对限制 |
| --- | ---: | ---: | ---: |
| 构造用例误报能力覆盖 ↓ | 21 / 27 | **0 / 27** | 12 / 27 |
| 构造用例保留有依据覆盖 ↑ | 25 / 25 | **25 / 25** | 25 / 25 |
| 公开用例误报能力覆盖 ↓ | 2 / 5 | **0 / 5** | 0 / 5 |
| 公开用例保留有依据覆盖 ↑ | 9 / 10 | **9 / 10** | 9 / 10 |

公开样本中，两个互相引用的 Mermaid、PlantUML 指南各有一次错误覆盖，拆分陈述和核对实际动词已去除。公开样本正确率由 12/15 增至 14/15，按九个来源族做成对重采样，差值为 +13.33 个百分点，95% 区间为 [0, 31.58]。构造样本主要用于定位规则行为。公开样本规模有限，评价对象为文档支持性。两版都漏掉了一份仅在 YAML 示例里明确给出 PostgreSQL 服务的 Compose 说明。

独立复核额外提出 10 条边界用例。旧版和初稿各判对 4 条。将缩写、正文限定、行内不同工具及下划线式标题纳入修正后，最终版判对 9 条。剩余一条只用粗体段落区分工作流，两处证据仍落在同一 Markdown 章节。该组用于诊断和回归。

另用曾经采集的同一个公开目录快照回放 20 个任务。最终两版在 20/20 个任务的推荐顺序与覆盖要求一致。其中 Matplotlib 的真实指南涉及通用导出步骤，新版对通用规则保留父级归属后仍匹配。快照固定了候选与文本来源。[逐例数据、消融和目录回放](results/pt-scoped-evidence-1.9.3.json)

在分别安装两个版本的 Python 环境中运行同一脚本。可用 `--fetch` 读取固定提交的公开来源。旧档中有一条原始 GitHub 文件现返回 404，脚本可用本地采集档案中的相同字节补齐，并重新核对哈希。后续运行可直接使用已校验的缓存。[对照脚本](../scripts/evaluate_pt_evidence_scope.py)

```powershell
python scripts/evaluate_pt_evidence_scope.py --variant 1.9.2 --fetch --capture tmp/pt-2026-reproduction/capture-v17.json --output pt-scope-base.json
python scripts/evaluate_pt_evidence_scope.py --variant 1.9.3 --baseline pt-scope-base.json --output pt-scope-current.json
python scripts/evaluate_pt_evidence_scope.py --variant 1.9.3-pooled --pool-branches --output pt-scope-ablation.json
```

### 本机任务路由对照

SkillCore 报告，纯内化设置把 Qwen3-8B 在任务专属技能测试中的调用率从 50.0% 降到 13.2%。其验证区分了通用流程能否直接完成与专用能力是否仍会调用。PT 采用同样的分组思路，分别检查本机可完成的任务、输入不足的任务，以及需要宿主处理的额外要求。[SkillCore，第 4.5 节](https://arxiv.org/html/2611.32246v1#S4.SS5)

对照基线为 PT 1.9.1 的 `95199ab`。先固定 63 个合成任务，再用相同文字、可用工作流和附件类型运行两个版本。每个正确进入本机流程的用例都实际生成顺序图或读取样例文件，核对节点、连线、表格计数或补丁统计。

| 用例分组 | PT 1.9.1 | PT 1.9.2 |
| --- | ---: | ---: |
| 输入齐全且可本机完成 | 12 / 24 | 24 / 24 |
| 应提示补齐或更换输入 | 5 / 12 | 12 / 12 |
| 应交回宿主处理其他要求 | 13 / 24 | 24 / 24 |
| 宿主未提供所需工作流 | 3 / 3 | 3 / 3 |
| 合计 | 33 / 63 | 63 / 63 |

旧版把「发布，然后导出 SVG」作为最后一个节点，并报告流程图已经校验。新版保留完整请求交给宿主。这组用例中，对需要宿主处理的请求误走本机流程的次数从 11 降到 0。对照全程使用本机确定性检查，未调用模型。样本只衡量这里列出的三种工作流与对应的回退条件。

在装好对应版本的独立 Python 环境里，用同一个脚本复跑。可将结果与误判用例保存为 JSON。[对照脚本](../scripts/evaluate_pt_workflow_routes.py)

```powershell
python scripts/evaluate_pt_workflow_routes.py --output pt-workflow-routes.json
```

### 检索与重排

在仓库根目录运行。可先省略 `--encoder` 复跑词法方法。两个本地模型实验均使用公开冻结数据。

```powershell
python scripts/evaluate_pt_retrieval.py --output tmp/pt-r3-retrieval.json
python scripts/evaluate_pt_retrieval.py --encoder tmp/pt-benchmark/e5 --output tmp/pt-r3-retrieval-e5.json
python scripts/train_pt_ranker.py --output tmp/pt-r3-group-ranker.json
python scripts/evaluate_pt_live.py --base http://127.0.0.1:8853 --output tmp/pt-live-integration.json
```

分组训练另外使用 `numpy` 和 `scikit-learn`，版本记录在结果。目录内容随发布变更，在线实验保存每个提供者的结果与固定提交。

- [公开 R3 检索实验](results/pt-r3-retrieval.json)
- [按 Skill 分组留出的轻量训练](results/pt-r3-group-ranker.json)
- [1.6.0 在线任务记录](results/pt-live-integration.json)
- [1.7.0 方法复现、对照和失败案例](pt-2026-iteration.md)
- [Xinxin Agent 1.8.3 点云案例与证据链接](results/pt-xinxin-live-2026-11-28.json)
- [论文及设计依据](pt-framework-paper.pdf)
