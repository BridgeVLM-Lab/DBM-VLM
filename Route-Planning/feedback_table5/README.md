# 表5观测反馈数据与工作簿核验

此目录仅审核新增 S1 反馈结果、重建表5，并同步表2/表6中受新 P 编号影响的三处说明。脚本不生成航线，不重跑历史 T/P、S2/S3 或方法比较实验。

先完成 `04_复现与核验/feedback_run.py` 的四个独立工况和 `--assemble`，再使用 `feedback_publish.py` 发布。正式数据在 `02_最终实验数据/4.3_观测任务驱动的航线自适应/核心数据`。完成标记是 `04_复现与核验/核验/feedback_complete.json`。

以下 PowerShell 命令均在项目根目录执行。Python 使用 bundled numpy、pandas、openpyxl（只读）和 lxml；Excel 导出只使用 bundled Node 的 `@oai/artifact-tool`。Node 构建器通过公共包入口加载依赖，无须修改依赖目录。

```powershell
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONDONTWRITEBYTECODE = '1'
$py = 'C:\Users\24399\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe'
$node = 'C:\Users\24399\.cache\codex-runtimes\codex-primary-runtime\dependencies\node\bin\node.exe'
$scripts = '.\2.AstraUltra_Final\04_复现与核验\feedback_table5'
$data = '.\2.AstraUltra_Final\02_最终实验数据\4.3_观测任务驱动的航线自适应\核心数据'
& $py "$scripts\audit_feedback_results.py" --source $data
& $py "$scripts\prepare_table5.py"
& $node --max-old-space-size=16384 "$scripts\update_table5.mjs"
& $py "$scripts\verify_table5.py"
& $node --max-old-space-size=16384 "$scripts\update_table5.mjs" --extra-previews
```

审核顺序为：独立数值核对、完成标记与来源哈希门控、源数据映射、工作簿导出、全部单元值与范围保持比较、人工查看每个新增或修改工作表的渲染图。原表5的前三个工作表逐值和样式比较；表2/表6导入后仅替换约定文本，表6说明行高度随新增内容调整。数值保留原始精度，正式反馈摘要显示三位小数。

表5包含约207万个值。当前 artifact-tool 导出的自动检查附件若展开整个工作簿，会触发 V8 字符串长度限制。构建器只在导出期间通过公开 `inspect` 方法将该附件限定为正式反馈摘要，随后恢复原方法；完整表格仍由 artifact-tool 写入 Excel。各页检查、全表公式错误扫描以及导出后的全部单元值和样式比较独立完成，未缩减数据或核验范围。`--reuse-previews` 仅在数据和样式未变、已有渲染已检查时用于重试导出。

开发与原状态快照位于 `work/feedback_table5`。`table2_before.xlsx`、`table5_before.xlsx`、`table6_before.xlsx`、`locals_before.csv` 是本轮开始前备份，用于完整前后差异检查，不能用更新后的文件覆盖。`baseline_audit.json` 含从原评价单元独立提取的 ROI 成员；`work/feedback/case_outputs/F1` 至 `F4` 的完成记录和包用于确认独立工况协议与来源一致。复核原执行需保留这些快照。

独立数值审核输出到 `work/feedback_table5/feedback_independent_audit.json`，交付副本为 `04_复现与核验/核验/feedback_data_audit.json`。工作簿 QA 在 `04_复现与核验/表格显示核验/观测反馈表5`：

- `表5全值与范围保持核验.json`：所有表5单元与源清单、表2/6最小修改、其他既有实验文件的完整性。
- `编号交叉文字修订.json`：确切工作簿、工作表、单元格和新旧文本。
- `表5来源指纹.json`：本次导表来源 SHA-256。
- `artifact_inspection.json`：表格检查与公式错误扫描。
- `视觉核验.json`：已查看的渲染图及视觉检查结论。

科学口径：F1–F4 均独立从原 T1 缺口开始，保留同一批 33720 个评价单元与面积权重。ROI 用原 0.25 m 分面格网的 8 邻接，不删除孤立单元。反馈费用含从 T1 终点出发并返回的全部连接。T3 对照保留原照片和内部路线，仅调整入口/出口转场，区别于表5(a)原任务长度。原缺口恢复与新丢失覆盖分开记录，原缺口收益与净改善效率分别列出。残余原因仅解释当前四相位候选集，不证明不存在其他可恢复视点；几何覆盖与静态模型净空不等同于实飞图像质量或飞行认证。
