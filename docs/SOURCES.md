# 代码来源与发布边界

整理日期：2026 年 11 月 30 日。

## 上游算法来源与公开边界

本仓库的 DDPG / TD3 基础算法部分参考并改写自学长提供的 [recommended-system](https://github.com/jiaxuangong/recommended-system)。原仓库的主要贡献者与当前 GitHub 账号信息属于上游项目范围；本仓库不把这些算法基础宣称为原创，也不复制原仓库 Git 历史。

本地检查到的上游提交包括 2023 年的初始提交和网站后续提交；上游仓库未发现明显的 `LICENSE` 文件。因此，链接和署名用于记录来源，但不能替代原作者对公开再分发的明确许可。公开前应确认学长允许上传这份整理、重写后的代码，并确认团队是否有其他署名或保密要求。

| 整理后的模块 | 主要历史来源（相对于历史资料根目录） |
| --- | --- |
| `recommender/models.py` | `my-master/my-master/{actor,critic,state_repr}.py`；`my-master-TD3/my-master/critic.py` |
| `recommender/agent.py` | 两套研究目录下的 `agent.py` |
| `recommender/config.py`、`configs/` | 两套研究目录下的 `params.py` |
| `recommender/data.py` | 两套研究目录下的 `preprocess_data.py`，重写读取和切分实现 |
| `recommender/env.py` | 两套研究目录下的 `env.py` |
| `recommender/replay.py` | 两套研究目录下的 `replay_buffer.py`，改为环形数组与状态快照 |
| `recommender/evaluation.py` | 原 `evaluation.py`、`utils.py` 的评估目标，修正后独立实现 |
| `scripts/train.py` | 原 `train_wandb.py`、`train_tensorboard.py` 的训练流程，移除服务依赖 |
| 示例数据、命令行工具、测试和本目录文档 | 本次整理新增 |
| `web/` | 参考原网站功能目标适配的图书应用；使用 Flask、SQLite 和图书内容推荐，支持绑定图书数据的模型，无硬编码配置 |
| `recommender/books.py`、`scripts/import_books.py` | 新增书目解析、规范化 ID、TF-IDF 内容推荐、评分统计回退及原书目导入 |
| `recommender/baselines.py`、`scripts/benchmark.py` | 新增训练集 Popularity、按用户确定种子的 Random 及统一复评入口 |
| `NOTICE.md` | 记录上游算法来源、未发现许可证的事实和当前仓库新增内容边界 |

历史源文件的相对路径和 SHA-256 记录于 `source_manifest.json`，用于定位本次整理依据的本地版本。哈希用于内容核对，不能代替版权或个人贡献证明。

尚未确认各成员的具体贡献、研究代码的完整上游来源与授权范围，因此当前不附加 MIT 等开源许可证，也不将所有算法代码归为某一人的原创成果。

## 当前仓库的贡献边界

按当前整理范围，算法核心的基础实现来自上游参考；本仓库新增或重写了图书目录和内容推荐、网站页面与路由、账号和阅读记录、模型与数据绑定、评估防泄漏检查、基线、测试、文档和发布结构。若这些模块由多人共同完成，应在发布前补充协作者名单或调整表述。

历史资料中的外部仓库与资料包括：

- [Hands-on-RL](https://github.com/boyu-ai/Hands-on-RL)：强化学习学习资料，未复制进整理版。
- [pytorch-playground](https://github.com/aaron-xichen/pytorch-playground)：PyTorch 示例，未复制进整理版。
- [早期 recommended-system](https://github.com/jiaxuangong/recommended-system)：历史网站远程来源，账户归属和团队关系待确认，未复制其 Git 历史。
- MovieLens 1M：数据来源与引用见 `data/README.md`。

原资料中的第三方本科论文、学校行政附件及含成员信息的原始报告未收录。原网站 `system/system/data/data.csv` 的 6,000 条书目已转换到本地被忽略的 `data/raw/books.csv`，未纳入可提交文件；它没有逐用户评分。原文件保持不变。完整数据、权重与封面未随代码分发；公开前应核对数据来源与许可。原 Flask 网站的硬编码配置未迁入，页面使用新增的本地 CSS 与书名排版。
