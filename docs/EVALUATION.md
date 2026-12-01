# 图书推荐评估

书目信息与逐用户交互是两类数据。原图书数据只有书目和评分统计，不能据此计算逐用户 Recall 或证明个性化推荐效果。因此当前真实书库验证功能流程，不报告虚构的图书效果指标。

有逐用户图书评分后，按用户的时间先后 80% / 20% 划分，评分大于 3 为正反馈；候选为交互中出现的所有图书，排除用户训练集已交互项目。历史只读取训练集最后 5 个正反馈，一次生成列表，不依据测试反馈更新后续推荐。

NDCG 的理想 DCG 使用该用户全部测试正反馈计算，Recall 分母也使用全部测试正反馈。无测试正反馈的用户不计入宏平均，并单独报告人数；重复候选、训练交互混入及返回数量错误会被拒绝。

## 内容与其他基线

内容基线只使用训练历史中的喜欢和书目文本；评估时会清除元数据中的全局平均评分与评价数，避免把可能包含未来信息的统计用于排序。Popularity 只统计训练集正反馈，Random 使用固定种子。

```powershell
python -m scripts.evaluate --baseline content --books data/examples/books.csv --ratings data/examples/ratings.csv
python -m scripts.evaluate --baseline popularity --ratings data/examples/ratings.csv
python -m scripts.benchmark --books data/examples/books.csv --ratings data/examples/ratings.csv --ddpg runs/book-smoke-ddpg/model.pt --td3 runs/book-smoke-td3/model.pt --output runs/books-comparison.json
```

示例数据是合成数据，只验证流程。评估图书模型时同时核对交互文件和书库标识；电影模型不能混入带书目的图书对比。

当前切分将整个书目目录视为已知，不模拟全局上线时间。正式实验应另设验证集做调参，并使用独立测试集报告多训练种子结果。历史 MovieLens 结果仅保留为算法参考，见 [历史记录](../results/README.md)，不能作为图书指标。
