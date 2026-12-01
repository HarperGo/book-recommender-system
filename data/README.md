# 图书数据

## 书目

网站只需书目信息即可运行，不要求提供逐用户评分。支持 UTF-8 CSV、JSON 数组与 JSON Lines。

| 字段 | 用途 |
| --- | --- |
| `book_id` 或 `id` | 正整数图书 ID；缺省按原文件行号从 1 编号 |
| `title` | 必填书名 |
| `authors` | 作者，多个作者可用分号分隔 |
| `categories` | 分类，多个分类可用分号或竖线分隔 |
| `description`、`subtitle` | 内容简介与副标题 |
| `isbn13`、`published_year`、`num_pages` | ISBN、出版年份、页数 |
| `average_rating`、`ratings_count` | 0–5 的平均评分与非负评价数，用于无偏好时排序 |

ISBN 作为展示字段保存，不当作嵌入表下标。编号和书目内容的规范化哈希会用于模型与账号数据库校验，避免更换书库后将相同数值当成同一本书。

可以直接指定原书目，也可转换为本地统一格式：

```powershell
python -m scripts.import_books --source path/to/original-books.csv --output data/raw/books.csv
python -m web
```

原网站的 `system/system/data/data.csv` 共 6,000 条书目，没有逐用户图书交互。本地已导入为被 Git 忽略的 `data/raw/books.csv`，保留转换来源记录。原文件没有改动，完整书目没有作为公共示例收录。

`examples/books.csv` 为小型展示书目，简介为简写，评分和评价数为合成数值，不能作为真实口碑统计引用。`examples/ratings.csv` 包含 3 位虚构读者、30 条合成评分，仅用于验证训练、推理和评估流程。

## 逐用户图书交互

训练图书模型时需要 CSV 表头：

```text
user_id,item_id,rating,timestamp
```

`item_id` 必须对应同一书库的 `book_id`；用户 ID 和物品 ID 为正整数，0 用于历史填充。评分为 1–5，每位用户至少两条交互；重复用户物品对会被拒绝。数据按每位用户的时间先后划分 80% / 20%。

训练命令必须带 `--domain books --books <书库>`，模型会保存图书域、书库哈希和交互文件哈希。网站拒绝未经绑定的旧权重、电影权重或不匹配的数据文件。新书没有训练交互时使用内容推荐补充，不使用未训练的嵌入排序。

## 历史参考数据

MovieLens 仅用于历史算法参考，不作为图书网站的书目或读者档案来源。其既有结果见 `../results/README.md`，不能解释为图书推荐效果。官方数据与引用入口：<https://grouplens.org/datasets/movielens/1m/>，<https://doi.org/10.1145/2827872>。
