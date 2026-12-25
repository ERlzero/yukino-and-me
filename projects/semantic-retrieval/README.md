# 语义检索升级原型（雪乃陪学系统）

给 `../../study/` 的 TF-IDF 资料问答升级向量检索：问题和知识块都嵌入成向量，
用余弦相似度找最相关片段。嵌入后端可插拔，零依赖也能跑。

> 参考与出处：接口设计思路参考
> [Sentence-Transformers](https://github.com/huggingface/sentence-transformers)
> （Apache-2.0）的「encode 文本 → 向量 → 余弦相似度」用法；
> 本目录代码为独立实现，未复制其源码。

## 两种后端

| 后端 | 依赖 | 说明 |
|---|---|---|
| `st` | `sentence-transformers`（含 torch，体积大） | 真语义模型，默认 `paraphrase-multilingual-MiniLM-L12-v2`（多语言小模型，CPU 可跑，首次运行下载约 470MB）。同义改写、口语化问题也能命中 |
| `ngram` | 无（纯标准库） | 字符 n-gram 哈希向量 + IDF，零安装零下载。**本质是字面匹配向量化，不是真语义**，只作降级兜底 |

`auto`（默认）：装了 sentence-transformers 就用它，没装自动降级，永不崩。

## 运行（零依赖）

```bash
cd projects/semantic-retrieval
python3 semantic.py "为啥握手非得搞三次啊"   # 自由提问
python3 semantic.py                          # 交互模式，q 退出
python3 evaluate.py                          # 30 题评测，生成 evaluation_report.md
```

资料默认读 `../../study/data/`，可用环境变量 `YUKINO_DATA_DIR` 指向自己的笔记目录。

## 可选安装真语义后端

```bash
pip install -r requirements-optional.txt   # sentence-transformers
python3 semantic.py --backend st "丢包了怎么补"
python3 evaluate.py --backend st           # 重跑评测看真语义数字
```

弱电脑提示：torch 安装包和模型下载都较大，磁盘/网络吃紧时先用降级后端，
把真语义后端留到有条件时再装——接口不用改。

## 评测方法

- 评测集 `eval_questions.json`：30 题（直接提问/口语/同义改写），
  每题标注唯一期望章节，覆盖计网/高数/英语 18 个知识块。
- 对比对象：`study/app.py` 现有 TF-IDF（含口语同义词扩展，真实复用其代码）
  vs 本目录向量检索（问题不做同义词扩展）。
- 指标：Hit@1、Hit@3、MRR；逐题排名见 `evaluation_report.md`。
- 本机实测（降级后端）：TF-IDF Hit@1 93.3% / Hit@3 93.3% / MRR 0.942；
  向量（ngram 降级）Hit@1 90.0% / Hit@3 93.3% / MRR 0.911。
  解读：小语料 + 同义词扩展加持下 TF-IDF 已很强；降级向量没有语义理解，
  只能打平 Hit@3。真语义模型的优势应在「换个说法、关键词对不上」的
  改写题上体现，装好 ST 后用同一评测集验证，不要凭感觉下结论。
- 局限：30 题小样本、期望章节唯一标注，数字只作相对参考；
  资料变多后应扩充评测集并加入无答案问题测拒答。

## 如何整合回 study/app.py

`VectorIndex.search(query, top_k)` 与 `TfidfIndex.search` 同形状
（返回 `[(score, chunk), ...]`），整合三选一：

1. **直接替换**：把 `embedder.py` + `VectorIndex` 拷进 `study/`，
   `index = VectorIndex(chunks, get_embedder())`，其余问答/引用逻辑不变；
   注意相似度分数分布与 TF-IDF 不同，`MIN_SCORE` 拒答门槛要按新后端重标定
   （降级后端分数整体偏低，ST 后端通常 0.3+ 才算相关）。
2. **混合检索（推荐）**：TF-IDF 与向量各取 top_k，按名次融合
   （如 RRF：score = Σ 1/(60+rank)）后排序——关键词精确命中和语义改写
   互补，通常比单路稳。融合后同样要重标定拒答门槛。
3. **只作重排**：TF-IDF 召回 top_10，向量相似度重排前 3。

整合后用 `evaluate.py` 同一评测集回归，数字不退步再上线。

## 文件

- `embedder.py` — 可插拔嵌入接口（ST / ngram 降级）
- `semantic.py` — 向量索引 + 自由提问 CLI
- `evaluate.py` / `eval_questions.json` / `evaluation_report.md` — 30 题评测
- `requirements-optional.txt` — 可选依赖（不装也能跑）
