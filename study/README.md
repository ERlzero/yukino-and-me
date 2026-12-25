# 雪乃陪学系统 Yukino Study ❄️

陪考研学生复习的陪学系统：**资料问答必带引用**、计网闯关、单词陪背。
纯软件、弱电脑可跑、第一期零第三方依赖（仅 Python 3 标准库）。

详细方案见 [PLAN.md](PLAN.md)。

## 快速开始

需要 Python 3.8+，无需安装任何包。

```bash
cd study

# 1) 自由提问（问题不是写死的，问什么都行，口语化也可以）
python3 app.py "TCP为什么要三次握手"
python3 app.py "为啥握手非得搞三次啊，两次不行吗"
python3 app.py "子网那个广播地址咋算来着"
python3 app.py            # 交互模式：循环输入任意问题，输入 q 或 quit 退出
python3 app.py --demo     # 可选：仅用几个示例问题演示效果，不是提问入口

# 资料里没有的问题（如「今天天气怎么样」）会明确回答「资料里没有」，不编造。

# 2) 计网闯关（默认真实交互：自己答题判分）
python3 modules/quiz_network.py
python3 modules/quiz_network.py --demo   # 可选：预设答案自动跑一遍，仅作演示/自检

# 3) 单词抽背（默认真实交互：自己作答，错词加权，错词本本地 JSON）
python3 modules/vocab.py
python3 modules/vocab.py --demo          # 可选：预设作答自动跑一遍，仅作演示/自检
python3 modules/vocab.py --list
```

## 它是怎么工作的

1. **切块**：`data/` 下的 Markdown 笔记按 `##` 标题切成知识块。
2. **索引**：自实现 TF-IDF；中文用单字 + 字二元组分词，不依赖分词库/向量库。
3. **自由提问改写**：问题完全由用户输入。口语停用词（「为啥」「咋」「怎么样」等）
   先剔除，再按同义词表把口语/简称扩展成资料中的正式术语（如「握手」→
   「TCP 三次握手 SYN ACK」），纯标准库实现。
4. **检索**：改写后的问题与知识块算余弦相似度，取最相关的 3 块；
   最高相关度低于门槛（0.12）视为资料里没有，明确回答没有，绝不硬凑无关片段。
5. **回答**：
   - 无 API Key：抽取式回答，直接给出最相关原文 + 引用来源（文件、章节、相关度）。
   - 有 API Key：把检索片段作为上下文交给大模型生成回答，并标注引用；
     调用失败自动降级抽取式，永不崩。

## 启用大模型生成（可选）

Key 只从环境变量读取，**绝不写进代码或仓库**：

```bash
export YUKINO_LLM_API_KEY="你的密钥"
export YUKINO_LLM_BASE_URL="https://api.openai.com/v1"   # 可选，OpenAI 兼容接口
export YUKINO_LLM_MODEL="gpt-4o-mini"                    # 可选
python3 app.py "子网划分怎么做？"
```

## 目录结构

```
study/
├── PLAN.md                       # 详细方案：五大模块、四期路线图
├── README.md                     # 本文件
├── app.py                        # 资料问答主程序（检索+引用+可选大模型）
├── data/                         # 示例考研资料（雪乃自编笔记）
│   ├── computer-network.md       # 计网：子网/最长前缀/TCP/CSMA/CD/DNS/HTTP
│   ├── advanced-math.md          # 高数：极限/导数/中值定理/积分/级数
│   └── english-vocab-notes.md    # 英语：单词/阅读/长难句/作文
└── modules/
    ├── quiz_network.py           # 计网闯关 6 关（CLI）
    ├── vocab.py                  # 单词抽背 62 词 + 错词本
    └── wrong_words.json          # 错词本（运行时生成，本地文件，勿提交公开仓库）
```

往 `data/` 里加自己的 `.md` / `.txt` 笔记即可扩充知识库，重启程序自动索引。

## 后续路线

- **二期**：PDF 导入、BM25+向量混合检索、错题本、30 题评测集量化引用准确率。
- **三期**：网页界面（问答/闯关/单词）、单词扩到 1000+。
- **四期**：学习看板、复习计划、演示 GIF 与面试讲解稿。

详见 [PLAN.md](PLAN.md) 的四期路线图与每期验收标准。
