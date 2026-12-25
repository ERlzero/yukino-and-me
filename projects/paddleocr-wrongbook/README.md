# 雪乃错题本 · Yukino Wrong-Question Book

拍照/录入错题 → 知识点自动归类 → 本地存储 → 按知识点复习 → 导出 Markdown 错题集。

## 出处与复刻说明

本项目参考 [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR)（Apache-2.0 许可证）的应用方式做复刻改造：借鉴其「文本检测 + 识别」的 OCR 应用思路，**不照抄其代码**。OCR 引擎本身通过可选依赖调用，未安装时自动降级。

## 设计：可插拔 OCR 层

- **有 PaddleOCR 环境**：`add --image 照片.jpg` 直接识别图片文字入错题本。
- **没有 PaddleOCR**：降级为文本录入模式，归类/检索/复习/导出全链路照常可用，零依赖演示。

弱电脑友好：核心逻辑纯 Python 标准库；PaddleOCR 轻量中文模型 CPU 可推理。

## 快速开始（零依赖）

```bash
python3 wrongbook.py demo                 # 一键演示完整链路
python3 wrongbook.py add "求极限 lim(x→0) (sin x - x)/x^3" --answer "-1/6" --note "泰勒系数记错"
python3 wrongbook.py search 计算机网络     # 按知识点检索
python3 wrongbook.py review               # 复习列表（没复习的排前面）
python3 wrongbook.py export               # 导出 Markdown 错题集
```

## 可选：安装 PaddleOCR 开启拍照识别

```bash
pip install paddlepaddle paddleocr   # CPU 版即可，首次运行会自动下载轻量中文模型
python3 wrongbook.py add --image 错题照片.jpg --note "错因"
```

## 知识点归类

关键词规则覆盖：高等数学/微积分、线性代数、概率统计、计算机网络、数据结构、操作系统、计算机组成原理、英语。规则在 `wrongbook.py` 的 `RULES` 中，可按自己的科目扩展；后续可升级为嵌入模型语义分类（见陪学系统 Sentence-Transformers 升级计划）。

## 与雪乃陪学系统整合

- 错题数据 `wrongbook.json` 为本地文件（**不要提交到公开仓库**，含个人学习记录）。
- 导出的 Markdown 错题集可放进陪学系统 `study/data/`，被资料问答检索引用：「我上次子网题错在哪？」
- 按知识点统计错题分布，可喂给学习看板与资料推荐模块。

## 路线图

1. ✅ 录入/归类/检索/导出完整链路（本期）
2. 拍照识别实测 + 手写体优化
3. 错题复习提醒（艾宾浩斯间隔）
4. 与陪学系统问答、看板打通
