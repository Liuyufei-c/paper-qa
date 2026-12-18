# paper-qa · 论文阅读问答

上传论文 PDF,获得**带页码引用的问答**与**四段式结构化笔记**——每个结论都标注 `[第X页]`,翻原文即可核对,拒绝不可核验的回答。

> 7 天作品(2026-12):解决"用大模型读论文时回答没有出处、多文献混淆、笔记难复用"的痛点。完整选题与取舍见 [痛点陈述.md](痛点陈述.md)。

## 核心特性

- **📌 页码引用**:回答句句标 `[第X页]`(PDF 页码),检索块永不跨页,页号与用户视角对齐;
- **🔍 混合检索**:稠密向量(中英双语查询)+ BM25,RRF 融合,LLM 精排;
- **📄 多论文不串源**:问题点名哪篇就只检索哪篇;网页端可多选论文做对比提问,引用自动升级为 `[《论文名》第X页]`;
- **🌏 跨语言**:中文问英文论文、英文问中文论文(查询翻译 + 同语言查询策略);
- **📝 四段式笔记**:动机/方法/结果/局限,每句带页码,可导出 Markdown(并行生成,单篇约 30~40 秒);
- **⚡ 渐进索引**:上传即解析(0.1 秒)、BM25 立即可问,向量索引后台补全后自动升级混合检索;
- **🔒 只答资料里的**:检索片段外不编造;指代不清("这篇论文"没点名)反问澄清,不瞎猜。

## 评测数据(21 题评测集,裁判逐题存档可审计)

| 指标 | 数值 |
|---|---|
| 答案正确率 | **20/21(95%)** |
| 引用准确率(答对题中 [第X页] 命中正确页码) | **18/18(100%)** |
| 检索 Hit@6(页级,漏检 0) | **19/19** |
| MRR | 0.789 |
| 平均时延 | 检索 0.6s / 精排 5~6s / 生成 1.5s |

- 评测集:[data/评测集.json](data/评测集.json)(21 题,每题标注正确页码,出题后程序化自检);
- 报告:[docs/评测报告-multilingual-e5-large-deepseek-v4-flash.md](docs/评测报告-multilingual-e5-large-deepseek-v4-flash.md),逐题明细(回答+裁判理由)见 docs/评测明细-*.json;
- 嵌入模型对照实验:[docs/双模型对比.md](docs/双模型对比.md)(e5-large 完胜 potion,速度问题由渐进索引解决);
- 用户反馈:[docs/反馈日志.md](docs/反馈日志.md)。

## 快速开始

```bash
python -m venv .venv && source .venv/Scripts/activate   # Windows Git Bash
pip install -r requirements.txt
cp .env.example .env   # 填入 DEEPSEEK_API_KEY

mkdir papers            # 放入测试论文 PDF
python build_db.py      # 建库(首次会下载嵌入模型,约 2GB)

# 命令行问答
python ask_db.py "这篇论文的数据集是在哪里收集的?"

# 四段式笔记
python make_notes.py    # 输出 notes/*.md

# 网页版(上传 PDF + 问答/笔记两页签)
python webapp.py        # 打开 http://127.0.0.1:8000
```

## 技术架构

```
PDF → pdf_loader 按页切块(块永不跨页,带页码)
    → 嵌入(e5-large,本地离线)→ chromadb + 手写 BM25(增量索引)
    → 混合检索(论文名限定 + 跨语言双语查询 + 论文名剥离防污染)
    → LLM 精排(flash) → 生成(flash,句末强制 [第X页])
```

- 嵌入与 BM25 全离线,不依赖外部服务;LLM 走 DeepSeek(OpenAI 兼容接口);
- 检索管线复用自 [rag-qa](https://github.com/Liuyufei-c/rag-qa)(公司制度文档问答),证明"管线与场景解耦";
- 评测体系:页级 Hit@k / LLM 裁判判分(输出 1/0+理由)/ 引用准确率,逐题明细落盘可审计。

## 目录结构

```
paper-qa/
├── pdf_loader.py      # PDF 按页切块
├── build_db.py        # 建库(增量索引)
├── rag_lib.py         # 检索/精排/生成核心
├── ask_db.py          # 命令行问答
├── make_notes.py      # 四段式笔记(并行 map-reduce)
├── webapp.py          # 网页版(FastAPI + SSE)
├── eval_retrieval.py  # 离线评测
├── verify_notes.py    # 笔记引用自动核对
├── data/评测集.json   # 21 题评测集
├── docs/              # 评测报告/双模型对比/反馈日志/面试素材
└── static/            # 前端(单文件)
```

## 边界说明(本版明确不做)

扫描版 PDF 的 OCR、PPT 解析、跨论文自动对比表格、多轮对话记忆(指代不清反问澄清)、多租户隔离(单机共享库,提供移除功能)。

## 作者

刘雨菲 · 软件工程方向,作品用于玻尔科学空间产品经理岗位申请。相关作品:rag-qa(公司制度文档问答)。
