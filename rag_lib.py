"""RAG 核心逻辑：切块、嵌入、检索（向量 + BM25 混合）、精排、生成。"""
import json
import math
import os
import re
from collections import Counter

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

BASE_URL = "https://api.deepseek.com"
LLM_MODEL = "deepseek-v4-flash"  # 2026-12-18 评测定案:flash 生成(95%正确率/100%引用准确率,1.5s),pro 保留为裁判
LOCAL_EMBED_MODEL = "intfloat/multilingual-e5-large"  # 定案:评测对照 e5 完胜 potion(Hit@6 19/19 vs 16/19,正确率 95% vs 71%);上传体验靠渐进索引
RERANK_MODEL = "deepseek-v4-flash"
JUDGE_MODEL = "deepseek-v4-pro"  # 评测裁判:与生成解耦,降级生成时不降级裁判,保证判分公平


def get_client():
    """创建 OpenAI 兼容客户端，API key 从 .env 读取。"""
    key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    if not key:
        raise RuntimeError(
            "还没配置 API key：请把 .env.example 复制一份改名为 .env，\n"
            "然后去 https://api.deepseek.com 注册登录 -> 右上角「API 密钥」-> 新建密钥，\n"
            "把 key 粘贴到 .env 文件里。"
        )
    return OpenAI(api_key=key, base_url=BASE_URL)


def split_text(text, chunk_size=500, overlap=50):
    """切块：每段最多 chunk_size 字，段间重叠 overlap 字，避免语义被切断在边界上。"""
    text = text.strip()
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start = end - overlap
    return chunks


_local_embedder = None


def get_local_embedder():
    """懒加载本地嵌入模型：加载一次后复用，避免每次请求重复加载。"""
    global _local_embedder
    if _local_embedder is None:
        os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
        os.environ.setdefault("FASTEMBED_CACHE_PATH", "./.model_cache")
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        from fastembed import TextEmbedding

        _local_embedder = TextEmbedding(LOCAL_EMBED_MODEL)
    return _local_embedder


def embed_texts_local(texts, is_query=False):
    """本地模型嵌入：零 API 成本、离线。

    前缀策略按模型走：e5 系列官方标注前缀必须（query:/passage:），fastembed 不会自动加，
    由这里补；其他模型（如 potion）标了 not necessary，加了反而有害，跳过。
    """
    model = get_local_embedder()
    if "e5" in LOCAL_EMBED_MODEL.lower():
        prefix = "query: " if is_query else "passage: "
        texts = [prefix + t for t in texts]
    return [vec.tolist() for vec in model.embed(texts)]



def rerank_with_coverage(client, question, candidates, top_k=3):
    """精排 + 多篇覆盖兜底。

    对比问答时精排可能把某篇论文的候选全部淘汰（生成上下文只剩一篇，
    模型会诚实地说"只看到一篇"）。若 candidates 覆盖多篇而精排漏掉某篇，
    用该篇排名最高的候选替换末位，保证每篇都有代表段进生成上下文。
    """
    hits = rerank_llm(client, question, [(c["text"], c["score"]) for c in candidates], top_k=top_k)
    by_text = {c["text"]: c for c in candidates}
    covered = {by_text.get(t, {}).get("doc") for t, _ in hits}
    all_docs = {c["doc"] for c in candidates}
    missing = all_docs - covered
    if missing and len(all_docs) > 1 and hits:
        for doc in sorted(missing):
            cand = next((c for c in candidates if c["doc"] == doc), None)
            if cand and cand["text"] not in {t for t, _ in hits}:
                hits[-1] = (cand["text"], cand["score"])
                covered.add(doc)
    return hits


def build_qa_prompt(question, contexts):
    """拼接问答提示词；「只根据资料回答」是减少幻觉的关键约束。

    contexts 为 [{"text": 文本, "doc": 论文名, "page": 页码}, ...]，
    资料行自带论文名与页码，并要求模型句末标注 [第X页]——可核验是产品灵魂。
    """
    lines = []
    for i, c in enumerate(contexts, 1):
        if c.get("page") is not None:
            label = f"[资料{i} · {c['doc']} · 第{c['page']}页]"
        else:
            label = f"[资料{i} · {c['doc']}]"
        lines.append(f"{label}\n{c['text']}")
    context_text = "\n\n".join(lines)
    return (
        "你是一个论文阅读问答助手。请只根据下面的资料回答用户的问题；"
        "如果资料中没有答案，就直说「资料里没有提到」，不要编造。\n"
        "引用规则：每个结论后面必须标注来源页码，例如 [第13页]；"
        "一句话综合了多篇论文时，标 [《论文名》第X页] 区分；"
        "资料行没有页码的结论不用标。\n"
        "范围规则：问题问的是哪个具体设定（实验/数据/方法），就只回答那一个，"
        "不要把相似的其他设定混进来造成矛盾。\n"
        "例外：问题与资料无关、只是问候寒暄或询问身份（如「你好」「你是谁」）时，"
        "不必查资料，直接以第一人称介绍自己：我是论文阅读问答助手，"
        "回答基于你上传的论文原文，论文里没有的内容会明确说明。\n\n"
        f"{context_text}\n\n问题：{question}"
    )


GREETING_REPLY = (
    "你好，我是论文阅读问答助手。"
    "上传论文 PDF 后，你可以问我论文的动机、方法、实验结果、数据集、局限性等问题；"
    "回答基于论文原文，资料中没有的内容我会明确说明，不会编造。"
)

_GREETING_WORDS = (
    "你是谁", "你谁", "你哪位", "你叫什么", "介绍一下你", "介绍下你",
    "你会什么", "你能做什么", "你能干嘛",
    "你好", "您好", "嗨", "哈喽", "hello", "在吗", "在不在",
    "早上好", "中午好", "晚上好", "早",
)


def is_greeting(question):
    """入口规则：纯寒暄/身份类问题（去掉寒暄词后几乎不剩内容）无需检索。

    在 webapp/CLI 入口先拦一道，避免「你是谁」也白跑检索+重排；
    「你好，这篇论文用了什么数据集」这类寒暄+提问混在一起的不拦截；
    规则判漏的会落回正常链路，由生成提示词里的寒暄例外兜底。
    """
    rest = question.strip().lower()
    for w in _GREETING_WORDS:
        rest = rest.replace(w, "")
    rest = rest.translate(str.maketrans("", "", "，。！？!?.,~：: "))
    return len(rest) <= 2


def ask_llm_stream(client, question, contexts):
    """流式生成：逐片段产出（配合 SSE 实现打字机效果）。"""
    stream = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": "你是一个严谨的论文问答助手，只根据给定资料回答。"},
            {"role": "user", "content": build_qa_prompt(question, contexts)},
        ],
        temperature=0.3,
        stream=True,
    )
    for chunk in stream:
        delta = chunk.choices[0].delta.content
        if delta:
            yield delta


def ask_llm(client, question, contexts):
    """一次性生成：把流式输出拼成完整字符串（命令行与评测使用）。

    真正的调用逻辑只存在 ask_llm_stream 一处，这里不做重复配置。
    """
    return "".join(ask_llm_stream(client, question, contexts))


def rerank_llm(client, question, candidates, top_k=3):
    """LLM 精排（RankGPT 思路）：按「能否回答问题」对候选段落打分排序。

    embedding 相似度只能衡量整体语义相似性，无法判断段落能否真正回答问题，
    因此粗筛之后需要精排。candidates 为 [(文本, 相似度), ...]，返回重排后的前 top_k 个。
    """
    candidates_text = "\n\n".join(
        f"[{i}] {text}" for i, (text, _) in enumerate(candidates)
    )
    prompt = (
        "下面有若干段资料（编号从 0 开始）和一个用户问题。\n"
        "你的任务：判断每段资料与问题的相关程度，并按相关度从高到低排序。\n"
        "要求：\n"
        "1. 先逐段给出 0-10 的相关度分数和一句话理由；\n"
        "2. 最后一行只输出排序结果：按相关度从高到低排列的编号列表，"
        "用方括号包裹，例如 [2, 0, 5]，除此之外不要输出任何内容。\n\n"
        f"{candidates_text}\n\n问题：{question}"
    )
    resp = client.chat.completions.create(
        model=RERANK_MODEL,
        messages=[
            {"role": "system", "content": "你是一个检索排序助手，按用户要求的格式输出。"},
            {"role": "user", "content": prompt},
        ],
        temperature=0,
    )
    answer = resp.choices[0].message.content
    # 解析策略：优先取最后一行里的编号；模型偶尔会输出 [1] [5] [0] 这种
    # "每行一个编号"的格式漂移（实测出现过），因此把该行所有方括号组
    # 内的数字按出现顺序展平；最后一行没有编号时退回全文字符提取。
    last_line = answer.strip().splitlines()[-1] if answer.strip() else ""
    if re.search(r"\[[\d,\s]+\]", last_line):
        nums = [int(n) for grp in re.findall(r"\[[\d,\s]+\]", last_line)
                for n in re.findall(r"\d+", grp)]
    elif re.search(r"\[[\d,\s]+\]", answer):
        nums = [int(n) for grp in re.findall(r"\[[\d,\s]+\]", answer)
                for n in re.findall(r"\d+", grp)]
    else:
        nums = [int(n) for n in re.findall(r"\d+", answer)]
    # 去重 + 越界过滤，保持模型给出的顺序
    picked = []
    seen = set()
    for i in nums:
        if i not in seen and 0 <= i < len(candidates):
            seen.add(i)
            picked.append(i)
    if not picked:
        picked = list(range(min(top_k, len(candidates))))
    # 编号不足 top_k 时，用原顺序中未选中的段落补齐（召回兜底，防止丢答案）
    if len(picked) < top_k:
        picked += [i for i in range(len(candidates)) if i not in seen][: top_k - len(picked)]
    return [candidates[i] for i in picked[:top_k]]


# ---------------------------------------------------------------------------
# BM25 关键词检索（手写 Okapi BM25，零第三方依赖）与混合检索
# ---------------------------------------------------------------------------

def tokenize(text):
    """中文分词（无词典依赖）：英文/数字按词切分,中文按二字组(bigram)切分。

    中文不像英文有天然空格分词，二字组是无词典分词的常用做法：
    「论文用的什么数据集」→ 论文/文用/用的/的什/什么/么数/数据/据集。
    二字组保留了词序信息,BM25 关键词匹配时召回更稳。
    """
    text = text.lower()
    tokens = re.findall(r"[a-z0-9]+", text)  # 英文/数字词
    for seg in re.findall(r"[一-鿿]+", text):  # 连续汉字段
        if len(seg) == 1:
            tokens.append(seg)
        else:
            tokens += [seg[i:i + 2] for i in range(len(seg) - 1)]
    return tokens


class Bm25:
    """手写 Okapi BM25 检索器(k1=1.5, b=0.75)。

    与向量检索互补：向量看整体语义（「召回率」和「查全率」语义相近也能命中），
    BM25 看精确关键词（问题里出现「数据集」就一定能找回含「数据集」的段）。
    索引序列化到 JSON:{chunk_id: {"tokens": [...], "doc": 文档名}},
    df / avgdl 等统计量加载时全量重算(O(总词数)，个人知识库毫秒级）。
    """

    def __init__(self):
        self.docs = {}  # chunk_id -> {"tokens": [...], "doc": doc_name}
        self.df = Counter()
        self.n = 0
        self.avgdl = 0.0

    def refresh_stats(self):
        """重算文档频率 df 与平均文档长度 avgdl。"""
        self.df = Counter()
        total_len = 0
        for entry in self.docs.values():
            for t in set(entry["tokens"]):
                self.df[t] += 1
            total_len += len(entry["tokens"])
        self.n = len(self.docs)
        self.avgdl = total_len / self.n if self.n else 0.0

    def add_chunks(self, ids, texts, doc_name):
        for cid, text in zip(ids, texts):
            self.docs[cid] = {"tokens": tokenize(text), "doc": doc_name}

    def remove_chunks(self, ids):
        for cid in ids:
            self.docs.pop(cid, None)

    def score(self, query):
        """Okapi BM25 打分：返回 {chunk_id: 分数}。

        score(q, d) = Σ idf(t) · f(t,d)·(k1+1) / (f(t,d) + k1·(1-b+b·dl/avgdl))
        - idf:词越稀有权重越高f:词频饱和（出现 10 次不会给 10 倍分）；
        - dl/avgdl:段落越长越稀释，惩罚超长段落。
        """
        k1, b = 1.5, 0.75
        scores = {}
        for cid, entry in self.docs.items():
            tf = Counter(entry["tokens"])
            dl = len(entry["tokens"])
            s = 0.0
            for t in set(tokenize(query)):
                if t not in tf:
                    continue
                df_t = self.df.get(t, 0)
                idf = math.log((self.n - df_t + 0.5) / (df_t + 0.5) + 1)
                f = tf[t]
                s += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * dl / self.avgdl))
            scores[cid] = s
        return scores

    def score_top(self, query, k):
        """按分数降序取前 k 个（只保留分数 > 0 的命中段）。"""
        ranked = sorted(self.score(query).items(), key=lambda x: x[1], reverse=True)
        return [(cid, s) for cid, s in ranked[:k] if s > 0]

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"docs": self.docs}, f, ensure_ascii=False)

    @classmethod
    def load(cls, path):
        bm = cls()
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                bm.docs = json.load(f)["docs"]
        bm.refresh_stats()
        return bm


def rrf_fuse(ranked_lists, k=60):
    """倒数排名融合(Reciprocal Rank Fusion):score = Σ 1/(k + rank),rank 从 1 起。

    向量距离和 BM25 分数不在同一量纲、无法直接相加,RRF 只关心「排名」：
    两路都排得靠前的段自然获得最高融合分。无需调权重,k=60 是业界常用经验值。
    ranked_lists 为 [[chunk_id, ...], ...]，返回 [(chunk_id, 融合分), ...] 降序。
    """
    fused = {}
    for ranked in ranked_lists:
        for rank, cid in enumerate(ranked, start=1):
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (k + rank)
    return sorted(fused.items(), key=lambda x: x[1], reverse=True)


_SCOPE_STOPWORDS = {"今天", "明天", "昨天", "方法", "研究", "论文", "基于", "驱动", "优化", "生成", "学习", "深度"}


def guess_doc_scopes(question, doc_names):
    """从问题里识别用户指定的论文（可能多篇），返回 doc_name 列表。

    文件名按非字母数字切词后，看特征片段是否出现在问题里：
    「杨怡萍这篇论文…」→ [杨怡萍文]；「王昊和李惠这两篇…」→ [王昊文, 李惠文]，支持跨论文对比提问。
    片段长度要求中文 ≥2、英文/数字 ≥3，常见泛词（今天/方法/研究…）跳过防误伤。
    """
    q = question.lower()
    hits = {}  # doc_name -> 最长命中片段长度
    for name in doc_names:
        for tok in re.split(r"[^0-9A-Za-z\u4e00-\u9fff]+", os.path.basename(name).lower()):
            if tok in _SCOPE_STOPWORDS:
                continue
            if (tok.isascii() and len(tok) >= 3) or (not tok.isascii() and len(tok) >= 2):
                if tok in q and len(tok) > hits.get(name, 0):
                    hits[name] = len(tok)
    return sorted(hits, key=lambda n: -hits[n])


def guess_doc_scope(question, doc_names):
    """单篇版：返回最明确的一篇或 None（供模糊指代守卫等单篇语义处用）。"""
    scopes = guess_doc_scopes(question, doc_names)
    return scopes[0] if scopes else None


def _has_cjk(text):
    return bool(re.search(r"[\u4e00-\u9fff]", text))


def _strip_doc_mentions(question, doc_names):
    """剥掉问题里点名的论文名（如 journal.pone.0261870、杨怡萍）。

    两个用途：① 翻译时不带论文名，杂质会稀释查询向量（实测排名从 2 掉到 14）；
    ② BM25 时不带论文名，否则英文论文名被切成词去命中 DOI 页眉等垃圾段。
    """
    q = question
    if doc_names:
        for name in doc_names:
            for tok in re.split(r"[^0-9A-Za-z\u4e00-\u9fff]+", os.path.basename(name).lower()):
                if tok in _SCOPE_STOPWORDS:
                    continue
                if (tok.isascii() and len(tok) >= 3) or (not tok.isascii() and len(tok) >= 2):
                    q = re.sub(re.escape(tok), " ", q, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", q).strip()


def translate_query(question, doc_names=None):
    """查询翻译：中文问题 → 英文，纯英文问题 → 中文，供跨语言检索用。

    跨语言检索的经典缺口：中文问题对英文段落的语义匹配很弱，
    把问题翻译成目标语言再查一遍能显著提升英文论文的召回。
    用 v4-flash 翻译（~1 秒）；无 key 或失败时返回 None，退回单语检索。
    """
    q = _strip_doc_mentions(question, doc_names)
    target = "英文" if _has_cjk(q) else "中文"
    try:
        client = get_client()
        resp = client.chat.completions.create(
            model=RERANK_MODEL,
            messages=[
                {"role": "system", "content": "你是翻译助手，只输出译文，不要解释。"},
                {"role": "user", "content": f"把下面的问题翻译成{target}：\n{q}"},
            ],
            temperature=0,
        )
        text = (resp.choices[0].message.content or "").strip()
        return text or None
    except Exception:
        return None


def doc_language(bm25_docs, doc_name):
    """判断一篇论文的语言：抽样该文档若干段，看中文字符占比。

    用于「同语言查询」策略：中文论文用中文查询，英文论文用英文查询，
    避免双语融合时弱势语言的一路查询变成纯噪声稀释信号。
    """
    samples = [e["tokens"] for e in list(bm25_docs.values()) if e["doc"] == doc_name][:20]
    text = "".join("".join(t) for t in samples)
    if not text:
        return "zh"
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    return "zh" if cjk / len(text) > 0.3 else "en"


_DEICTIC_WORDS = ("这篇论文", "该论文", "这篇文章", "该文", "本文", "它的")


def is_vague_paper_question(question, doc_names):
    """问题用「这篇论文」指代但没点名、也没有任何论文名线索 → 需要澄清。

    否则全库语义检索会随便指向一篇局限讨论最密集的论文,答非所问。
    """
    if not any(w in question for w in _DEICTIC_WORDS):
        return False
    return guess_doc_scope(question, doc_names) is None


VAGUE_CLARIFY_REPLY = (
    "问题里提到「这篇论文」或「它的」这类指代，但没有指定是哪一篇。"
    "请在「检索范围」里点选论文，或在问题里带上论文名/作者名（例如「杨怡萍这篇论文的局限是什么？」）。"
)


def hybrid_retrieve(collection, question, top_n=6, bm25_path="bm25_index.json", doc_scope=None):
    """混合检索：稠密向量（中英双语查询）+ BM25 三路召回,RRF 融合后取 top_n。

    doc_scope 可为论文名、论文名列表（多选对比），或 None（自动从问题里猜，
    问题点名了哪几篇就只检索那几篇，防跨论文串源）。
    返回 [{"id": ..., "text": ..., "score": ..., "doc": ..., "page": ...}, ...]，score 为 RRF 融合分。
    """
    bm25 = Bm25.load(bm25_path)
    doc_names = {entry["doc"] for entry in bm25.docs.values()}
    scopes = doc_scope or guess_doc_scopes(question, doc_names)
    if isinstance(scopes, str):
        scopes = [scopes]
    scopes = [s for s in scopes if s in doc_names] or None
    id2info = {}  # chunk_id -> (text, doc_name, page)，稠密结果顺手缓存

    def _dense_rank(q_text, n):
        """单语查询：返回按相似度排序的 chunk_id 列表。"""
        vec = embed_texts_local([q_text], is_query=True)[0]
        kw = {"query_embeddings": [vec], "n_results": n}
        if scopes:
            kw["where"] = {"doc_name": {"$in": scopes}}
        res = collection.query(**kw)
        ids = list(res["ids"][0]) if res["ids"] else []
        for cid, text, meta in zip(ids, res["documents"][0] or [], res["metadatas"][0] or []):
            meta = meta or {}
            id2info[cid] = (text, meta.get("doc_name", ""), meta.get("page", None))
        return ids

    def _rank(dense_ids, sparse_ids, n=None):
        if scopes:
            dense_ids = [cid for cid in dense_ids if bm25.docs.get(cid, {}).get("doc") in scopes]
            sparse_ids = [cid for cid in sparse_ids if bm25.docs.get(cid, {}).get("doc") in scopes]
        return rrf_fuse([dense_ids, sparse_ids])[: (n or top_n)]

    # 路 1：稠密向量——限定论文时用「同语言查询」（中文论文中文问、英文论文英文问，
    # 双语融合会把弱势语言的一路变成噪声稀释信号）；范围含多语言论文或全库时双语各查一遍 RRF 合并
    n = max(top_n, 30)
    cross_lang = False  # 跨语言查询是边缘场景（译文措辞有波动），多给精排几个候选

    def _build_dense():
        nonlocal cross_lang
        if scopes:
            langs = {doc_language(bm25.docs, s) for s in scopes}
            q_lang = "zh" if _has_cjk(question) else "en"
            if len(langs) == 1 and q_lang == next(iter(langs)):
                return _dense_rank(question, n)
            cross_lang = True
            tr = translate_query(question, doc_names)
            if len(langs) == 1:
                return _dense_rank(tr or question, n)
            ranked = _dense_rank(question, n)
            if tr and tr != question:
                ranked = [cid for cid, _ in rrf_fuse([ranked, _dense_rank(tr, n)])]
            return ranked
        ranked = _dense_rank(question, n)
        tr = translate_query(question, doc_names)
        if tr and tr != question:
            ranked = [cid for cid, _ in rrf_fuse([ranked, _dense_rank(tr, n)])]
        return ranked

    dense_ranked = _build_dense()

    # 路 2：BM25 关键词（剥掉论文名再检索，防止论文名碎片命中 DOI 页眉等垃圾段）
    sparse_ranked = [cid for cid, _ in bm25.score_top(_strip_doc_mentions(question, doc_names), max(top_n, 50))]

    if scopes and len(scopes) > 1:
        # 多篇对比：按论文配额均衡候选——每篇至少 per 个，防止一篇内容密集就霸榜
        per_doc = {}
        for s in scopes:
            dd = [cid for cid in dense_ranked if bm25.docs.get(cid, {}).get("doc") == s]
            ss = [cid for cid in sparse_ranked if bm25.docs.get(cid, {}).get("doc") == s]
            per_doc[s] = rrf_fuse([dd, ss])
        per = max(2, top_n // len(scopes))
        picked = []
        counts = {s: 0 for s in scopes}
        flat = sorted((c for lst in per_doc.values() for c in lst), key=lambda x: -x[1])
        for cid, score in flat:
            s = bm25.docs.get(cid, {}).get("doc")
            if s in counts and counts[s] < per and len(picked) < top_n:
                picked.append((cid, score))
                counts[s] += 1
        for cid, score in flat:
            if len(picked) >= top_n:
                break
            if (cid, score) not in picked:
                picked.append((cid, score))
        fused = picked
    else:
        fused = _rank(dense_ranked, sparse_ranked, n=max(top_n, 8) if cross_lang else None)
    # 限定后一无所获（可能是文件名写错），退回全库检索兜底
    if not fused and scopes:
        scopes = None
        cross_lang = False
        dense_ranked = _build_dense()
        fused = _rank(dense_ranked, sparse_ranked)

    # BM25 独有命中单独查 chroma 补齐文本
    missing = [cid for cid, _ in fused if cid not in id2info]
    if missing:
        got = collection.get(ids=missing)
        for cid, text, meta in zip(got["ids"], got["documents"], got["metadatas"]):
            meta = meta or {}
            id2info[cid] = (text, meta.get("doc_name", ""), meta.get("page", None))

    out = []
    for cid, score in fused:
        text, doc, page = id2info.get(cid, ("", "", None))
        out.append({
            "id": cid,
            "text": text,
            "score": round(score, 3),
            "doc": doc,
            "page": page
        })
    return out

