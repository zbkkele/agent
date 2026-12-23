import os
import re
from typing import Any

from app.agent import AgentServices, get_services
from app.graph.state import AgentState, now_ms, append_trace


# FAQ命中级别
LEVEL_EXACT = "EXACT"
LEVEL_CANDIDATE = "CANDIDATE"
LEVEL_NONE = "NONE"

_PUNCT_PATTERN = re.compile(r"[\s，。！？、,.!?；;：:“”‘’\"'（）()【】\[\]—\-]+")


def normalize(text: str) -> str:
    """文本归一化：转小写并去除所有标点和空白，便于做字面匹配。"""
    return _PUNCT_PATTERN.sub("", (text or "").lower())


def _bigrams(text: str) -> set[str]:
    """把文本切成相邻两字的片段（二元组 bigram）集合。

    例如 "校园卡" → {"校园", "园卡"}，用于计算两段文本的字面重合度。
    长度小于 2 时直接返回单字集合（空文本返回空集合）。
    """
    if (len(text) < 2):
        return {text} if text else set()
    else:
        return {text[i:i + 2] for i in range(len(text) - 1)}


def lexical_score(question: str, faq_question: str, keywords: str = "") -> float:
    """计算问题与某条 FAQ 问题的字面相似度（0~1）。

    打分规则：
    1. 若 FAQ 问题整体是用户问题的子串，给一个较高基础分（0.75 起，按长度占比微调）；
    2. 否则用 bigram 重合度（Dice 系数）计算字面相似度；
    3. 若配置了关键词且命中比例 >= 50%，用关键词得分兜底/抬分；
    4. 最终结果封顶为 1.0。
    """
    q = normalize(question)
    f = normalize(faq_question)
    if f in q:
        score = 0.75 + 0.25 * (len(f) / len(q))
    else:
        q_grams, f_grams = _bigrams(question), _bigrams(faq_question)
        total = len(q_grams) + len(f_grams)
        score = (2 * len(q_grams & f_grams) / total) if total else 0.0
    keywords_list = [item.strip() for item in (keywords or "").split(",") if item.strip()]
    if keywords_list:
        hits = sum(1 for keyword in keywords_list if keyword.lower() in (question or "").lower())
        ratio = hits / len(keywords_list)
        if ratio >= 0.5:
            score = max(score, 0.6 + 0.3 * ratio)
    return min(1.0, score)


async def match_faq(question: str, services: AgentServices) -> dict[str, Any]:
    """在 FAQ 集合中匹配最相似的一条。

    流程：
    1. 取出全部 FAQ（用于字面打分），同时用向量检索取 Top20（用于语义打分）；
    2. 遍历启用的 FAQ，取“向量分”和“字面分”的较大值作为该条最终分；
    3. 选出最高分条目，并按阈值判定 EXACT / CANDIDATE / NONE；
    4. 没有任何可用 FAQ 时返回空结果（level=NONE）。
    """
    services = services or get_services()
    empty: dict[str, Any] = {
        "faqId": 0, "question": "", "answer": "", "category": "", "priority": "", "keywords": "", "score": 0.0,
        "level": LEVEL_NONE,
    }
    rows = services.store.load_faqs()
    vector = (await services.embedder.embed([question]))[0]
    hits = services.store.search_faq(vector, 20)
    vector_scores = {str(hit.get("faq_id", "")): float(hit.get("score", 0.0)) for hit in hits}
    best: dict[str, Any] | None = None
    for row in rows:
        if not bool(row.get("enabled", True)):
            continue
        faq_id = row.get("faq_id", "")
        score = max(
            vector_scores.get(faq_id, 0.0),
            lexical_score(question, str(row.get("question", "")), str(row.get("keywords", "")), )
        )
        if best is None or score > best["score"]:
            best = {
                "faqId": int(faq_id.replace("faq_", "")),
                "question": str(row.get("question", "")),
                "answer": str(row.get("answer", "")),
                "category": str(row.get("category", "")),
                "priority": str(row.get("priority", "")),
                "keywords": str(row.get("keywords", "")),
                "score": round(score, 4),
                "level": LEVEL_NONE,
            }
    if best is None:
        return empty

    exact_score = float(os.getenv("FAQ_EXACT_SCORE", "0.92"))
    candidate_score = float(os.getenv("FAQ_CANDIDATE_SCORE", "0.7"))
    if best["score"] > exact_score:
        best["level"] = LEVEL_EXACT
    elif best["score"] >= candidate_score:
        best["level"] = LEVEL_CANDIDATE
    return best


async def faq_node(state: AgentState) -> dict[str, Any]:
    start = now_ms()
    question = state.get("question", "")
    services = get_services()
    match = await match_faq(question, services)
    level = match.get("level", LEVEL_NONE)
    if level == LEVEL_EXACT:
        hit_type = "FAQ_EXACT"
        answer = match.get("answer", "")
        confidence = float(match.get("score", 0.0))
    elif level == LEVEL_CANDIDATE:
        hit_type = "FAQ_CANDIDATE"
        answer = match.get("answer", "")
        confidence = float(match.get("score", 0.0))
    else:
        hit_type = "NONE"
        answer = ""
        confidence = 0.0
    summary = f"命中级别={level} 相似度={match.get('score', 0.0)}"
    append_trace(state, "FAQ", int(now_ms() - start), summary)
    return {
        "faq_match": match,
        "hit_type": hit_type,
        "answer": answer,
        "confidence": confidence,
    }
