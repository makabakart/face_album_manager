from __future__ import annotations

import re
import unicodedata
from collections import Counter
from difflib import SequenceMatcher
from typing import Any

_CONTEXT_LABEL_TOKENS = (
    "照片",
    "图片",
    "视频",
    "相册",
    "截图",
    "长图",
    "原图",
    "备份",
    "精选",
    "合集",
    "未分类",
    "待整理",
    "已整理",
)
_GENERIC_LABELS = {
    "照片",
    "图片",
    "视频",
    "截图",
    "长图",
    "原图",
    "备份",
    "精选",
    "合集",
    "未分类",
    "待整理",
    "已整理",
    "其他",
    "杂项",
}
_MULTI_PERSON_SEPARATORS = ("、", "，", ",", "/", "\\", "&", "+", " 和 ")


def annotate_confusion_suggestions(confusions: dict[str, Any]) -> dict[str, Any]:
    items = [item for item in confusions.get("items", []) if isinstance(item, dict)]
    for item in items:
        item["suggestion"] = build_confusion_suggestion(item)
    summary = confusions.get("summary") if isinstance(confusions.get("summary"), dict) else {}
    summary.update(confusion_suggestion_summary(items))
    result = dict(confusions)
    result["items"] = items
    result["summary"] = summary
    return result


def build_confusion_suggestion(item: dict[str, Any]) -> dict[str, Any]:
    left = item.get("left") if isinstance(item.get("left"), dict) else {}
    right = item.get("right") if isinstance(item.get("right"), dict) else {}
    similarity = _float_or_none(item.get("similarity"))
    same_filenames = _shared_sample_filenames(left, right)
    left_name = str(left.get("name") or "")
    right_name = str(right.get("name") or "")
    name_score = _name_similarity(left_name, right_name)
    label_hygiene = build_label_hygiene_hint(left_name, right_name)
    report_count = int(item.get("misidentified_count") or 0)
    reasons: list[str] = []
    score = 0

    if similarity is not None and similarity >= 0.985:
        score += 3
        reasons.append(f"prototype 相似度 {similarity:.3f}")
    elif similarity is not None and similarity >= 0.94:
        score += 2
        reasons.append(f"prototype 相似度 {similarity:.3f}")

    if len(same_filenames) >= 2:
        score += 3
        reasons.append(f"{len(same_filenames)} 个样本文件名重合")
    elif len(same_filenames) == 1:
        score += 1
        reasons.append("1 个样本文件名重合")

    if name_score >= 0.92:
        score += 2
        reasons.append("人物名称高度相似")
    elif name_score >= 0.76:
        score += 1
        reasons.append("人物名称相近")

    if label_hygiene.get("possible_alias"):
        score += 4
        reasons.append("人物标签疑似同一人别名")
    elif label_hygiene.get("label_quality_issue"):
        reasons.append("人物标签可能不是单一人物")

    if report_count > 0:
        reasons.append(f"评估报告误识别 {report_count} 次")

    source = str(item.get("source") or "")
    if label_hygiene.get("possible_alias"):
        code = "possible_label_alias"
        label = "疑似标签别名"
        action_hint = "优先核对是否同一人或同一人物的不同文件夹名；若确认同一人，请合并人物或建立一致标签后再更新索引。"
        tone = "merge"
    elif score >= 5:
        code = "likely_same_person"
        label = "疑似重复人物"
        action_hint = "优先分别打开核对；若确为同一人，使用“合并到此”。"
        tone = "merge"
    elif source == "report" or report_count > 0:
        code = "reported_misidentification"
        label = "评估误识别"
        action_hint = "先核对两边样本；确实不同则“确认不同人”，同一人则合并。"
        tone = "review"
    elif score >= 3:
        code = "strong_similarity"
        label = "高相似"
        action_hint = "重点检查样本是否来自同一人，处理后重新导出索引。"
        tone = "review"
    else:
        code = "manual_review"
        label = "人工复核"
        action_hint = "样本证据不足，建议打开两边人物后再决定。"
        tone = "neutral"

    return {
        "code": code,
        "label": label,
        "tone": tone,
        "score": score,
        "name_similarity": round(name_score, 4),
        "shared_filename_count": len(same_filenames),
        "shared_filenames": same_filenames[:5],
        "report_misidentified_count": report_count,
        "label_hygiene": label_hygiene,
        "reasons": reasons[:4],
        "action_hint": action_hint,
    }


def confusion_suggestion_summary(items: list[dict[str, Any]]) -> dict[str, Any]:
    counter = Counter()
    for item in items:
        suggestion = item.get("suggestion")
        if not isinstance(suggestion, dict):
            suggestion = build_confusion_suggestion(item)
        code = str(suggestion.get("code") or "manual_review")
        counter[code] += 1
        label_hygiene = suggestion.get("label_hygiene") if isinstance(suggestion.get("label_hygiene"), dict) else {}
        if label_hygiene.get("label_quality_issue"):
            counter["label_quality_issue"] += 1
    return {
        "suggestion_counts": dict(counter),
        "possible_label_alias": int(counter.get("possible_label_alias") or 0),
        "label_quality_issue": int(counter.get("label_quality_issue") or 0),
        "likely_same_person": int(counter.get("likely_same_person") or 0),
        "reported_misidentification": int(counter.get("reported_misidentification") or 0),
    }


def label_alias_groups(items: list[dict[str, Any]], limit: int = 8) -> list[dict[str, Any]]:
    parents: dict[int, int] = {}
    members: dict[int, dict[str, Any]] = {}
    edges: list[dict[str, Any]] = []

    def active_member(side: dict[str, Any]) -> bool:
        return any(
            int(side.get(field) or 0) > 0
            for field in ("face_count", "image_count", "video_count")
        ) or bool(side.get("cover_url"))

    def find(cluster_id: int) -> int:
        parents.setdefault(cluster_id, cluster_id)
        while parents[cluster_id] != cluster_id:
            parents[cluster_id] = parents[parents[cluster_id]]
            cluster_id = parents[cluster_id]
        return cluster_id

    def union(left_id: int, right_id: int) -> None:
        left_root = find(left_id)
        right_root = find(right_id)
        if left_root != right_root:
            parents[right_root] = left_root

    for item in items:
        if not isinstance(item, dict):
            continue
        suggestion = item.get("suggestion")
        if not isinstance(suggestion, dict):
            suggestion = build_confusion_suggestion(item)
        if str(suggestion.get("code") or "") != "possible_label_alias":
            continue
        left = item.get("left") if isinstance(item.get("left"), dict) else {}
        right = item.get("right") if isinstance(item.get("right"), dict) else {}
        left_id = _int_or_none(left.get("cluster_id"))
        right_id = _int_or_none(right.get("cluster_id"))
        if left_id is None or right_id is None or left_id == right_id:
            continue
        if not active_member(left) or not active_member(right):
            continue
        label_hygiene = suggestion.get("label_hygiene") if isinstance(suggestion.get("label_hygiene"), dict) else {}
        members[left_id] = _alias_member_payload(left, label_hygiene.get("left"))
        members[right_id] = _alias_member_payload(right, label_hygiene.get("right"))
        union(left_id, right_id)
        edges.append(
            {
                "left_cluster_id": left_id,
                "right_cluster_id": right_id,
                "left_name": left.get("name"),
                "right_name": right.get("name"),
                "risk": item.get("risk"),
                "source": item.get("source"),
                "similarity": _float_or_none(item.get("similarity")),
                "misidentified_count": int(item.get("misidentified_count") or suggestion.get("report_misidentified_count") or 0),
                "alias_basis": label_hygiene.get("alias_basis") or "",
                "review_decision": _review_decision_for_item(item),
            }
        )

    grouped: dict[int, dict[str, Any]] = {}
    for cluster_id, member in members.items():
        root = find(cluster_id)
        grouped.setdefault(root, {"members": {}, "pairs": []})
        grouped[root]["members"][cluster_id] = member
    for edge in edges:
        root = find(int(edge["left_cluster_id"]))
        group = grouped.setdefault(root, {"members": {}, "pairs": []})
        group["pairs"].append(edge)

    results: list[dict[str, Any]] = []
    for group in grouped.values():
        group_members = sorted(
            group["members"].values(),
            key=lambda item: (-int(item.get("face_count") or 0), str(item.get("name") or "")),
        )
        if len(group_members) < 2:
            continue
        pairs = list(group.get("pairs") or [])
        canonical_counter = Counter(str(member.get("canonical") or "") for member in group_members if member.get("canonical"))
        canonical = canonical_counter.most_common(1)[0][0] if canonical_counter else ""
        similarities = [float(edge["similarity"]) for edge in pairs if edge.get("similarity") is not None]
        misidentified_count = sum(int(edge.get("misidentified_count") or 0) for edge in pairs)
        report_pair_count = sum(1 for edge in pairs if edge.get("source") == "report" or int(edge.get("misidentified_count") or 0) > 0)
        high_pair_count = sum(1 for edge in pairs if edge.get("risk") == "high")
        same_person_pair_count = sum(1 for edge in pairs if edge.get("review_decision") == "same_person")
        distinct_pair_count = sum(1 for edge in pairs if edge.get("review_decision") == "distinct")
        reviewed_pair_count = same_person_pair_count + distinct_pair_count
        pending_pair_count = max(0, len(pairs) - reviewed_pair_count)
        results.append(
            {
                "canonical": canonical,
                "member_count": len(group_members),
                "pair_count": len(pairs),
                "report_pair_count": report_pair_count,
                "misidentified_count": misidentified_count,
                "high_pair_count": high_pair_count,
                "reviewed_pair_count": reviewed_pair_count,
                "same_person_pair_count": same_person_pair_count,
                "distinct_pair_count": distinct_pair_count,
                "pending_pair_count": pending_pair_count,
                "all_pairs_marked_same_person": bool(pairs) and same_person_pair_count == len(pairs),
                "has_distinct_review": distinct_pair_count > 0,
                "max_similarity": max(similarities) if similarities else None,
                "members": group_members,
                "pairs": sorted(
                    pairs,
                    key=lambda edge: (
                        -int(edge.get("misidentified_count") or 0),
                        0 if edge.get("source") == "report" else 1,
                        -(float(edge["similarity"]) if edge.get("similarity") is not None else -1.0),
                    ),
                )[:6],
            }
        )

    results.sort(
        key=lambda group: (
            -int(group.get("misidentified_count") or 0),
            -int(group.get("high_pair_count") or 0),
            -int(group.get("pair_count") or 0),
            str(group.get("canonical") or ""),
        )
    )
    return results[: max(0, int(limit))]


def _review_decision_for_item(item: dict[str, Any]) -> str:
    if item.get("reviewed_same_person"):
        return "same_person"
    if item.get("reviewed"):
        return "distinct"
    review = item.get("review")
    if isinstance(review, dict):
        return str(review.get("decision") or "")
    try:
        return str(review["decision"] or "") if review is not None else ""
    except (KeyError, TypeError, IndexError):
        return ""


def confusion_priority_key(item: dict[str, Any]) -> tuple[int, int, int, float, str, str]:
    suggestion = item.get("suggestion")
    if not isinstance(suggestion, dict):
        suggestion = build_confusion_suggestion(item)
    code = str(suggestion.get("code") or "")
    source = str(item.get("source") or "")
    misidentified_count = int(item.get("misidentified_count") or suggestion.get("report_misidentified_count") or 0)
    if code == "possible_label_alias":
        category = 0
    elif code == "reported_misidentification" or source == "report" or misidentified_count > 0:
        category = 1
    elif code == "likely_same_person":
        category = 2
    elif item.get("risk") == "high":
        category = 3
    else:
        category = 4
    risk_rank = {"high": 0, "medium": 1, "low": 2}.get(str(item.get("risk") or ""), 3)
    similarity = _float_or_none(item.get("similarity"))
    left = item.get("left") if isinstance(item.get("left"), dict) else {}
    right = item.get("right") if isinstance(item.get("right"), dict) else {}
    return (
        category,
        risk_rank,
        -misidentified_count,
        -(similarity if similarity is not None else -1.0),
        str(left.get("name") or ""),
        str(right.get("name") or ""),
    )


def confusion_review_priority(item: dict[str, Any]) -> dict[str, Any]:
    suggestion = item.get("suggestion")
    if not isinstance(suggestion, dict):
        suggestion = build_confusion_suggestion(item)
    code = str(suggestion.get("code") or "")
    source = str(item.get("source") or "")
    misidentified_count = int(item.get("misidentified_count") or suggestion.get("report_misidentified_count") or 0)
    if code == "possible_label_alias":
        return {
            "code": "resolve_possible_label_alias",
            "label": "优先确认标签别名",
            "rank": 1,
        }
    if code == "reported_misidentification" or source == "report" or misidentified_count > 0:
        return {
            "code": "fix_reported_misidentification",
            "label": "优先修复评估误识别",
            "rank": 1,
        }
    if code == "likely_same_person":
        return {
            "code": "merge_duplicate_candidate",
            "label": "优先确认疑似重复人物",
            "rank": 2,
        }
    return {
        "code": "review_similarity_risk",
        "label": "复核高相似风险",
        "rank": 3,
    }


def build_label_hygiene_hint(left_name: str, right_name: str) -> dict[str, Any]:
    left = label_hygiene_for_name(left_name)
    right = label_hygiene_for_name(right_name)
    left_canonical = str(left.get("canonical") or "")
    right_canonical = str(right.get("canonical") or "")
    exact_alias = bool(left_canonical and left_canonical == right_canonical and left_canonical not in _normalized_generic_labels())
    containment_alias = (
        bool(left_canonical and right_canonical)
        and min(len(left_canonical), len(right_canonical)) >= 2
        and (left_canonical in right_canonical or right_canonical in left_canonical)
        and not left.get("generic_bucket")
        and not right.get("generic_bucket")
    )
    possible_alias = exact_alias or containment_alias
    return {
        "left": left,
        "right": right,
        "possible_alias": possible_alias,
        "alias_basis": "same_canonical_label" if exact_alias else "canonical_containment" if containment_alias else "",
        "label_quality_issue": bool(possible_alias or left.get("issue") or right.get("issue")),
    }


def label_hygiene_for_name(name: str) -> dict[str, Any]:
    normalized = _normalize_name(name)
    canonical = _canonical_person_label(name)
    generic_bucket = normalized in _normalized_generic_labels() or not canonical
    multi_person_label = any(separator in name for separator in _MULTI_PERSON_SEPARATORS)
    versioned_label = bool(re.search(r"\d", name))
    issue = bool(generic_bucket or multi_person_label or versioned_label)
    return {
        "name": name,
        "normalized": normalized,
        "canonical": canonical,
        "generic_bucket": generic_bucket,
        "multi_person_label": multi_person_label,
        "versioned_label": versioned_label,
        "issue": issue,
    }


def _alias_member_payload(side: dict[str, Any], hygiene: Any = None) -> dict[str, Any]:
    label_hygiene = hygiene if isinstance(hygiene, dict) else label_hygiene_for_name(str(side.get("name") or ""))
    return {
        "cluster_id": _int_or_none(side.get("cluster_id")),
        "name": side.get("name"),
        "canonical": label_hygiene.get("canonical"),
        "face_count": int(side.get("face_count") or 0),
        "image_count": int(side.get("image_count") or 0),
        "video_count": int(side.get("video_count") or 0),
        "cover_url": side.get("cover_url"),
        "generic_bucket": bool(label_hygiene.get("generic_bucket")),
        "multi_person_label": bool(label_hygiene.get("multi_person_label")),
        "versioned_label": bool(label_hygiene.get("versioned_label")),
    }


def _int_or_none(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _canonical_person_label(value: str) -> str:
    text = _normalize_name(value)
    for token in _normalized_context_tokens():
        if token:
            text = text.replace(token, "")
    return re.sub(r"\d+$", "", text)


def _normalized_context_tokens() -> tuple[str, ...]:
    return tuple(_normalize_name(token) for token in _CONTEXT_LABEL_TOKENS)


def _normalized_generic_labels() -> set[str]:
    return {_normalize_name(label) for label in _GENERIC_LABELS}


def _shared_sample_filenames(left: dict[str, Any], right: dict[str, Any]) -> list[str]:
    left_names = _sample_filenames(left)
    right_names = _sample_filenames(right)
    shared = sorted(set(left_names).intersection(right_names))
    return shared


def _sample_filenames(side: dict[str, Any]) -> list[str]:
    values: list[str] = []
    samples = side.get("samples") if isinstance(side.get("samples"), list) else []
    for sample in samples:
        if not isinstance(sample, dict):
            continue
        filename = str(sample.get("filename") or "").strip().lower()
        if filename:
            values.append(filename)
    return values


def _name_similarity(left: str, right: str) -> float:
    left_norm = _normalize_name(left)
    right_norm = _normalize_name(right)
    if not left_norm or not right_norm:
        return 0.0
    if left_norm == right_norm:
        return 1.0
    return SequenceMatcher(None, left_norm, right_norm).ratio()


def _normalize_name(value: str) -> str:
    text = unicodedata.normalize("NFKC", value).strip().lower()
    return re.sub(r"[\s_\-()（）【】\[\].·]+", "", text)


def _float_or_none(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
