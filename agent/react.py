"""OpenAI-compatible tool-call ReAct loop with deterministic offline routing."""

from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any, Mapping

from tools.profile import EPILEPSY_TOOL_NAMES, build_epilepsy_registry
from tools.registry import FunctionRegistry

from .context import EEGSessionContext


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _get(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, Mapping):
        return value.get(name, default)
    return getattr(value, name, default)


def _json_text(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str, separators=(",", ":"))


@dataclass(frozen=True)
class TurnResult:
    response: str
    mode: str
    tool_steps: tuple[Mapping[str, Any], ...]
    evidence_ids: tuple[str, ...]
    fallback_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def llm_settings(config: Mapping[str, Any]) -> dict[str, Any]:
    llm = dict(config.get("llm") or {})
    api_key_env = str(llm.get("api_key_env") or "OPENAI_API_KEY")
    api_key = os.environ.get(api_key_env) or llm.get("api_key")
    base_url = llm.get("base_url") or os.environ.get("OPENAI_BASE_URL") or None
    model = llm.get("model") or os.environ.get("OPENAI_MODEL") or "gpt-4o-mini"
    return {
        "provider": llm.get("provider") or "openai_compatible",
        "api_key": api_key,
        "api_key_env": api_key_env,
        "base_url": base_url,
        "model": model,
        "max_tool_steps": int(llm.get("max_tool_steps") or 6),
        "temperature": float(llm.get("temperature") or 0.1),
    }


def build_system_prompt(context: EEGSessionContext) -> str:
    record = context.record.public_metadata() if context.record else None
    return (
        "你是 EpilepsyAgent 的研究用途 EEG 工具规划器。"
        "你只能使用当前 epilepsy profile 中显式提供的四个工具。"
        "发作预测只可复述 predictSeizure checkpoint 的实际输出，不得根据文件名、用户文字"
        "或常识生成概率。病灶定位、发作分类和 ESS 目前是 interface-only placeholder；"
        "它们返回 not_implemented 时必须明确说没有产生结果，绝不能补全位置、类型或分数。"
        "所有输出均 non-diagnostic，不可代替临床判读。若用户描述正在发作、持续意识障碍"
        "或其他紧急情况，应建议立即联系当地急救服务和医疗专业人员。"
        "引用具体模型结论、概率、窗口或工具可用性时，在同一句引用工具返回的 evidence_id。"
        "工具不可用时准确说明 failure_reason。用简洁中文回答。"
        f"当前注册记录元数据：{_json_text(record)}"
    )


def _assistant_message(message: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "role": "assistant",
        "content": _get(message, "content", "") or "",
    }
    tool_calls = _get(message, "tool_calls", None) or []
    if tool_calls:
        payload["tool_calls"] = []
        for call in tool_calls:
            function = _get(call, "function", {})
            payload["tool_calls"].append(
                {
                    "id": str(_get(call, "id", "tool_call")),
                    "type": "function",
                    "function": {
                        "name": str(_get(function, "name", "")),
                        "arguments": _get(function, "arguments", "{}") or "{}",
                    },
                }
            )
    return payload


def _tool_call_parts(call: Any) -> tuple[str, str, dict[str, Any]]:
    function = _get(call, "function", {})
    name = str(_get(function, "name", ""))
    raw_arguments = _get(function, "arguments", "{}") or "{}"
    if isinstance(raw_arguments, Mapping):
        arguments = dict(raw_arguments)
    else:
        try:
            parsed = json.loads(raw_arguments)
            arguments = dict(parsed) if isinstance(parsed, Mapping) else {}
        except (TypeError, json.JSONDecodeError):
            arguments = {}
    return str(_get(call, "id", f"call_{name}")), name, arguments


def _without_evidence_ids(text: str) -> str:
    return re.sub(r"\[E_[A-Z0-9_]+\]", "", text, flags=re.I)


def verify_grounded_response(
    response: str, tool_steps: list[Mapping[str, Any]]
) -> dict[str, Any]:
    """Apply a deliberately conservative contract to LLM-authored results."""

    reasons: list[str] = []
    cited_ids = set(re.findall(r"\[(E_[A-Z0-9_]+)\]", response, flags=re.I))
    current_ids = {
        str((step.get("result") or {}).get("evidence_id"))
        for step in tool_steps
        if (step.get("result") or {}).get("evidence_id")
    }
    unknown_ids = cited_ids.difference(current_ids)
    if unknown_ids:
        reasons.append("unknown_evidence_ids:" + ",".join(sorted(unknown_ids)))

    plain = _without_evidence_ids(response)
    lowered = plain.lower()
    unavailable_markers = (
        "not_implemented",
        "unavailable",
        "未实现",
        "尚未",
        "未连接",
        "没有产生",
        "无法",
        "不可用",
        "接口",
        "占位",
    )
    successful_tools = {
        str(step.get("action"))
        for step in tool_steps
        if (step.get("result") or {}).get("status") == "ok"
        and (step.get("result") or {}).get("available")
    }
    affirmative_localization = re.search(
        r"(?:病灶|致痫区).{0,8}(?:位于|定位为|提示在)|"
        r"(?:左|右|双侧).{0,3}(?:颞|额|顶|枕|中央).{0,5}(?:病灶|致痫)",
        plain,
    )
    affirmative_type = re.search(
        r"(?:发作类型|分类结果|seizure type).{0,8}(?:是|为|:|：)"
        r"(?!\s*(?:未知|不可用|尚未|未实现))",
        lowered,
    )
    affirmative_severity = re.search(
        r"(?:ess|严重度|严重程度|severity).{0,10}(?:为|是|:|：|评分|分数)"
        r".{0,8}(?:\d|轻|中|重|mild|moderate|severe)",
        lowered,
    )
    if affirmative_localization and "localizeEpileptogenicZone" not in successful_tools:
        reasons.append("localization_claim_without_evidence")
    if affirmative_type and "classifySeizureType" not in successful_tools:
        reasons.append("seizure_type_claim_without_evidence")
    if affirmative_severity and "estimateSeizureSeverity" not in successful_tools:
        reasons.append("severity_claim_without_evidence")
    for step in tool_steps:
        name = str(step.get("action") or "")
        result = dict(step.get("result") or {})
        evidence_id = result.get("evidence_id")
        status = result.get("status")
        if evidence_id and str(evidence_id) not in cited_ids:
            reasons.append(f"missing_evidence_citation:{name}")

        if status == "not_implemented":
            if not any(marker in lowered for marker in unavailable_markers):
                reasons.append(f"placeholder_not_disclosed:{name}")
            if name == "localizeEpileptogenicZone" and affirmative_localization:
                reasons.append("invented_localization")
            elif name == "classifySeizureType" and affirmative_type:
                reasons.append("invented_seizure_type")
            elif name == "estimateSeizureSeverity" and affirmative_severity:
                reasons.append("invented_severity")
            continue

        if name != "predictSeizure":
            continue
        if status != "ok" or not result.get("available"):
            if not any(marker in lowered for marker in unavailable_markers):
                reasons.append("prediction_unavailability_not_disclosed")
            if re.search(r"(?:概率|probability).{0,12}\d", lowered):
                reasons.append("probability_claim_without_prediction")
            continue

        prediction = dict(result.get("prediction") or {})
        label = str(prediction.get("label") or "").lower()
        expected_terms = {
            "preictal": ("preictal", "发作前期", "发作前"),
            "interictal": ("interictal", "发作间期"),
        }.get(label, (label,))
        opposite_terms = {
            "preictal": ("interictal", "发作间期"),
            "interictal": ("preictal", "发作前期"),
        }.get(label, ())
        if label and not any(term and term in lowered for term in expected_terms):
            reasons.append("prediction_label_missing")
        if opposite_terms and any(term in lowered for term in opposite_terms):
            reasons.append("prediction_label_mismatch")

        probability = prediction.get("probability")
        probability_matches = re.findall(
            r"(?:概率|probability)[^\d]{0,12}(\d+(?:\.\d+)?)\s*(%)?",
            lowered,
        )
        for raw_value, percent_sign in probability_matches:
            value = float(raw_value)
            if percent_sign or value > 1.0:
                value /= 100.0
            if probability is None or abs(value - float(probability)) > 5e-4:
                reasons.append("prediction_probability_mismatch")
                break

        expected_numbers = {
            round(float(value), 6)
            for value in (
                prediction.get("probability"),
                prediction.get("decision_threshold"),
                (result.get("requested_window") or {}).get("start_seconds"),
                (result.get("requested_window") or {}).get("end_seconds"),
                (result.get("requested_window") or {}).get("duration_seconds"),
            )
            if isinstance(value, (int, float))
        }
        for raw_value, unit in re.findall(
            r"(\d+(?:\.\d+)?)\s*(%|秒|s\b|阈值|threshold)", lowered
        ):
            value = float(raw_value)
            if unit == "%":
                value /= 100.0
            if not any(abs(value - expected) <= 5e-4 for expected in expected_numbers):
                reasons.append("prediction_numeric_claim_mismatch")
                break

    if "predictSeizure" not in successful_tools and re.search(
        r"(?:preictal|interictal|发作前期|发作间期).{0,20}(?:概率|可能性|判断为|预测为)|"
        r"(?:预测为|判断为).{0,12}(?:preictal|interictal|发作前期|发作间期)|"
        r"(?:概率|probability).{0,12}\d",
        lowered,
    ):
        reasons.append("prediction_claim_without_evidence")

    return {
        "passed": not reasons,
        "reasons": reasons,
        "cited_evidence_ids": sorted(cited_ids),
        "current_evidence_ids": sorted(current_ids),
    }


class EpilepsyReActAgent:
    def __init__(
        self,
        context: EEGSessionContext,
        *,
        registry: FunctionRegistry | None = None,
        no_llm: bool = False,
        client: Any = None,
        max_steps: int | None = None,
    ) -> None:
        self.context = context
        self.registry = registry or build_epilepsy_registry()
        self.no_llm = bool(no_llm)
        self._client = client
        settings = llm_settings(context.config)
        self.max_steps = int(max_steps or settings["max_tool_steps"])

    def _client_or_none(self) -> Any:
        if self._client is not None:
            return self._client
        settings = llm_settings(self.context.config)
        if not settings["api_key"]:
            return None
        try:
            from openai import OpenAI
        except ImportError as exc:  # pragma: no cover - dependency is optional in offline mode
            raise RuntimeError("openai package is required for LLM mode") from exc
        self._client = OpenAI(
            api_key=settings["api_key"],
            base_url=settings["base_url"],
        )
        return self._client

    def run(self, user_text: str) -> TurnResult:
        text = str(user_text or "").strip()
        self.context.add_message("user", text)
        fallback_reason = None
        if self.no_llm:
            result = self._run_deterministic(text, reason="no_llm_requested")
        else:
            client = self._client_or_none()
            if client is None:
                result = self._run_deterministic(text, reason="llm_credentials_unavailable")
            else:
                try:
                    result = self._run_dynamic(text, client)
                except Exception as exc:
                    fallback_reason = f"llm_runtime_error: {exc}"
                    self.context.add_event("llm_fallback", reason=fallback_reason)
                    result = self._run_deterministic(text, reason=fallback_reason)
        if fallback_reason and result.fallback_reason is None:
            result = TurnResult(
                response=result.response,
                mode=result.mode,
                tool_steps=result.tool_steps,
                evidence_ids=result.evidence_ids,
                fallback_reason=fallback_reason,
            )
        self.context.add_message("assistant", result.response)
        self.context.add_interaction(
            {
                "timestamp": _utc_now(),
                "user": text,
                **result.to_dict(),
            }
        )
        return result

    def _run_dynamic(self, user_text: str, client: Any) -> TurnResult:
        settings = llm_settings(self.context.config)
        messages = [
            {"role": "system", "content": build_system_prompt(self.context)},
            *self.context.messages[-9:],
        ]
        tool_steps: list[dict[str, Any]] = []
        final_content = ""

        for _ in range(self.max_steps):
            response = client.chat.completions.create(
                model=settings["model"],
                messages=messages,
                tools=self.registry.export_openai_tools(profile="epilepsy"),
                tool_choice="auto",
                temperature=settings["temperature"],
            )
            choices = _get(response, "choices", None) or []
            if not choices:
                raise RuntimeError("LLM returned no choices")
            message = _get(choices[0], "message")
            messages.append(_assistant_message(message))
            tool_calls = _get(message, "tool_calls", None) or []
            if not tool_calls:
                final_content = str(_get(message, "content", "") or "").strip()
                break

            for call in tool_calls:
                call_id, name, arguments = _tool_call_parts(call)
                step: dict[str, Any] = {
                    "thought": str(_get(message, "content", "") or "LLM selected a tool."),
                    "action": name,
                    "action_input": arguments,
                }
                try:
                    tool_result = self.registry.execute(name, self.context, arguments)
                except Exception as exc:
                    tool_result = {
                        "tool": name,
                        "status": "error",
                        "available": False,
                        "non_diagnostic": True,
                        "failure_reason": {
                            "code": "tool_call_error",
                            "message": str(exc),
                        },
                    }
                    step["error"] = str(exc)
                    self.context.add_event("tool_call_error", tool=name, error=str(exc))
                step["result"] = tool_result
                tool_steps.append(step)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call_id,
                        "name": name,
                        "content": _json_text(tool_result),
                    }
                )

        evidence_ids = tuple(
            str(step["result"]["evidence_id"])
            for step in tool_steps
            if (step.get("result") or {}).get("evidence_id")
        )
        if not final_content:
            final_content = self._summarize_steps(tool_steps)
        verification = verify_grounded_response(final_content, tool_steps)
        fallback_reason = None
        if not verification["passed"]:
            fallback_reason = "response_contract_failed"
            final_content = self._summarize_steps(tool_steps)
        self.context.add_event(
            "response_verification",
            verification=verification,
            fallback_used=bool(fallback_reason),
        )
        return TurnResult(
            response=final_content,
            mode="llm_react",
            tool_steps=tuple(tool_steps),
            evidence_ids=evidence_ids,
            fallback_reason=fallback_reason,
        )

    def _run_deterministic(self, user_text: str, *, reason: str) -> TurnResult:
        names = self._route_tools(user_text)
        tool_steps = []
        for name in names:
            result = self.registry.execute(name, self.context, {})
            tool_steps.append(
                {
                    "thought": "Deterministic intent routing selected this epilepsy tool.",
                    "action": name,
                    "action_input": {},
                    "result": result,
                }
            )
        evidence_ids = tuple(
            str(step["result"]["evidence_id"])
            for step in tool_steps
            if step["result"].get("evidence_id")
        )
        return TurnResult(
            response=self._summarize_steps(tool_steps),
            mode="deterministic_fallback",
            tool_steps=tuple(tool_steps),
            evidence_ids=evidence_ids,
            fallback_reason=reason,
        )

    @staticmethod
    def _route_tools(user_text: str) -> list[str]:
        text = user_text.lower()
        if any(token in text for token in ("全部", "四个", "所有工具", "all tools")):
            return list(EPILEPSY_TOOL_NAMES)
        selected: list[str] = []
        routes = (
            (
                "localizeEpileptogenicZone",
                ("病灶", "定位", "致痫区", "localiz", "epileptogenic", "focus"),
            ),
            (
                "classifySeizureType",
                ("发作分类", "发作类型", "分类", "seizure type", "classif"),
            ),
            (
                "estimateSeizureSeverity",
                ("严重度", "严重程度", "ess", "severity"),
            ),
            (
                "predictSeizure",
                ("发作预测", "预测", "预警", "preictal", "predict", "warning"),
            ),
        )
        for name, keywords in routes:
            if any(keyword in text for keyword in keywords):
                selected.append(name)
        return selected or ["predictSeizure"]

    @staticmethod
    def _summarize_steps(tool_steps: list[Mapping[str, Any]]) -> str:
        if not tool_steps:
            return "本轮没有调用 EEG 工具。所有功能均为研究用途，不能替代临床判断。"
        lines = []
        for step in tool_steps:
            result = dict(step.get("result") or {})
            name = str(step.get("action") or result.get("tool") or "tool")
            evidence_id = result.get("evidence_id")
            citation = f" [{evidence_id}]" if evidence_id else ""
            if result.get("status") == "ok" and name == "predictSeizure":
                prediction = result.get("prediction") or {}
                probability = prediction.get("probability")
                label = prediction.get("label") or "unknown"
                if isinstance(probability, (int, float)):
                    lines.append(
                        f"发作预测研究输出：{label}，preictal 概率 {probability:.4f}.{citation}"
                    )
                else:
                    lines.append(f"发作预测研究输出：{label}.{citation}")
                continue
            reason = result.get("failure_reason") or {}
            code = reason.get("code") or result.get("status") or "unavailable"
            message = reason.get("message") or "No result was generated."
            lines.append(f"{name}：{code}，{message}{citation}")
        lines.append("以上仅供研究使用，不构成诊断或治疗建议。")
        return "\n".join(lines)
