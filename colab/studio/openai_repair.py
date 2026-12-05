"""Ask GPT-6.2 Sol to choose among locally verified mesh repair operations."""

from __future__ import annotations

import http.client
import json
from dataclasses import dataclass

MODEL = "gpt-6.2-sol"
METRICS = (
    "triangles", "degenerate_triangles", "duplicate_triangles", "boundary_edges",
    "nonmanifold_edges", "repairable_holes", "supported_primitives", "skipped_primitives",
)
INSTRUCTIONS = (
    "You are advising a conservative GLB mesh repair tool. The user message contains only "
    "aggregate counts from deterministic mesh analysis and the operations supported for "
    "this mesh. Select only useful operations from that list. clean_triangles removes "
    "duplicate and degenerate triangles. close_small_holes fills only locally verified "
    "small closed boundary loops. Ordinary boundary_edges alone do not establish a hole. "
    "If both operations are warranted, select clean_triangles before close_small_holes. "
    "Prefer leaving ambiguous surface defects alone. You cannot see the mesh or its "
    "appearance. Provide a short Traditional Chinese (Taiwan) diagnosis without claiming "
    "the plan has already been applied. Return an empty operations list if no supported "
    "repair is warranted."
)
MAX_RESPONSE_BYTES = 96 * 1024


class OpenAIRepairError(RuntimeError):
    """An OpenAI error that is safe to show in the workbench."""


@dataclass(frozen=True)
class RepairAdvice:
    operations: tuple[str, ...]
    summary: str
    model: str
    usage: dict[str, int]


def request_plan(api_key: str, report: dict, operations: tuple[str, ...]) -> RepairAdvice:
    # Send aggregate counters only. Mesh data, file names and textures stay in the runtime.
    counts = {key: report[key] for key in METRICS if type(report.get(key)) is int}
    schema = {
        "type": "object",
        "properties": {
            "operations": {"type": "array", "items": {"type": "string", "enum": list(operations)}},
            "summary": {"type": "string"},
        },
        "required": ["operations", "summary"],
        "additionalProperties": False,
    }
    payload = {
        "model": MODEL,
        "store": False,
        "reasoning": {"effort": "low"},
        "max_output_tokens": 1024,
        "input": [
            {"role": "developer", "content": INSTRUCTIONS},
            {"role": "user", "content": json.dumps({"metrics": counts, "allowed_operations": operations})},
        ],
        "text": {"format": {"type": "json_schema", "name": "mesh_repair_plan", "strict": True, "schema": schema}},
    }
    connection = http.client.HTTPSConnection("api.openai.com", timeout=40)
    try:
        connection.request(
            "POST", "/v1/responses", body=json.dumps(payload).encode("utf-8"),
            headers={"Authorization": "Bearer " + api_key, "Content-Type": "application/json"},
        )
        response = connection.getresponse()
        if not 200 <= response.status < 300:
            messages = {
                400: "OpenAI 沒有接受 GPT‑6.2 Sol 的診斷請求。",
                401: "OpenAI 金鑰無效，請檢查 Colab Secrets。",
                403: "這個 OpenAI 專案沒有使用 GPT‑6.2 Sol 的權限。",
                404: "這個 OpenAI 專案目前找不到 GPT‑6.2 Sol。",
                429: "OpenAI 用量或速率已達限制。",
            }
            raise OpenAIRepairError(messages.get(response.status, "OpenAI 服務暫時無法回應。"))
        raw = response.read(MAX_RESPONSE_BYTES + 1)
        if len(raw) > MAX_RESPONSE_BYTES:
            raise OpenAIRepairError("OpenAI 的診斷回傳超過預期大小。")
    except (OSError, http.client.HTTPException, ValueError):
        raise OpenAIRepairError("無法在時限內完成 OpenAI 連線。") from None
    finally:
        connection.close()
    return parse_advice(raw, operations)


def parse_advice(raw: bytes, allowed: tuple[str, ...]) -> RepairAdvice:
    try:
        response = json.loads(raw)
        if response["status"] != "completed":
            raise OpenAIRepairError("OpenAI 沒有完成診斷。")
        messages = [
            content["text"]
            for item in response["output"]
            if item.get("type") == "message"
            for content in item["content"]
            if content.get("type") == "output_text"
        ]
        if len(messages) != 1:
            raise OpenAIRepairError("OpenAI 沒有提供可執行的修復方案。")
        plan = json.loads(messages[0])
        selected = plan.get("operations")
        summary = plan.get("summary")
        if (
            not isinstance(selected, list) or len(selected) > len(allowed)
            or any(not isinstance(item, str) or item not in allowed for item in selected)
            or len(set(selected)) != len(selected) or not isinstance(summary, str)
        ):
            raise OpenAIRepairError("OpenAI 提出的操作未通過工作臺驗證。")
        model = response["model"]
        if not isinstance(model, str) or not (model == MODEL or model.startswith(MODEL + "-")):
            raise OpenAIRepairError("OpenAI 回傳的模型與工作臺設定不符。")
        detail = response.get("usage")
        usage = {
            key: detail[key] for key in ("input_tokens", "output_tokens", "total_tokens")
            if isinstance(detail, dict) and type(detail.get(key)) is int
        }
        return RepairAdvice(tuple(selected), " ".join(summary.split())[:240], model, usage)
    except (KeyError, TypeError, AttributeError, ValueError):
        raise OpenAIRepairError("OpenAI 的診斷格式無法讀取。") from None
