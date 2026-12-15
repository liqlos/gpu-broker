from fastapi import HTTPException


LEVEL_SHARES = {"low": 0.125, "medium": 0.375, "xhigh": 0.75}
LEVELS = ("off", "low", "medium", "high", "xhigh", "max")


def default_output_tokens(configured, lease_context):
    return min(int(configured), max(256, int(lease_context) // 4))


def normalize_reasoning_level(value, default="xhigh"):
    level = default if value is None else value
    if not isinstance(level, str) or level not in LEVELS:
        raise HTTPException(422, {"code": "invalid_reasoning_level", "allowed": list(LEVELS)})
    return "xhigh" if level == "high" else level


def normalize_temperature(value):
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 2:
        raise HTTPException(422, {"code": "invalid_temperature", "allowed": {"min": 0, "max": 2}})
    return float(value)


LLAMACPP_EFFORT = {"off": "off", "low": "low", "medium": "high", "xhigh": "xhigh", "max": "xhigh"}


def apply_llamacpp_reasoning(body, level):
    level = normalize_reasoning_level(level)
    kwargs = body.get("chat_template_kwargs") or {}
    if not isinstance(kwargs, dict):
        raise HTTPException(422, {"code": "invalid_chat_template_kwargs"})
    effort = LLAMACPP_EFFORT[level]
    template_kwargs = dict(kwargs)
    if level == "off":
        template_kwargs.pop("reasoning_effort", None)
        template_kwargs["enable_thinking"] = False
        body.pop("reasoning_effort", None)
        body.setdefault("temperature", 0.7)
        body.setdefault("top_p", 0.8)
        body.setdefault("presence_penalty", 1.5)
    else:
        template_kwargs["reasoning_effort"] = effort
        template_kwargs.pop("enable_thinking", None)
        body["reasoning_effort"] = effort
    body["chat_template_kwargs"] = template_kwargs
    body.pop("thinking_token_budget", None)
    body.pop("reasoning_budget_tokens", None)
    return body


def apply_reasoning_level(body, level, api="chat/completions"):
    level = normalize_reasoning_level(level)
    if level == "max":
        level = "xhigh"
    output_tokens = int(body.get("max_completion_tokens", body.get("max_tokens", 1024)))
    upstream_effort = "none" if level == "off" else level
    if api == "responses":
        body["reasoning"] = {"effort": upstream_effort}
        return body
    else:
        kwargs = body.get("chat_template_kwargs") or {}
        if not isinstance(kwargs, dict):
            raise HTTPException(422, {"code": "invalid_chat_template_kwargs"})
        body["chat_template_kwargs"] = {**kwargs, "enable_thinking": level != "off"}
        body["reasoning_effort"] = upstream_effort
    if level == "off":
        body.pop("thinking_token_budget", None)
    else:
        body["thinking_token_budget"] = max(1, min(output_tokens - 1, int(output_tokens * LEVEL_SHARES[level])))
    return body
