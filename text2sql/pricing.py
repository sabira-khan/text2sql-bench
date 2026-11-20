PER_MILLION = {
    "anthropic/claude-haiku-5-5": (0.10, 0.50),
    "anthropic/claude-sonnet-5-5": (3.00, 15.00),
}


def usage_cost(model: str, usage: dict | None) -> float:
    if model not in PER_MILLION or not usage:
        return 0.0
    input_price, output_price = PER_MILLION[model]
    prompt = usage.get("prompt_tokens") or usage.get("input_tokens") or 0
    completion = usage.get("completion_tokens") or usage.get("output_tokens") or 0
    return (prompt * input_price + completion * output_price) / 1_000_000
