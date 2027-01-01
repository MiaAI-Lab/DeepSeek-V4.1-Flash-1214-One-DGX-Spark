"""Read per-request prompt counters, keeping a missing cache count distinct from zero."""


def prompt_counts(usage, tensorfold=None) -> tuple[int, int | None]:
    prompt = usage.get("prompt_tokens") if isinstance(usage, dict) else None
    if type(prompt) is not int or prompt <= 0:
        raise ValueError("invalid prompt_tokens (expected a positive integer)")
    details = usage.get("prompt_tokens_details")
    if details is not None and not isinstance(details, dict):
        raise ValueError("invalid prompt_tokens_details")
    cached = (details or {}).get("cached_tokens")
    if cached is None and isinstance(tensorfold, dict):
        # Substring matching also finds uncached work, byte counts and lifetime totals.
        cached = tensorfold.get("cached_tokens")
        if cached is None:
            cached = tensorfold.get("cached")
    if cached is not None and (type(cached) is not int or not 0 <= cached <= prompt):
        raise ValueError("invalid cached_tokens (expected an integer between 0 and prompt_tokens)")
    return prompt, cached
