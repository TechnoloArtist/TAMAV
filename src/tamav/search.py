"""Optional measured two-level search; no reference text or default-graph changes."""
import math
import re


def spoken_units(text):
    cjk = re.findall(r'[\u3400-\u9fff]', text)
    return len(cjk) + len(re.findall(r"[A-Za-z0-9]+(?:['-][A-Za-z0-9]+)*", text))


def feedback(source, baseline, observation):
    """Keep source facts separate from measured realization costs."""
    payload = dict(source_to_translate=source, previous_candidate=baseline["text"],
                   previous_review=baseline.get("review", {}))
    if observation and observation.get("status") == "measured":
        seconds, target = observation["seconds"], observation["target_seconds"]
        if not all(type(x) in (int, float) and math.isfinite(x) and x > 0 for x in (seconds, target)):
            raise ValueError("Finite observed duration and unchanged source slot required")
        units = spoken_units(baseline["text"])
        payload["measured_realization"] = dict(native_seconds=seconds, target_seconds=target,
            previous_words=units, advisory_words=max(1, math.floor(units * target / seconds)),
            waveform_sha256=observation["sha256"], ASR=observation["ASR"],
            duration_issue="overlong" if seconds > target else "underfilled",
            content_pass=observation["content_pass"])
        payload["redesign_instruction"] = (
            "Use measured cost as advisory only. If overlong, share predicates or use concise "
            "syntax; if underfilled, prefer a complete natural construction. Preserve all "
            "propositions, actors, modality and tone. No padding or repetition. Do not copy ASR "
            "errors as source facts. A complete translation may be infeasible; never omit to fit.")
    else:
        payload["redesign_instruction"] = (
            "Repair only the current-source semantic evidence in previous_review. Do not "
            "copy the judge rationale into the translation. Return distinct faithful options.")
    return payload


def select(rows):
    """Same observed selector for flat and tree, never COMET/reference reranking."""
    eligible = [r for r in rows if r.get("review", {}).get("verdict") == "pass"
                and r.get("observation", {}).get("status") == "measured"]
    if not eligible:
        return None
    for row in eligible:
        obs = row["observation"]
        if not all(type(obs.get(k)) in (int, float) and math.isfinite(obs[k]) for k in
                   ("seconds", "target_seconds", "NMOS", "WER", "cumulative_rate")):
            raise ValueError("Missing finite measurements")
        if obs["cumulative_rate"] > 1.20 or obs["seconds"] <= 0 or obs["target_seconds"] <= 0:
            raise ValueError("Invalid rate or source clock")
    def key(row):
        obs = row["observation"]
        return (not obs["feasible"], not obs["content_pass"],
                abs(math.log(obs["seconds"] / obs["target_seconds"])),
                obs["WER"], -obs["NMOS"], row["id"])
    return min(eligible, key=key)
