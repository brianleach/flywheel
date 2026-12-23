"""The jobs page as HTML. Every value goes through `esc`."""

from datetime import datetime
from html import escape

from flywheel.registry import BASE
from flywheel.ui.snapshot import Past, Result, Running, View

STAGES = {
    "collect": "Collecting data",
    "label": "Labeling",
    "train": "Training",
    "gate": "Testing against the champion",
    "serve": "Serving",
}
DECISIONS = {
    "waiting": "Waiting for approval",
    "approved": "Approved",
    "declined": "Declined",
    "rejected": "Rejected by the gate",
    "outdated": "Passed against an earlier champion; it needs a new gate",
}
PAST_SHOWN = 8
RESULTS_SHOWN = 4


def esc(value) -> str:
    return escape(str(value))


def clock(ts: float) -> str:
    d = datetime.fromtimestamp(ts)
    return f'<time datetime="{d.isoformat(timespec="seconds")}">{d:%b} {d.day}, {d:%H:%M}</time>'


def duration(seconds: float) -> str:
    seconds = max(0, round(seconds))
    if seconds < 1:
        return "under 1 s"
    if seconds < 60:
        return f"{seconds} s"
    minutes = seconds // 60
    if minutes < 60:
        return f"{minutes} min"
    hours, minutes = divmod(minutes, 60)
    if hours < 48:
        return f"{hours} h {minutes} min"
    return f"{hours // 24} days {hours % 24} h"


def ref(name: str) -> str:
    return "the untuned base model" if name == BASE else f"<code>{esc(name)}</code>"


def facts(pairs: list[tuple[str, str]]) -> str:
    rows = "".join(f"<div><dt>{k}</dt><dd>{v}</dd></div>" for k, v in pairs)
    return f'<dl class="facts">{rows}</dl>'


def running(r: Running, now: float, key: str) -> str:
    stage = esc(STAGES.get(r.stage, r.stage))
    if r.state == "stopped":
        return (
            f'<div class="job bad"><h4>{stage}: stopped without finishing</h4>'
            f"<p>It started {clock(r.started)} and its process is gone.</p></div>"
        )
    pairs = [("Started", clock(r.started)), ("Running for", duration(now - r.started))]
    title, bar = stage, ""
    if r.state == "unknown":
        title = f"{stage}: recorded as running, but this machine cannot confirm it"
        pairs = pairs[:1]
    if r.run:
        pairs.insert(0, ("Model" if r.stage == "serve" else "Run", ref(r.run)))
    if r.stage == "train":
        bar, more = progress(r, now, key)
        pairs += more
    elif r.stage != "serve":
        pairs.append(("Steps", "this stage does not record any"))
    return f'<div class="job"><h4>{title}</h4>{bar}{facts(pairs)}</div>'


def progress(r: Running, now: float, key: str) -> tuple[str, list[tuple[str, str]]]:
    p = r.progress
    if p is None:
        return "", [("Progress", "preparing the data")]
    if p.step is None:
        total = f" of {p.total}" if p.total else ""
        return "", [("Progress", f"loading the model, no step{total} finished yet")]
    if p.stalled:
        left = "no estimate, progress has stopped"
    elif p.total and p.step >= p.total:
        left = "all steps done, final checks running"
    else:
        left = "estimating" if p.left is None else f"about {duration(p.left)}"
    ago = f"{duration(now - p.written)} ago"
    more = [("Time left", left), ("Last progress", ago)]
    if not p.total:
        return "", [("Step", str(p.step)), *more]
    percent = min(100, p.step * 100 // p.total)
    return (
        f'<p class="step" id="{key}-step"><strong>{percent}%</strong> '
        f"step {p.step} of {p.total}</p>"
        f'<progress aria-labelledby="{key}-step" max="{p.total}" value="{min(p.step, p.total)}">'
        f"{percent}%</progress>",
        more,
    )


def now_part(v: View, now: float, key: str) -> str:
    jobs = "".join(running(r, now, f"{key}-{i}") for i, r in enumerate(v.running))
    if v.in_cycle and all(r.stage == "serve" or r.state == "stopped" for r in v.running):
        jobs += (
            "<p>A run that includes this model is under way, "
            "but no stage is active for this model right now.</p>"
        )
    return jobs or "<p>Nothing is running.</p>"


def next_part(v: View) -> str:
    items = "".join(f"<li>{clock(t.next)} <code>{esc(t.name)}</code></li>" for t in v.timers)
    return f"<ul>{items}</ul>"


def split(items: list[str], shown: int, label: str, key: str, wrap) -> str:
    """The first few, and the rest behind a disclosure."""
    out = wrap(items[:shown])
    if rest := items[shown:]:
        summary = f'<summary id="{key}-open">{len(rest)} {label}</summary>'
        out += f'<details id="{key}">{summary}{wrap(rest)}</details>'
    return out


def past_part(v: View, key: str) -> str:
    if not v.past:
        return "<p>No finished runs yet.</p>"

    def row(p: Past) -> str:
        took = "unknown" if p.ended is None else duration(p.ended - p.started)
        return (
            f"<tr><td>{esc(p.stage.capitalize())}</td><td>{clock(p.started)}</td>"
            f"<td>{took}</td><td{'' if p.ok else ' class=bad'}>{esc(p.result)}</td></tr>"
        )

    def table(rows: list[str]) -> str:
        return (
            '<table><thead><tr><th scope="col">Stage</th><th scope="col">Started</th>'
            '<th scope="col">Took</th><th scope="col">Result</th></tr></thead>'
            f"<tbody>{''.join(rows)}</tbody></table>"
        )

    return split([row(p) for p in v.past], PAST_SHOWN, "earlier", f"{key}-more", table)


def number(value: float | None) -> str:
    return "unknown" if value is None else f"{value:.3f}"


def between(interval) -> str:
    return f"95% interval {interval[0]:+.3f} to {interval[1]:+.3f}"


def result(r: Result) -> str:
    difference = "unknown" if r.delta is None else f"{r.delta:+.3f}"
    difference += f" ({between(r.interval)})" if r.interval else " (no interval recorded)"
    pairs = [
        ("Candidate", number(r.candidate_score)),
        ("Champion", f"{number(r.champion_score)}, {ref(r.champion)}"),
        ("Difference", difference),
    ]
    if r.margin is not None:
        pairs.append(("To pass", f"the interval must start at {r.margin:+.3f} or higher"))
    if r.metric:
        pairs.append(("Scored by", esc(r.metric)))
    if r.traffic:
        pairs.append(
            (
                "On real use",
                f"preferred {r.traffic['preferred']:.0%} of the time on {r.traffic['rows']} "
                f"prompts (difference, {between(r.traffic['interval'])})",
            )
        )
    command = ""
    if r.command:
        command = (
            "<p>Read the side-by-side report first. To approve, copy this into a terminal:</p>"
            f'<pre id="approve-{esc(r.run)}" tabindex="0" aria-label="Approve command">'
            f"<code>{esc(r.command)}</code></pre>"
        )
    return (
        f'<li class="result {r.state}"><h4>{ref(r.run)}</h4>'
        f'<p><span class="mark">{DECISIONS[r.state]}</span> {clock(r.when)}</p>'
        f"{facts(pairs)}{command}</li>"
    )


def results_part(v: View, key: str) -> str:
    since = f", since {clock(v.champion_since)}" if v.champion_since else ""
    out = f"<p>Champion: {ref(v.champion)}{since}</p>"
    if not v.results:
        return out + "<p>No candidate has been tested yet.</p>"

    def items(rows: list[str]) -> str:
        return f'<ul class="results">{"".join(rows)}</ul>'

    return out + split(
        [result(r) for r in v.results], RESULTS_SHOWN, "earlier", f"{key}-more", items
    )


def use_part(v: View) -> str:
    if v.prompts is None:
        out = "<p>Requests are not logged on this machine.</p>"
    else:
        noun = "prompt" if v.prompts == 1 else "prompts"
        out = f"<p><strong>{v.prompts}</strong> different {noun} logged, test probes left out.</p>"
    if v.held_out:
        rows, needed = v.held_out
        state = (
            "enough to test on"
            if rows >= needed
            else "too few, so the gate skips this test for now"
        )
        out += (
            f"<p>Held out for testing on real use: <strong>{rows}</strong> of the "
            f"{needed} needed ({state}).</p>"
        )
    return out


def model(v: View, now: float, key: str) -> str:
    try:
        return article(v, now, key)
    except (LookupError, TypeError, ValueError) as e:
        # A hand-edited or damaged registry row; the other models still show.
        problem = f"This model cannot be shown ({type(e).__name__})."
        return article(View(v.name, problem), now, key)


def article(v: View, now: float, key: str) -> str:
    problem = f'<p class="problem">{esc(v.problem)}</p>' if v.problem else ""
    parts = f'<div id="{key}-problem" data-part>{problem}</div>'
    if v.champion is not None:
        sections = [
            ("now", "Running now", now_part(v, now, f"{key}-now")),
            ("next", "Up next", next_part(v) if v.timers else None),
            ("results", "Results", results_part(v, f"{key}-results")),
            ("past", "Past runs", past_part(v, f"{key}-past")),
            ("use", "Real use", use_part(v)),
        ]
        for part, title, body in sections:
            if body is not None:
                parts += f'<section id="{key}-{part}" data-part><h3>{title}</h3>{body}</section>'
    return f'<article id="{key}" aria-labelledby="{key}-name">' + (
        f'<h2 id="{key}-name">{esc(v.name)}</h2>{parts}</article>'
    )


def render(views: list[View], now: float) -> str:
    waiting = [
        f'<li><a href="#m{i}-results">{esc(v.name)}</a></li>'
        for i, v in enumerate(views)
        if any(r.state == "waiting" for r in v.results)
    ]
    note = f"<p>Waiting for approval:</p><ul>{''.join(waiting)}</ul>" if waiting else ""
    body = "".join(model(v, now, f"m{i}") for i, v in enumerate(views))
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        '<title>flywheel jobs</title><link rel="stylesheet" href="/page.css">'
        '<script src="/page.js" defer></script></head><body><header><h1>flywheel jobs</h1>'
        f'<p id="updated" data-part>Updated {datetime.fromtimestamp(now):%H:%M:%S}. '
        "This page only reads.</p>"
        '<p id="lost" role="status"></p>'
        f'<div id="waiting" data-part>{note}</div></header><main>{body}</main></body></html>'
    )
