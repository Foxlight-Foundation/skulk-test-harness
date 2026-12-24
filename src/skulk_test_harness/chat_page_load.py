"""Is the built-in chat page still usable while a very long reply arrives?

Skulk 2.5.1 redrew the whole reply for every piece of text, so the page froze
once a coding answer grew past a few thousand words. No test noticed, because
every test asked for a short reply. This one feeds the real page one fixed long
reply at a steady speed and types into the message box while it arrives.

The reply is scripted inside the browser rather than generated, so the result
depends on the page alone: any mounted chat model will do, however small, and
two builds can be compared on exactly the same text.
"""

from __future__ import annotations

import json
import statistics
import time
from collections.abc import Callable
from typing import Final

from playwright.sync_api import Page

from skulk_test_harness.models import ChatPageLoadEvidence

#: A coding reply of the size people really ask for (about 34,000 characters).
_REPLY_FUNCTIONS: Final = 110
#: Pieces per second, close to a fast local model.
_PIECES_PER_SECOND: Final = 120
#: Characters per piece: about two tokens, which keeps the run under a minute.
_PIECE_CHARACTERS: Final = 8

#: Largest share of the reply the page may spend unable to respond.
MAX_BLOCKED_SHARE: Final = 0.10
#: Slowest acceptable ordinary keystroke, in milliseconds.
MAX_TYPING_MEDIAN_MS: Final = 100.0

REPLY_END_MARKER: Final = "END OF CHAT PAGE CHECK"

_SCRIPTED_REPLY_JS: Final = """
(config) => {
  const realFetch = window.fetch;
  const load = { sent: false, finished: false, hadOutputLimit: null, tasks: [] };
  window.__chatPageLoad = load;
  new PerformanceObserver((list) => {
    for (const entry of list.getEntries()) load.tasks.push(entry.duration);
  }).observe({ type: 'longtask' });
  window.fetch = (input, init) => {
    const url = typeof input === 'string' ? input : input.url ?? String(input);
    if (!url.endsWith('/v1/chat/completions')) return realFetch(input, init);
    window.fetch = realFetch;
    load.sent = true;
    try { load.hadOutputLimit = 'max_tokens' in JSON.parse(init.body); } catch { /* reported as unknown */ }
    const encoder = new TextEncoder();
    const started = performance.now();
    let position = 0;
    const frame = (delta, finish) => encoder.encode('data: ' + JSON.stringify({
      id: 'chat-page-check', object: 'chat.completion.chunk', created: 0, model: config.model,
      choices: [{ index: 0, delta, finish_reason: finish }],
    }) + '\\n\\n');
    const body = new ReadableStream({
      async pull(controller) {
        await new Promise((resolve) => setTimeout(resolve, 1000 / config.piecesPerSecond));
        // Keep to the clock: a page that falls behind gets the backlog, as it
        // would from a real server.
        const due = Math.floor((performance.now() - started) / 1000 * config.piecesPerSecond) * config.pieceCharacters;
        do {
          controller.enqueue(frame({ content: config.reply.slice(position, position + config.pieceCharacters) }, null));
          position += config.pieceCharacters;
        } while (position < Math.min(due, config.reply.length));
        if (position >= config.reply.length) {
          controller.enqueue(frame({}, 'stop'));
          controller.enqueue(encoder.encode('data: [DONE]\\n\\n'));
          controller.close();
          load.finished = true;
        }
      },
    });
    return Promise.resolve(new Response(body, { status: 200, headers: { 'Content-Type': 'text/event-stream' } }));
  };
}
"""


def scripted_reply() -> str:
    """Return the fixed long reply: prose, one large code block and an ending."""

    functions = "\n\n".join(
        f"def add_book_{number}(connection, title, author, year={1900 + number}):\n"
        f'    """Store book {number} and return its row number."""\n'
        "    cursor = connection.execute(\n"
        '        "INSERT INTO books (title, author, year) VALUES (?, ?, ?)",\n'
        "        (title.strip(), author.strip(), year),\n"
        "    )\n"
        f"    return cursor.lastrowid + {number}"
        for number in range(1, _REPLY_FUNCTIONS + 1)
    )
    return (
        "Here is the **whole program**, followed by a short note.\n\n"
        f"```python\nimport sqlite3\n\n\n{functions}\n```\n\n"
        "| Command | What it does |\n| --- | --- |\n| `add` | Adds a book |\n\n"
        f"{REPLY_END_MARKER}"
    )


def judge_chat_page_load(
    *,
    model_id: str,
    duration_s: float,
    blocked_ms: float,
    longest_block_ms: float,
    typing_ms: list[float],
    reply_complete: bool,
    sent_output_limit: bool | None,
) -> ChatPageLoadEvidence:
    """Decide whether one measured reply left the page usable."""

    problems: list[str] = []
    blocked_share = blocked_ms / (duration_s * 1000) if duration_s > 0 else 1.0
    typing_median = statistics.median(typing_ms) if typing_ms else None
    if not reply_complete:
        problems.append("the end of the reply never appeared on the page")
    if sent_output_limit is not False:
        problems.append("the page sent an output limit with an ordinary message")
    if blocked_share > MAX_BLOCKED_SHARE:
        problems.append(
            f"the page was unresponsive for {blocked_share:.0%} of the reply "
            f"(limit {MAX_BLOCKED_SHARE:.0%})"
        )
    if typing_median is None:
        problems.append("nothing could be typed while the reply arrived")
    elif typing_median > MAX_TYPING_MEDIAN_MS:
        problems.append(
            f"a typical keystroke took {typing_median:.0f} ms "
            f"(limit {MAX_TYPING_MEDIAN_MS:.0f} ms)"
        )
    return ChatPageLoadEvidence(
        model_id=model_id,
        duration_s=round(duration_s, 1),
        blocked_share=round(blocked_share, 3),
        longest_block_ms=round(longest_block_ms),
        typing_median_ms=None if typing_median is None else round(typing_median),
        typing_worst_ms=round(max(typing_ms)) if typing_ms else None,
        reply_complete=reply_complete,
        sent_output_limit=sent_output_limit,
        passed=not problems,
        message="; ".join(problems) or None,
    )


def measure_chat_page_load(
    page: Page,
    *,
    model_id: str,
    check_abort: Callable[[], None],
    timeout_s: float = 300.0,
) -> ChatPageLoadEvidence:
    """Send one message on an open chat page and measure the scripted reply.

    ``page`` must already show the chat with a model selected. Only the next
    chat request is replaced; every other request reaches the real API.
    """

    page.evaluate(
        _SCRIPTED_REPLY_JS,
        {
            "model": model_id,
            "reply": scripted_reply(),
            "piecesPerSecond": _PIECES_PER_SECOND,
            "pieceCharacters": _PIECE_CHARACTERS,
        },
    )
    message_box = page.get_by_label("Chat message", exact=True)
    message_box.fill("Write the whole program. Do not shorten anything.")
    started = time.monotonic()
    page.get_by_role("button", name="Send message", exact=True).click()
    page.wait_for_function("window.__chatPageLoad.sent", timeout=30_000)
    busy = page.get_by_role("button", name="Cancel generation", exact=True)
    busy.wait_for(state="visible", timeout=30_000)
    typing_ms: list[float] = []
    while busy.count() > 0:
        check_abort()
        if time.monotonic() - started > timeout_s:
            break
        if message_box.is_enabled():
            before = time.monotonic()
            message_box.press_sequentially("x")
            typing_ms.append((time.monotonic() - before) * 1000)
        page.wait_for_timeout(500)
    duration_s = time.monotonic() - started
    raw = page.evaluate("JSON.stringify(window.__chatPageLoad)")
    load = json.loads(str(raw))
    tasks = [float(duration) for duration in load["tasks"]]
    last_reply = (
        page.get_by_label("Assistant message", exact=True).filter(visible=True).last
    )
    message_box.fill("")
    return judge_chat_page_load(
        model_id=model_id,
        duration_s=duration_s,
        blocked_ms=sum(tasks),
        longest_block_ms=max(tasks, default=0.0),
        typing_ms=typing_ms,
        reply_complete=bool(load["finished"])
        and REPLY_END_MARKER in last_reply.inner_text(),
        sent_output_limit=load["hadOutputLimit"],
    )
