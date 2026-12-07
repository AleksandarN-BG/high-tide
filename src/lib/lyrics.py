# lyrics.py
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Lyrics from TIDAL, and from LRCLIB when TIDAL has none.

Sources, in priority order:
 1. TIDAL itself: line-synced LRC, or plain text
 2. LRCLIB: line-synced LRC, or plain text

All are asked at once, but their answers are taken in that order: the first
line-timed answer wins, else plain text. With external=False only TIDAL is
asked.
"""

import logging
import re
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from dataclasses import dataclass

import requests

logger = logging.getLogger(__name__)

TIMEOUT = 6
# The most fetch() waits in all; a source still busy after it counts as a miss
DEADLINE = TIMEOUT + 2
HEADERS = {"User-Agent": "HighTide"}

LINE, PLAIN = "line", "plain"


@dataclass
class Line:
    time_ms: int
    text: str


# ---- parsing -----------------------------------------------------------------

_LRC_TAG = re.compile(r"\[(\d+):(\d+(?:\.\d+)?)\]")


def parse_lrc(text: str) -> tuple[str, list[Line]] | None:
    """LRC to lines. A line sung more than once can carry all its times in
    front of it ("[00:12.00][01:30.00]Chorus"): it becomes a line per time."""
    lines = []
    for raw in text.splitlines():
        raw = raw.strip()
        times = []
        while match := _LRC_TAG.match(raw):
            times.append(round((int(match[1]) * 60 + float(match[2])) * 1000))
            raw = raw[match.end():]
        lines += [Line(ms, raw.strip()) for ms in times]
    return (LINE, lines) if lines else None


def parse_plain(text: str) -> tuple[str, list[Line]] | None:
    lines = [Line(0, line.strip()) for line in text.splitlines() if line.strip()]
    return (PLAIN, lines) if lines else None


# ---- sources -----------------------------------------------------------------


def _get(url, params=None):
    response = requests.get(url, params=params, headers=HEADERS, timeout=TIMEOUT)
    return response if response.ok else None


def _tidal(track):
    lyrics = track.lyrics()
    if not lyrics:
        return None
    return (lyrics.subtitles and parse_lrc(lyrics.subtitles)) or (
        lyrics.text and parse_plain(lyrics.text)) or None


LRCLIB = "https://lrclib.net/api/get"


def _lrclib(track):
    params = {
        "track_name": track.name,
        "artist_name": track.artist.name if track.artist else "",
    }
    if track.duration:
        params["duration"] = track.duration
    # With the album first, as it picks the right entry among a song's many.
    # Then without: TIDAL's album name often differs ("Deluxe", "(Rolling back)")
    response = None
    if track.album and track.album.name:
        response = _get(LRCLIB, params | {"album_name": track.album.name})
    response = response or _get(LRCLIB, params)
    if not response:
        return None
    body = response.json()
    return (body.get("syncedLyrics") and parse_lrc(body["syncedLyrics"])) or (
        body.get("plainLyrics") and parse_plain(body["plainLyrics"])) or None


SOURCES = [_tidal, _lrclib]

# ---- lookup ------------------------------------------------------------------

_cache: OrderedDict = OrderedDict()
_CACHE_SIZE = 50
# Songs skipped through fast are looked up on several threads at once
_cache_lock = threading.Lock()


def _attempt(source, track):
    try:
        return source(track)
    except Exception as e:
        logger.info(f"lyrics: {source.__name__} failed: {e}")
        return None


def pick(results) -> tuple[str, list[Line]] | None:
    """First line-timed result in order, else first plain.

    results: iterable of zero-argument callables, consumed in priority order."""
    fallback = {}
    for get in results:
        found = get()
        if not found:
            continue
        if found[0] == LINE:
            return found
        fallback.setdefault(found[0], found)
    return fallback.get(PLAIN)


def _until(future, deadline):
    """A future's result, or None once deadline (time.monotonic) has passed."""
    try:
        return future.result(timeout=max(0, deadline - time.monotonic()))
    except TimeoutError:
        return None


def fetch(track, external=True) -> tuple[str, list[Line]] | None:
    """(kind, lines) for track, or None. Blocking; call it from a thread.

    external: also ask the sources outside TIDAL (LRCLIB)."""
    key = (track.id, external)
    with _cache_lock:
        if key in _cache:
            _cache.move_to_end(key)
            return _cache[key]

    sources = SOURCES if external else [_tidal]
    pool = ThreadPoolExecutor(max_workers=len(sources))
    try:
        futures = [pool.submit(_attempt, source, track) for source in sources]
        deadline = time.monotonic() + DEADLINE
        found = pick(lambda f=f: _until(f, deadline) for f in futures)
    finally:
        # Losers finish on their own, each within its own request time limit
        pool.shutdown(wait=False, cancel_futures=True)

    # Only answers are kept: a miss may be a network blip, so it is asked again
    if found:
        # The widget finds the line being sung by bisecting the start times:
        # keep them in order, as an LRC line sung more than once is listed
        # once. Stable, so lines starting together keep their order
        found[1].sort(key=lambda line: line.time_ms)
        logger.info(f"lyrics: {found[0]}, {len(found[1])} lines")
        with _cache_lock:
            _cache[key] = found
            if len(_cache) > _CACHE_SIZE:
                _cache.popitem(last=False)
    return found


if __name__ == "__main__":
    kind, lines = parse_lrc("[00:12.34] Hello\n[01:02.5]World\n\nnot a line")
    assert kind == LINE
    assert [(l.time_ms, l.text) for l in lines] == [(12340, "Hello"), (62500, "World")]
    # A line with several times becomes one per time
    _, lines = parse_lrc("[00:01.00][00:03.00]Chorus\n[00:02.00]Verse")
    assert [(l.time_ms, l.text) for l in lines] == [
        (1000, "Chorus"), (3000, "Chorus"), (2000, "Verse")]

    assert pick([lambda: (PLAIN, [1]), lambda: (LINE, [2])]) == (LINE, [2])
    assert pick([lambda: None, lambda: (PLAIN, [1])]) == (PLAIN, [1])
    assert pick([lambda: None]) is None

    # A source past the deadline counts as a miss, and a miss is not cached
    class _Track:
        id, name, duration, artist, album = 1, "x", 1, None, None
        lyrics = staticmethod(lambda: time.sleep(1))
    SOURCES[:] = [lambda t: time.sleep(1)]
    DEADLINE = 0.1
    started = time.monotonic()
    assert fetch(_Track) is None and time.monotonic() - started < 0.5
    assert not _cache

    # Lines out of order come back sorted by start
    SOURCES[:] = [lambda t: (LINE, [Line(5000, "b"), Line(1000, "a"),
                                    Line(5000, "c")])]
    _, lines = fetch(_Track)
    assert [l.text for l in lines] == ["a", "b", "c"]
    print("ok")
