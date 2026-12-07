# lyrics.py
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Lyrics from several sources, raced, with syllable timing where there is any.

Sources, in priority order:
 1. lrc.red: Apple Music TTML filed by ISRC, timed per syllable
 2. BetterLyrics: Apple Music TTML by name, timed per syllable
 3. TIDAL itself: line-synced LRC, or plain text
 4. LRCLIB: line-synced LRC, or plain text

All are asked at once, but their answers are taken in that order: the first
syllable-timed answer wins, else the first line-timed one, else plain text.
Syllable timing a model guessed (lrc.red marks it) is used when a person's line
timing agrees with it, or when there is no line timing at all; otherwise the
line timing wins. With external=False only TIDAL is asked.
"""

import logging
import re
import statistics
import threading
import time
import xml.etree.ElementTree as ET
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from dataclasses import dataclass, field

import requests

logger = logging.getLogger(__name__)

TIMEOUT = 6
# The most fetch() waits in all; a source still busy after it counts as a miss
DEADLINE = TIMEOUT + 2
HEADERS = {"User-Agent": "HighTide"}

WORD, LINE, PLAIN = "word", "line", "plain"
# Syllable timing a model guessed: shown as WORD when trusted. A bad guess is
# far off (lines bunched tens of seconds before they're sung), a good one is
# within a fraction of a second of a person's timing
GUESSED = "guessed"


@dataclass
class Line:
    time_ms: int
    text: str
    # (start_ms, end_ms, char_start, char_end) into text; empty when line-timed
    syllables: list = field(default_factory=list)


# ---- parsing -----------------------------------------------------------------

_TT = "{http://www.w3.org/ns/ttml}"
_ROLE = "{http://www.w3.org/ns/ttml#metadata}role"
_BY_MODEL = "{http://lrc.red/lyric-ttml-internal}byModel"
_LRC_TAG = re.compile(r"\[(\d+):(\d+(?:\.\d+)?)\]")


def parse_time(value: str | None) -> int:
    """TTML clock value to milliseconds: '1:02:03.4', '0:22.242', '22.242',
    '12.5s'."""
    if not value:
        return 0
    value = value.strip()
    if value.endswith("ms"):
        return int(float(value[:-2]))
    if value.endswith("s"):
        value = value[:-1]
    seconds = 0.0
    for part in value.split(":"):
        seconds = seconds * 60 + float(part)
    return round(seconds * 1000)


def _pieces(element, out):
    """Flatten a <p> into ('syl', begin, end, text, space_after), ('open',)
    and ('close',)."""
    for child in element:
        if child.tag != _TT + "span":
            continue
        if child.get(_ROLE) == "x-bg":
            out.append(("open",))
            _pieces(child, out)
            out.append(("close",))
        elif len(child):
            _pieces(child, out)
        elif child.text and child.text.strip():
            space = child.text[-1].isspace() or bool(
                child.tail and child.tail[:1].isspace()
            )
            begin = parse_time(child.get("begin"))
            end = parse_time(child.get("end"))
            out.append(("syl", begin, end, child.text.strip(), space))
        if child.tail and child.tail.strip() and out and out[-1][0] == "syl":
            # Loose text between spans: untimed, shown with the syllable before it
            *head, text, _ = out[-1]
            out[-1] = (*head, text + child.tail.rstrip(), child.tail[-1].isspace())


def parse_ttml(document: str) -> tuple[str, list[Line]] | None:
    root = ET.fromstring(document)
    lines = []
    for p in root.iter(_TT + "p"):
        pieces = []
        _pieces(p, pieces)
        if not pieces:
            text = "".join(p.itertext()).strip()
            if text:
                lines.append(Line(parse_time(p.get("begin")), text))
            continue
        text, syllables = "", []
        for piece in pieces:
            if piece[0] == "open":
                # Apple writes the brackets into the background vocal's own text
                if text and not text.endswith(" "):
                    text += " "
            elif piece[0] == "syl":
                _, begin, end, word, space = piece
                start = len(text)
                text += word
                syllables.append((begin, end, start, len(text)))
                if space:
                    text += " "
        begin = parse_time(p.get("begin")) or syllables[0][0]
        lines.append(Line(begin, text.rstrip(), syllables))
    if not lines:
        return None
    if any(line.syllables for line in lines):
        return (GUESSED if root.get(_BY_MODEL) == "true" else WORD), lines
    return (LINE if any(line.time_ms for line in lines) else PLAIN), lines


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


def _lrc_red(track):
    isrc = (getattr(track, "isrc", None) or "").strip().upper()
    if not re.fullmatch(r"[A-Z]{2}[A-Z0-9]{3}\d{7}", isrc):
        return None
    response = _get(f"https://lrc.red/s/{isrc}.ttml")
    return parse_ttml(response.text) if response else None


def _better_lyrics(track):
    params = {"s": track.name, "a": track.artist.name if track.artist else ""}
    if track.duration:
        params["d"] = track.duration
    if track.album and track.album.name:
        params["al"] = track.album.name
    response = _get("https://lyrics-api.boidu.dev/getLyrics", params)
    ttml = response.json().get("ttml") if response else None
    return parse_ttml(ttml) if ttml else None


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


SOURCES = [_lrc_red, _better_lyrics, _tidal, _lrclib]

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


def _key(text):
    return "".join(c for c in text.lower() if c.isalnum())


def agrees(guessed: list[Line], human: list[Line]) -> bool:
    """Whether a guess starts its lines where a person's timing does: matched
    by text, typically within a second. The median, as lines worded or repeated
    differently match the wrong line now and then"""
    starts = {}
    for line in human:
        starts.setdefault(_key(line.text), []).append(line.time_ms)
    offsets = [
        min(abs(line.time_ms - t) for t in starts[_key(line.text)])
        for line in guessed
        if _key(line.text) in starts
    ]
    # ponytail: fixed thresholds, tuned on 57 songs (good guesses 0.1-0.6 s
    # off, the bad one 30 s)
    enough = len(offsets) >= max(3, len(guessed) / 3)
    return enough and statistics.median(offsets) < 1000


def pick(results) -> tuple[str, list[Line]] | None:
    """First word-timed result in order, else first line-timed, else first
    plain. A guessed word timing (given back as WORD) beats the line timing
    when they agree, and plain text always.

    results: iterable of zero-argument callables, consumed in priority order."""
    fallback = {}
    for get in results:
        found = get()
        if not found:
            continue
        if found[0] == WORD:
            return found
        fallback.setdefault(found[0], found)
    if GUESSED in fallback and (
        LINE not in fallback or agrees(fallback[GUESSED][1], fallback[LINE][1])
    ):
        return WORD, fallback[GUESSED][1]
    return fallback.get(LINE) or fallback.get(PLAIN)


def _until(future, deadline):
    """A future's result, or None once deadline (time.monotonic) has passed."""
    try:
        return future.result(timeout=max(0, deadline - time.monotonic()))
    except TimeoutError:
        return None


def fetch(track, external=True) -> tuple[str, list[Line]] | None:
    """(kind, lines) for track, or None. Blocking; call it from a thread.

    external: also ask the sources outside TIDAL (lrc.red, BetterLyrics,
    LRCLIB)."""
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
        # once, and duets can overlap lines. Stable, so lines starting
        # together keep their order
        found[1].sort(key=lambda line: line.time_ms)
        logger.info(f"lyrics: {found[0]}, {len(found[1])} lines")
        with _cache_lock:
            _cache[key] = found
            if len(_cache) > _CACHE_SIZE:
                _cache.popitem(last=False)
    return found


if __name__ == "__main__":
    assert parse_time("0:22.242") == 22242
    assert parse_time("1:02:03.4") == 3723400
    assert parse_time("12.5s") == 12500
    assert parse_time("22.242") == 22242

    kind, lines = parse_ttml(
        '<tt xmlns="http://www.w3.org/ns/ttml" '
        'xmlns:ttm="http://www.w3.org/ns/ttml#metadata">'
        "<body><div>"
        '<p begin="0:22.242" end="0:24.241">'
        '<span begin="0:22.242" end="0:23.412">Trans</span>'
        '<span begin="0:23.412" end="0:24.241">port</span> '
        '<span begin="0:24.3" end="0:24.5">us</span>'
        '<span ttm:role="x-bg"><span begin="0:25" end="0:26">(oh</span> '
        '<span begin="0:26" end="0:27">yeah)</span></span>'
        "</p>"
        '<p begin="1:00.000" end="1:02.000">Line only</p>'
        "</div></body></tt>"
    )
    assert kind == WORD, kind
    first = lines[0]
    assert first.time_ms == 22242
    assert first.text == "Transport us (oh yeah)", first.text
    assert [first.text[a:b] for _, _, a, b in first.syllables] == [
        "Trans", "port", "us", "(oh", "yeah)"]
    assert lines[1].text == "Line only" and lines[1].time_ms == 60000
    assert not lines[1].syllables

    kind, lines = parse_lrc("[00:12.34] Hello\n[01:02.5]World\n\nnot a line")
    assert kind == LINE
    assert [(l.time_ms, l.text) for l in lines] == [(12340, "Hello"), (62500, "World")]
    # A line with several times becomes one per time
    _, lines = parse_lrc("[00:01.00][00:03.00]Chorus\n[00:02.00]Verse")
    assert [(l.time_ms, l.text) for l in lines] == [
        (1000, "Chorus"), (3000, "Chorus"), (2000, "Verse")]

    assert pick([lambda: (PLAIN, [1]), lambda: (LINE, [2]), lambda: (WORD, [3])]) == (
        WORD, [3])
    assert pick([lambda: None, lambda: (PLAIN, [1]), lambda: (LINE, [2])]) == (
        LINE, [2])
    assert pick([lambda: None]) is None

    # A model's guess: kept when a person's line timing agrees, else it loses
    # to it; it always beats plain text
    human = [Line(10_000, "One, two"), Line(20_000, "Three"), Line(30_000, "One two")]
    good = [Line(10_100, "one two"), Line(20_200, "three"), Line(30_050, "one, two")]
    bad = [Line(10_000, "one two"), Line(12_000, "three"), Line(14_000, "one two")]
    assert agrees(good, human) and not agrees(bad, human)
    assert not agrees(good, [Line(1, "something else")])
    assert pick([lambda: (GUESSED, good), lambda: (LINE, human)]) == (WORD, good)
    assert pick([lambda: (GUESSED, bad), lambda: (LINE, human)]) == (LINE, human)
    assert pick([lambda: (GUESSED, [1]), lambda: (PLAIN, [2])]) == (WORD, [1])
    guessed = parse_ttml(
        '<tt xmlns="http://www.w3.org/ns/ttml" '
        'xmlns:lrc="http://lrc.red/lyric-ttml-internal" lrc:byModel="true">'
        '<body><div><p begin="1"><span begin="1" end="2">a</span></p>'
        "</div></body></tt>")
    assert guessed[0] == GUESSED, guessed

    # A source past the deadline counts as a miss, and a miss is not cached
    class _Track:
        id, isrc, name, duration, artist, album = 1, "", "x", 1, None, None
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
