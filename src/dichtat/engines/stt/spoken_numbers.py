"""Viết số tiếng Anh nghe được thành chữ số: "fifty three" -> 53, "seven thirty pm" -> 7:30 pm.

Lấy từ peel_listen.py của Peel Listen 1 (BananaPeelLabs, Apache-2.0), giữ nguyên thuật toán;
chỉ bỏ các phần không dùng của tệp gốc.
"""

# ruff: noqa: B023, B905, E501, E731
from __future__ import annotations

import re

_ONES = (
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
    "seventeen eighteen nineteen"
).split()
_TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()
_VALUE = {**{w: i for i, w in enumerate(_ONES)}, **{w: 20 + 10 * i for i, w in enumerate(_TENS)}}
_SCALE = {"thousand": 10**3, "million": 10**6, "billion": 10**9}
_PLACE = {
    w: i
    for i, w in enumerate(
        "first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth thirteenth fourteenth fifteenth "
        "sixteenth seventeenth eighteenth nineteenth".split(),
        1,
    )
}
_PLACE.update({w[:-1] + "ieth": v for w, v in _VALUE.items() if w in _TENS})
_DECADE = {w[:-1] + "ies": v for w, v in _VALUE.items() if w in _TENS}
_MONTHS = set(
    "january february march april may june july august september october november december".split()
)
_UNITS = set(
    "seconds minutes hours degrees miles kilometers meters feet inches pounds ounces "
    "grams kilograms cups tablespoons teaspoons liters litres gallons quarts pints megabytes gigabytes minute "
    "hour second cents degree percent dollars".split()
)
_CLOCK = {"am", "pm", "o'clock"}
_BEFORE_TIME = set("at for to by until till from around about before after it's is".split())
_LABELS = set(
    "number chapter episode season page room channel level step volume route highway".split()
)
_MATH = set("plus minus times divided multiplied".split())
_LINKS = set("and or to by plus minus times over than".split()) | {"divided by", "multiplied by"}
_NAMES = {
    "pilots",
    "niners",
    "something",
    "somethings",
}  # Twenty One Pilots, Forty Niners, twenty something


def to_digits(text, keep=()):
    """Write numbers the way people type them: "fifty three" becomes 53, and "seven thirty pm" becomes 7:30 pm.

    Numbers under ten stay words unless a unit, a time, or another number beside them calls for digits.
    keep  phrases to leave as they are, such as ["Ocean's Eleven"]
    """
    parts = [re.fullmatch(r"(.*?)([.,?!]*)", w).groups() for w in text.split()]
    w = [p[0].lower() for p in parts] + [""] * 4
    end = [bool(p[1]) for p in parts] + [
        True
    ] * 4  # a number never runs on past a comma or a full stop
    kept = {
        i + n
        for k in (k.lower().split() for k in keep)
        for i in range(len(parts))
        if w[i : i + len(k)] == k
        for n in range(len(k))
    }
    follows = lambda j: "" if end[j - 1] else w[j]

    def small(i):  # 0 to 99
        v = _VALUE.get(w[i])
        if v is not None and v >= 20 and 0 < _VALUE.get(follows(i + 1), 0) < 10:
            return v + _VALUE[w[i + 1]], i + 2
        return None if v is None else (v, i + 1)

    def after(j):  # the small number that continues one ending before j, with or without "and"
        a = j + (follows(j) == "and" and not end[j])
        more = None if end[j - 1] else small(a)
        return more if more and more[0] and follows(more[1]) != "hundred" else None

    def number(i):
        total, j, limit = 0, i, 10**12
        while True:
            part = small(j) if j == i or not end[j - 1] else None
            if j > i and not part and follows(j) == "and" and not end[j]:
                part = small(j + 1)
                if part and follows(part[1]) == "hundred":
                    part = None
            if not part:
                return (total, j) if j > i else None
            v, k = part
            if v and follows(k) == "hundred":
                v, k = v * 100, k + 1
                more = after(k)
                if more:
                    v, k = v + more[0], more[1]
            scale = _SCALE.get(follows(k), 0)
            if v and 0 < scale < limit:
                total, j, limit = total + v * scale, k + 1, scale
                continue
            return (total + v, k) if v < limit and (v or not total) else (total, j)

    def write(v):
        for name in ("billion", "million"):
            if v >= _SCALE[name] and v % _SCALE[name] == 0:
                return f"{v // _SCALE[name]} {name}"
        return f"{v:,}" if v >= 10000 else str(v)

    def place(v):
        return f"{v}{'th' if v % 100 in (11, 12, 13) else {1: 'st', 2: 'nd', 3: 'rd'}.get(v % 10, 'th')}"

    def find(
        i,
    ):  # (text, next word, sure) for whatever starts at word i. When not sure, it depends on the neighbors.
        before = "" if i == 0 or end[i - 1] else w[i - 1]
        dated = (
            before in _MONTHS
            or before == "the"
            and w[i] in _PLACE
            and follows(i + 1) == "of"
            and w[i + 2] in _MONTHS
        )
        if w[i] in _PLACE and (dated or _PLACE[w[i]] >= 10):
            return place(_PLACE[w[i]]), i + 1, True
        if w[i] in _TENS and 0 < _PLACE.get(follows(i + 1), 0) < 10:
            if (
                w[i + 1] != "second"
                or before in _MONTHS
                or before == "the"
                and (end[i + 1] or w[i + 2] == "of")
            ):
                return place(_VALUE[w[i]] + _PLACE[w[i + 1]]), i + 2, True
        run = i
        while w[run] in _ONES[:10] or run > i and w[run] == "oh":
            run += 1
            if end[run - 1]:
                break
        said = [0 if x == "oh" else _VALUE[x] for x in w[i:run]]
        sums = (
            before in _MATH or before == "by" and i > 1 and w[i - 2] in _MATH
        )  # "divided by four thirty" is not a time
        if len(said) > 2 and (
            said == [9, 1, 1]
            or follows(run) in _UNITS
            or len(said) > 3
            and said != list(range(said[0], said[0] + len(said)))
        ):
            return "".join(map(str, said)), run, True
        few = w[i] == "a" and (follows(i + 1) == "hundred" or follows(i + 1) in _SCALE)
        if few:
            w[i] = "one"
        got = number(i)
        if few:
            w[i] = "a"
        if not got:
            return None
        v, j = got
        nxt, two = follows(j), None if end[j - 1] else small(j)
        if w[j] == "oh" and not end[j - 1] and not end[j] and 0 < _VALUE.get(w[j + 1], 0) < 10:
            two = _VALUE[w[j + 1]], j + 2
        if 17 <= v <= 20 and j == i + 1 and nxt in _DECADE:
            return f"{v}{_DECADE[nxt]}s", j + 1, True
        if 11 <= v <= 20 and nxt == "hundreds":
            return f"{v}00s", j + 1, True
        if two and j == i + 1 and (two[0] >= 10 or w[j] == "oh") and follows(two[1]) not in _VALUE:
            clock = follows(two[1]) in _CLOCK
            measured = follows(two[1]) in _UNITS
            if (
                1 <= v <= 12
                and two[0] < 60
                and (clock or before in _BEFORE_TIME and not (measured or sums))
            ):
                return f"{v}:{two[0]:02}", two[1], True
            if 1 <= v <= 9 and (
                measured or sums or follows(two[1]) in _MATH
            ):  # "one seventy eight meters" is 178
                v, j, two = v * 100 + two[0], two[1], None
                nxt = follows(j)
            elif 17 <= v <= 20 and not measured:
                return f"{v}{two[0]:02}", two[1], True
        if two or nxt in _NAMES:  # "three fifty" could mean many things, so leave the words
            while two:
                j = two[1]
                two = None if end[j - 1] else small(j)
            return " ".join(p[0] for p in parts[i:j]), j, None
        out, sure = (
            write(v),
            v >= 10 or before in _LABELS or nxt in _CLOCK or nxt in _UNITS and v != 1,
        )
        if nxt in ("point", "dot") and not end[j]:
            k, tail = j + 1, ""
            while w[k] in _ONES[:10] or w[k] == "oh":
                tail += "0" if w[k] == "oh" else str(_VALUE[w[k]])
                k += 1
                if end[k - 1]:
                    break
            if not tail and small(k):
                tail, k = str(small(k)[0]), small(k)[1]
            if tail:
                out, j, sure = f"{out}.{tail}", k, True
                if follows(j) in _SCALE:
                    out, j = f"{out} {w[j]}", j + 1
        if follows(j) == "percent":
            return out + "%", j + 1, True
        if follows(j) in ("dollars", "dollar"):
            j += 1
            more = after(j)
            if more and follows(more[1]) in ("cents", "cent") and re.fullmatch(r"[\d,]+", out):
                return f"${out}.{more[0]:02}", more[1] + 1, True
            return "$" + out, j, True
        if few and j == i + 2:
            return f"{parts[i][0]} {parts[i + 1][0]}", j, None
        return out, j, sure

    found, i = [], 0  # [text, first word, next word, sure]
    while i < len(parts):
        got = None if i in kept else find(i)
        found.append([got[0], i, got[1], got[2]] if got else [parts[i][0], i, i + 1, None])
        i = found[-1][2]
    numbers = [f for f in found if f[3] is not None]
    for order in (numbers, numbers[::-1]):  # "five or fifteen" should not become "five or 15"
        for a, b in zip(order, order[1:]):
            first, last = sorted((a, b), key=lambda f: f[1])
            between = w[first[2] : last[1]]
            linked = (
                " ".join(between) in _LINKS
                or between
                and between[0] in _UNITS
                and between[1:] in ([], ["and"])
            )
            if a[3] and not b[3] and linked and not any(end[first[2] - 1 : last[1]]):
                b[3] = True
    return " ".join(
        (" ".join(p[0] for p in parts[a:b]) if sure is False else t) + parts[b - 1][1]
        for t, a, b, sure in found
    )
