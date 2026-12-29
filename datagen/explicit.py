"""explicit.py: rewrite traces so that no single token hides several operations (letter shifts, reversals, compass turns). Every rewritten step is recomputed and asserted."""
import re
P = lambda c: ord(c) - 64; L = lambda i: chr((i - 1) % 26 + 65); DIR = ["North", "North-East", "East", "South-East", "South", "South-West", "West", "North-West"]; AB = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
sp = " ".join
def _shift(m):
    a, d, b = m[1], int(m[2]), m[3]; s = P(a) + d
    if L(s) != b: raise ValueError("Inconsistent letter transformation: " + m[0])
    w = "" if 1 <= s <= 26 else f"-26={s-26}" if s > 26 else f"+26={s+26}"; return f"{a}{P(a)}{d:+d}={s}{w} {b}"
def _pair(m):
    a, b, d = m[1], m[2], int(m[3])
    if L(P(a) + d) != b: raise ValueError("Inconsistent letter transformation: " + m[0])
    s = P(a) + d; return f"{a}{P(a)}->{b}{P(b)}{'' if 1 <= s <= 26 else '+26' if s > 26 else '-26'} ({d:+d})"
def _rev(m):
    a, b = m["a"], m["b"]
    if a[::-1] != b: raise ValueError("Inconsistent letter transformation: " + m[0])
    return m[0].replace(a, sp(a)).replace(b, sp(b)) if a != b else m[0].replace(a, sp(a))
def letters(t):
    t = re.sub(r"\b([A-Z])->([A-Z]) \(([+-]\d+)\)", _pair, t); t = re.sub(r"\b([A-Z])([+-]\d+)=([A-Z])\b", _shift, t)
    t = re.sub(r"\b[A-Z](?:->[A-Z])+\b(?!\d)", lambda m: "->".join(f"{c}{P(c)}" for c in m[0].split("->")), t)
    t = re.sub(r"reversing (?P<a>[A-Z]{3,}) gives (?P<b>[A-Z]{3,})", _rev, t); t = re.sub(r"Reverse (?P<a>[A-Z]{3,}): (?P<b>[A-Z]{3,})", _rev, t)
    return re.sub(r"(?P<w>\b[A-Z]{3,})(?P<x>(?: -> [A-Z]{3,})?): reverse (?P<b>[A-Z]{3,});", lambda m: f"{m['w']}{m['x']}: {sp(m['w'])} reversed is {sp(m['b'])};" if m["w"][::-1] == m["b"] else m[0], t)
def turns(t):
    cur = None; out = []
    for l in t.splitlines():
        s = re.match(r"Start facing ([\w-]+?)\.?$", l); m = re.match(r"Turn (\d+) degrees (clockwise|anticlockwise): now facing ([\w-]+?)\.?$", l)
        if s and s[1] in DIR: cur = DIR.index(s[1])
        elif m and cur is not None and int(m[1]) % 45 == 0:
            k = int(m[1]) // 45; g = 1 if m[2] == "clockwise" else -1; path = [(cur + g * i) % 8 for i in range(1, k + 1)]; new = (cur + g * k) % 8; assert DIR[new] == m[3], (l, DIR[cur])
            l = f"Turn {m[1]} {m[2]} = {k} steps {'forward' if g > 0 else 'back'} from {AB[cur]}: {', '.join(AB[i] for i in path)}. Now facing {m[3]}."; cur = new
        out.append(l)
    return "\n".join(out)
DN = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]; DR = "(" + "|".join(DN) + ")"; ML = dict(Jan=31, Feb=28, Mar=31, Apr=30, May=31, Jun=30, Jul=31, Aug=31, Sep=30, Oct=31, Nov=30, Dec=31)
def _day(n, d, e, sg):
    i = DN.index(d); s = i + sg * n; assert DN[s % 7] == e, (n, d, e, sg); w = s % 7
    return f"{d}={i}, {i}{'+' if sg > 0 else '-'}{n}={s}" + (f", {s}{'+7' if s < 0 else '-7'}={w}" if w != s else "") + f", {e}"
def _sum(m):
    v = [int(x) for x in re.findall(r"(\d+) \(", re.sub(r"\d+-\d+=", "", m[1]))]; t = int(m[2])
    if sum(v) != t: return m[0]
    if len(v) < 3: return m[0]
    r = [v[0]]; [r.append(r[-1] + x) for x in v[1:]]; return f"{m[1]}. Running sum: {', '.join(map(str, r))}. Total = {t}"
def dates(t):
    t = re.sub(rf"is (\d+) days? after {DR} in the week: {DR}\.", lambda m: f"is {m[1]} after {m[2]}: {_day(int(m[1]), m[2], m[3], 1)}.", t)
    t = re.sub(rf"Move (\d+) days? (forward|back) from {DR}: {DR}\.", lambda m: f"Move {m[1]} {m[2]} from {m[3]}: {_day(int(m[1]), m[3], m[4], 1 if m[2] == 'forward' else -1)}.", t)
    t = re.sub(rf"count (\d+) days? back from {DR}: {DR}\.", lambda m: f"count {m[1]} back from {m[2]}: {_day(int(m[1]), m[2], m[3], -1)}.", t)
    t = re.sub(rf"^{DR} \+ (\d+) = {DR}\.", lambda m: _day(int(m[2]), m[1], m[3], 1) + ".", t, flags=re.M)
    def rest(m):
        d, y, n, mo = int(m["d"]), int(m["y"]), int(m["n"]), m["mo"]; L = ML[mo] + (mo == "Feb" and (y % 4 == 0 and (y % 100 != 0 or y % 400 == 0))); assert L - d == n, m[0]; return m[0].replace(f"{n} (rest of {mo})", f"{L}-{d}={n} (rest of {mo})")
    t = re.sub(r"(?P<d>\d+) (?P<M>[A-Z][a-z]+) (?P<y>\d+)(?: to| is before) [^:\n]*: (?P<n>\d+) \(rest of (?P<mo>\w{3})\)", rest, t)
    t = re.sub(r"((?:(?:\d+-\d+=)?\d+ \([^)]*\) \+ )+\d+ \([^)]*\)) = (\d+)", _sum, t)
    def clock(m):
        h, mi, a, b = int(m[1]), int(m[2]), int(m[3]), int(m[4] or 0); x, y = h + a, mi + b; c = y // 60; assert ((x + c) % 24, y % 60) == (int(m[5]), int(m[6])), m[0]
        s = f"{m[1]}:{m[2]} + {a} h {b} min: hours {h}+{a}={x}, minutes {mi}+{b}={y}"
        if c: s += f"; {y}-60={y-60}, hours {x}+1={x+1}"
        return s + (f"; {x+c}-24={x+c-24}" if x + c >= 24 else "") + f". Time {m[5]}:{m[6]}"
    t = re.sub(r"(\d\d?):(\d\d) \+ (\d+) hours?(?: (\d+) minutes?)? = (\d\d):(\d\d)", clock, t); return re.sub(r"(\d\d?):(\d\d) \+ (\d+)h(\d\d) = (\d\d):(\d\d)", clock, t)
def _val(c, z): return 27 - P(c) if z else P(c)
def codes(t):
    m = re.search(r"Compare ([A-Z]+) with ([\d-]+) using alphabet positions( counted from Z)?[^\n]*\n(The numbers follow the letters[^\n]*\n)?([^\n]*)\n", t)
    if m:   # number codes: read the given numbers first, then state the operation
        w, z, rv = m[1], bool(m[3]), bool(m[4]); num = list(map(int, m[2].split("-"))); it = m[5].rstrip(".").split(", "); out = []; q = w[::-1] if rv else w
        for x, c, n in zip(it, q, num):
            y = re.match(r"([A-Z]): (.*)=(\d+)$", x)
            if not y: out = None; break
            assert y[1] == c and int(y[3]) == n; o = y[2].replace("x" + str(_val(c, z)), "x", 1) if "x" in y[2] else y[2].replace(str(_val(c, z)), "", 1); out.append(f"{c}={_val(c, z)}->{n} ({o})")
        if out and len(out) == len(num):
            st = f"In order: {', '.join(f'{c}={_val(c, z)}->{n}' for c, n in zip(w, num))}. " + ("No pattern, so try from last letter to first.\n" if rv else "") if rv else ""
            t = t.replace((m[4] or "") + m[5] + "\n", st + ", ".join(out) + ".\n", 1)
    m = re.search(r"Work out the rule from ([A-Z]+) -> ([A-Z]+)\.\nThe code looks like the word written backwards", t)
    if m: d = lambda a, b: (P(b) - P(a) + 12) % 26 - 12; t = t.replace("The code looks like the word written backwards", f"In order: {', '.join(f'{a}->{b} ({d(a, b):+d})' for a, b in zip(m[1], m[2]))}. No pattern, so try the word written backwards", 1)
    return re.sub(r"position n <-> 27-n\): ([A-Z]+) becomes ([A-Z]+)", lambda m: f"position n <-> 27-n): {', '.join(f'{a}->{b}' for a, b in zip(m[1], m[2]))}, so {m[1]} becomes {m[2]}", t)
def rewrite(sol):
    if "Running sum: " in sol and "Total = " in sol or "In order: " in sol: return sol   # already rewritten
    body, sep, ans = sol.rpartition("\nANSWER:"); return turns(letters(codes(dates(body)))) + sep + ans
