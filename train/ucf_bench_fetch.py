"""Read parts of the UCF-Crime videos over HTTP: the frame index of an mp4, then only the byte ranges of chosen frames.

Source: huggingface.co/datasets/mteb/ucf-crime, single mp4 files.
usage: imported by ucf_bench_get.py, not run by itself
"""
import struct, threading, time
import requests
B = "https://huggingface.co/datasets/mteb/ucf-crime/resolve/main/"
_tl, _lock, used = threading.local(), threading.Lock(), [0]


def _session():
    if not hasattr(_tl, "s"): _tl.s = requests.Session()
    return _tl.s


class Remote:
    def __init__(self, path, size): self.path, self.size, self.url = path, size, None

    def get(self, a, b):
        """Bytes a..b inclusive."""
        for k in range(8):
            try:
                if self.url is None:
                    r = _session().get(B + self.path, headers={"Range": "bytes=0-0"}, allow_redirects=True, timeout=30)
                    r.raise_for_status(); self.url = r.url
                r = _session().get(self.url, headers={"Range": f"bytes={a}-{b}"}, timeout=60)
                if r.status_code == 206 and len(r.content) == b - a + 1:
                    with _lock: used[0] += len(r.content)
                    return r.content
                if r.status_code == 429: time.sleep(30)
                self.url = None
            except requests.RequestException: self.url = None
            time.sleep(1 + 2 * k)
        raise IOError(f"{self.path} {a}-{b}")

    def span(self, lo, hi, step=8 << 20):
        """Bytes lo up to but not including hi, in pieces."""
        return b"".join(self.get(x, min(x + step, hi) - 1) for x in range(lo, hi, step))


def boxes(b, i=0, end=None):
    end = len(b) if end is None else end
    while i + 8 <= end:
        n, k = struct.unpack(">I4s", b[i:i + 8]); h = 8
        if n == 1: n, h = struct.unpack(">Q", b[i + 8:i + 16])[0], 16
        if n == 0: n = end - i
        yield k, i + h, i + n; i += n


def find(b, path, i=0, end=None):
    for k, s, e in boxes(b, i, end):
        if k == path[0]:
            if len(path) == 1: return s, e
            r = find(b, path[1:], s, e)
            if r: return r


def moov(rem):
    head = rem.get(0, min(4095, rem.size - 1)); pos = 0
    while pos < rem.size:
        h = head[pos:pos + 16] if pos + 16 <= len(head) else rem.get(pos, min(pos + 15, rem.size - 1))
        n, k = struct.unpack(">I4s", h[:8])
        if n == 1: n = struct.unpack(">Q", h[8:16])[0]
        if n == 0: n = rem.size - pos
        if k == b"moov": return rem.get(pos + 8, pos + n - 1)
        pos += n
    raise ValueError("no moov")


def index(m):
    """Frame table of the H.264 track: offsets, sizes, key frames (0-based), avcC box."""
    for k, s, e in boxes(m):
        if k != b"trak": continue
        h = find(m, [b"mdia", b"hdlr"], s, e)
        if m[h[0] + 8:h[0] + 12] != b"vide": continue
        st = find(m, [b"mdia", b"minf", b"stbl"], s, e); t = {k: (a, z) for k, a, z in boxes(m, *st)}
        U = lambda a, n: struct.unpack(f">{n}I", m[a:a + 4 * n])
        a = t[b"stsz"][0]; fixed, n = U(a + 4, 2); sizes = [fixed] * n if fixed else list(U(a + 12, n))
        if b"stco" in t: a = t[b"stco"][0]; chunks = U(a + 8, U(a + 4, 1)[0])
        else: a = t[b"co64"][0]; c = U(a + 4, 1)[0]; chunks = struct.unpack(f">{c}Q", m[a + 8:a + 8 + 8 * c])
        a = t[b"stsc"][0]; c = U(a + 4, 1)[0]; r = [U(a + 8 + 12 * i, 3) for i in range(c)]
        off, f = [], 0
        for i, (first, per, _) in enumerate(r):
            for ch in range(first - 1, (r[i + 1][0] - 1) if i + 1 < c else len(chunks)):
                p = chunks[ch]
                for _ in range(per):
                    if f < n: off.append(p); p += sizes[f]; f += 1
        if b"stss" in t: a = t[b"stss"][0]; keys = [x - 1 for x in U(a + 8, U(a + 4, 1)[0])]
        else: keys = list(range(n))
        d = m[t[b"stsd"][0]:t[b"stsd"][1]]; i = d.find(b"avcC"); assert i > 0, "not H.264"
        z = struct.unpack(">I", d[i - 4:i])[0]
        return off, sizes, keys, d[i + 4:i - 4 + z]
    raise ValueError("no video track")


def annexb(avcc, samples):
    """Length-prefixed H.264 samples -> a plain .h264 stream any decoder reads."""
    S, L, out, i = b"\0\0\0\1", (avcc[4] & 3) + 1, [], 5
    for mask in (31, 255):
        n = avcc[i] & mask; i += 1
        for _ in range(n): z = struct.unpack(">H", avcc[i:i + 2])[0]; out += [S, avcc[i + 2:i + 2 + z]]; i += 2 + z
    for s in samples:
        j = 0
        while j + L <= len(s): z = int.from_bytes(s[j:j + L], "big"); out += [S, s[j + L:j + L + z]]; j += L + z
    return b"".join(out)
