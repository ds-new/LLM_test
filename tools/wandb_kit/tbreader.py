"""不依赖 tensorboard / protobuf 包的 TensorBoard 事件文件读取器（只取标量）。

支持两种标量写法：
  * 旧式 Summary.Value.simple_value（torch.utils.tensorboard 的 add_scalar 就是这种，slime 用的就是它）；
  * TF2 式 Summary.Value.tensor（插件名 scalars，float/double 标量）。
可以增量读：read_records(path, offset) 返回 (记录列表, 新偏移)，只消费完整的记录。
CRC 不校验（文件被截断时末尾不完整的记录会留到下一次）。
"""

import struct
from pathlib import Path


# ---------------------------------------------------------------- protobuf 线格式的最小解码
def _varint(buf, i):
    shift = result = 0
    while True:
        b = buf[i]
        i += 1
        result |= (b & 0x7F) << shift
        if not b & 0x80:
            return result, i
        shift += 7


def _fields(buf):
    """逐个产出 (字段号, 线类型, 值)；值：varint→int，fixed64/fixed32→bytes，长度前缀→bytes。"""
    i, n = 0, len(buf)
    while i < n:
        key, i = _varint(buf, i)
        fno, wt = key >> 3, key & 7
        if wt == 0:
            v, i = _varint(buf, i)
        elif wt == 1:
            v, i = buf[i:i + 8], i + 8
        elif wt == 2:
            ln, i = _varint(buf, i)
            v, i = buf[i:i + ln], i + ln
        elif wt == 5:
            v, i = buf[i:i + 4], i + 4
        else:  # 3/4（group）在 TensorBoard 事件里不会出现
            raise ValueError(f"unsupported wire type {wt}")
        yield fno, wt, v


def _plugin_name(meta):
    for fno, wt, v in _fields(meta):
        if fno == 1 and wt == 2:  # SummaryMetadata.plugin_data
            for f2, w2, v2 in _fields(v):
                if f2 == 1 and w2 == 2:
                    return v2.decode("utf-8", "replace")
    return None


def _tensor_scalar(t):
    dtype, content, fvals, dvals, dims = None, None, [], [], 0
    for fno, wt, v in _fields(t):
        if fno == 1 and wt == 0:
            dtype = v
        elif fno == 2 and wt == 2:  # TensorShapeProto：数一下维数
            dims = sum(1 for f, _, _ in _fields(v) if f == 2)
        elif fno == 4 and wt == 2:
            content = v
        elif fno == 5:
            fvals += [struct.unpack("<f", v[j:j + 4])[0] for j in range(0, len(v), 4)] if wt == 2 else [struct.unpack("<f", v)[0]]
        elif fno == 6:
            dvals += [struct.unpack("<d", v[j:j + 8])[0] for j in range(0, len(v), 8)] if wt == 2 else [struct.unpack("<d", v)[0]]
    if dims:
        return None
    if dtype == 1:
        if fvals:
            return fvals[0]
        if content and len(content) == 4:
            return struct.unpack("<f", content)[0]
    if dtype == 2:
        if dvals:
            return dvals[0]
        if content and len(content) == 8:
            return struct.unpack("<d", content)[0]
    return None


def parse_event(data):
    """Event 字节 → (step, wall_time, [(tag, value), ...])。"""
    step, wall, vals = 0, None, []
    for fno, wt, v in _fields(data):
        if fno == 1 and wt == 1:
            wall = struct.unpack("<d", v)[0]
        elif fno == 2 and wt == 0:
            step = v if v < (1 << 63) else v - (1 << 64)
        elif fno == 5 and wt == 2:  # Summary
            for f2, w2, val in _fields(v):
                if f2 != 1 or w2 != 2:
                    continue
                tag, simple, tensor, meta = None, None, None, None
                for f3, w3, x in _fields(val):
                    if f3 == 1 and w3 == 2:
                        tag = x.decode("utf-8", "replace")
                    elif f3 == 2 and w3 == 5:
                        simple = struct.unpack("<f", x)[0]
                    elif f3 == 8 and w3 == 2:
                        tensor = x
                    elif f3 == 9 and w3 == 2:
                        meta = x
                if tag is None:
                    continue
                if simple is not None:
                    vals.append((tag, simple))
                elif tensor is not None and (meta is None or _plugin_name(meta) in (None, "scalars")):
                    sv = _tensor_scalar(tensor)
                    if sv is not None:
                        vals.append((tag, sv))
    return step, wall, vals


# ---------------------------------------------------------------- TFRecord 帧
def read_records(path, offset=0):
    """从 offset 起读完整的 TFRecord 记录，返回 ([bytes...], 新偏移)。"""
    out = []
    with open(path, "rb") as f:
        f.seek(offset)
        while True:
            head = f.read(12)
            if len(head) < 12:
                break
            (ln,) = struct.unpack("<Q", head[:8])
            body = f.read(ln + 4)
            if len(body) < ln + 4:
                break
            out.append(body[:ln])
            offset += 12 + ln + 4
    return out, offset


def event_files(d):
    d = Path(d)
    if d.is_file():
        return [d]
    return sorted(p for p in d.rglob("*") if p.is_file() and "tfevents" in p.name)


def read_scalars_file(path, offset=0):
    """返回 ([(step, tag, value)...], 新偏移)。多级目录下的文件，tag 前面加上相对子目录名由调用方决定。"""
    recs, off = read_records(path, offset)
    out = []
    for r in recs:
        try:
            step, _, vals = parse_event(r)
        except (ValueError, IndexError, struct.error):
            continue
        out.extend((step, tag, v) for tag, v in vals)
    return out, off


def read_scalars_dir(d):
    """读目录下全部事件文件的标量。子目录名作为 tag 前缀（SummaryWriter 每个子目录一个 run）。"""
    d = Path(d)
    out = []
    for p in event_files(d):
        sub = p.parent.relative_to(d).as_posix() if d.is_dir() and p.parent != d else ""
        vals, _ = read_scalars_file(p)
        out.extend((s, f"{sub}/{t}" if sub else t, v) for s, t, v in vals)
    return out
