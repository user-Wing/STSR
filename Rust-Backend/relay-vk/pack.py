"""Lossless packing of kopper/RelayVSR 751954dc. No tensor framework required."""
import hashlib
import json
import math
from pathlib import Path
import struct
import sys

HASH = {
    "flash": "7b8b8c99275fd5c4501b0589cc7b4c4506456a5df83160ef4e207e147b30f714",
    "wan": "638acb6a27c17ba87b2e66a1770f17e61a99ad87cfff6fa3d3e05c2d57f2eb98",
}


def pack(source, dest):
    name = source.stem
    target = dest / (name + ".rvk")
    temp = target.with_suffix(".tmp")
    with source.open("rb") as inp:
        if hashlib.file_digest(inp, "sha256").hexdigest() != HASH[name]:
            raise ValueError("Unexpected checkpoint SHA256")
        inp.seek(0)
        n = struct.unpack("<Q", inp.read(8))[0]
        tensors = json.loads(inp.read(n))
        meta = tensors.pop("__metadata__")
        dtype, size = ("BF16", 2) if name == "wan" else ("F32", 4)
        index = dict(model=name, source=HASH[name], config=json.loads(meta["config"]),
                     dtype=dtype, tensors={})
        offset = 0
        for key, t in tensors.items():
            start, end = t["data_offsets"]
            if t["dtype"] != dtype or end - start != math.prod(t["shape"]) * size:
                raise ValueError(key)
            index["tensors"][key] = [offset, t["shape"]]
            offset = (offset + end - start + 255) & ~255
        header = json.dumps(index, separators=(",", ":")).encode()
        base = (16 + len(header) + 255) & ~255
        with temp.open("xb") as out:
            out.write(struct.pack("<8sQ", b"RELAYVK1", len(header)))
            out.write(header)
            for key, t in tensors.items():
                start, end = t["data_offsets"]
                inp.seek(8 + n + start)
                out.seek(base + index["tensors"][key][0])
                out.write(inp.read(end - start))
        with temp.open("rb") as out:
            if out.read(16) != struct.pack("<8sQ", b"RELAYVK1", len(header)) or out.read(len(header)) != header:
                raise ValueError("Index mismatch")
            for key, t in tensors.items():
                start, end = t["data_offsets"]
                inp.seek(8 + n + start)
                out.seek(base + index["tensors"][key][0])
                if inp.read(end - start) != out.read(end - start):
                    raise ValueError(key)
    temp.rename(target)
    with target.open("rb") as f:
        print(target, len(tensors), target.stat().st_size, hashlib.file_digest(f, "sha256").hexdigest())


if __name__ == "__main__":
    pack(Path(sys.argv[1]), Path(sys.argv[2]))
