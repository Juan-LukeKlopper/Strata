"""Write a synthetic Pixtral projector and RGB image to an empty test directory."""
import math
from pathlib import Path
import struct
import sys


def fixture(dest):
    def string(text):
        return struct.pack("<Q", len(text)) + text.encode()

    meta = {"general.architecture": "clip", "clip.projector_type": "pixtral",
            "clip.vision.patch_size": 1, "clip.vision.embedding_length": 4,
            "clip.vision.feed_forward_length": 4, "clip.vision.block_count": 1,
            "clip.vision.attention.head_count": 1}
    tensors = [("v.patch_embd.weight", (1, 1, 3, 4), .5),
               ("v.pre_ln.weight", (4,), 1),
               ("mm.input_norm.weight", (4,), 1),
               ("mm.patch_merger.weight", (16, 4), .0625),
               ("mm.1.weight", (4, 3072), .25),
               ("mm.2.weight", (3072, 3072), 0),
               ("v.token_embd.img_break", (3072,), -1)]
    for key in ("ln1", "attn_q", "attn_k", "attn_v", "attn_out", "ln2",
                "ffn_gate", "ffn_up", "ffn_down"):
        norm = key.startswith("ln")
        tensors.append(("v.blk.0." + key + ".weight", (4,) if norm else (4, 4), int(norm)))
    data = bytearray()
    with (dest / "test.gguf").open("xb") as out:
        out.write(struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(meta)))
        for key, value in meta.items():
            out.write(string(key))
            if isinstance(value, str):
                out.write(struct.pack("<I", 8) + string(value))
            else:
                out.write(struct.pack("<II", 4, value))
        for key, shape, value in tensors:
            half = int(len(shape) > 1)
            out.write(string(key) + struct.pack("<I", len(shape)))
            out.write(struct.pack("<" + "Q" * len(shape), *shape))
            out.write(struct.pack("<IQ", half, len(data)))
            start = len(data)
            data.extend(struct.pack("<e" if half else "<f", value) * math.prod(shape))
            if key == "mm.2.weight":
                for i in range(3072):
                    struct.pack_into("<e", data, start + 2 * 3073 * i, 1.)
            data.extend(bytes(-len(data) % 32))
        out.write(bytes(-out.tell() % 32))
        out.write(data)
    with (dest / "test.ppm").open("xb") as out:
        out.write(b"P6\n# white\n2 4\n255\n" + bytes([255]) * 24)


if __name__ == "__main__":
    if sys.argv[1] == "--test":
        import subprocess
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            fixture(dest)
            subprocess.run([sys.argv[2], dest / "test.gguf", dest / "test.ppm"], check=True)
    else:
        fixture(Path(sys.argv[1]))
