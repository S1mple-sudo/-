"""校验/修复训练包解压结果，对照 zip 里的 CRC 逐文件检查。

用法（在训练包根目录 B02_Train/ 下）：
    python tools\\verify_pack.py --zip ..\\B02_Houyi_TrainPack.zip            # 只报告
    python tools\\verify_pack.py --zip ..\\B02_Houyi_TrainPack.zip --repair   # 用 zip 里的原始内容覆盖坏文件

背景：包里同名的文件很多（data.py / config.py / utils.py / __init__.py 各有多份），
某些解压工具或多次覆盖解压会把内容串到错误路径上，例如
src\\model_association\\__init__.py 变成 point_cc\\model\\__init__.py 的内容，
于是 import model_association 时就去 import .bert_based，报
"No module named 'model_association.bert_based'"。
"""
import argparse
import os
import sys
import zipfile

PREFIX = "B02_Train/"


def crc_of_file(path, chunk=1 << 20):
    import zlib
    c = 0
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            c = zlib.crc32(b, c)
    return c & 0xFFFFFFFF


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True, help="训练包 zip 路径")
    ap.add_argument("--dir", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    help="解压出来的 B02_Train 目录（默认脚本上一级）")
    ap.add_argument("--repair", action="store_true", help="用 zip 内容覆盖不匹配/缺失的文件")
    args = ap.parse_args()

    if not os.path.isfile(args.zip):
        print("[FAIL] 找不到 zip:", args.zip)
        return 1
    root = os.path.abspath(args.dir)
    print("解压目录:", root)
    print("对照 zip:", args.zip)

    bad, miss, ok = [], [], 0
    with zipfile.ZipFile(args.zip) as z:
        names = [n for n in z.namelist() if n.startswith(PREFIX) and not n.endswith("/")]
        for n in names:
            rel = n[len(PREFIX):]
            p = os.path.join(root, rel.replace("/", os.sep))
            if not os.path.isfile(p):
                miss.append(rel)
                continue
            info = z.getinfo(n)
            if os.path.getsize(p) != info.file_size:
                bad.append((rel, "size %d != %d" % (os.path.getsize(p), info.file_size)))
                continue
            if crc_of_file(p) != info.CRC:
                bad.append((rel, "CRC 不符"))
                continue
            ok += 1

    print("\n文件总数 %d | OK %d | 内容不符 %d | 缺失 %d" % (len(names), ok, len(bad), len(miss)))

    if bad:
        print("\n-- 内容不符（这些最危险，会以错误内容运行）--")
        for rel, why in bad:
            print("  [BAD]  %-80s %s" % (rel, why))
    if miss:
        print("\n-- 缺失 --")
        for rel in miss[:40]:
            print("  [MISS] " + rel)
        if len(miss) > 40:
            print("  ... 还有 %d 个" % (len(miss) - 40))

    if not args.repair:
        if bad or miss:
            print("\n加 --repair 用 zip 里的原始文件覆盖修复。")
        return 0 if not (bad or miss) else 2

    fixed = 0
    with zipfile.ZipFile(args.zip) as z:
        for rel in [b[0] for b in bad] + miss:
            n = PREFIX + rel
            p = os.path.join(root, rel.replace("/", os.sep))
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with z.open(n) as src, open(p, "wb") as dst:
                dst.write(src.read())
            fixed += 1
            print("  [FIX] " + rel)
    print("\n修复 %d 个文件。接着跑： python tools\\check_env.py" % fixed)
    return 0


if __name__ == "__main__":
    sys.exit(main())
