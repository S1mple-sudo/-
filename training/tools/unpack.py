"""B02 训练包解压器：边解压边校验 CRC，防止出现"解压串位"的坏包。

用法：
    python unpack.py B02_Houyi_TrainPack_v2.zip -d E:\\           # 解压到 E:\B02_Train
    python unpack.py B02_Houyi_TrainPack_v2.zip -d E:\\ --check   # 只校验不写盘

为什么不用资源管理器/7-Zip 双击解压：包里同名文件很多（__init__.py、data.py、
config.py、utils.py 各有多份），某些工具或"反复覆盖解压"会把内容写到错误路径，
例如 src\\model_association\\__init__.py 变成 point_cc\\model\\__init__.py 的内容，
运行时表现为 No module named 'model_association.bert_based'。本脚本逐条读、逐条校验。
"""
import argparse
import os
import sys
import zipfile
import zlib

CHUNK = 1 << 20


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("zip_path")
    ap.add_argument("-d", "--dest", default="./", help="解压到哪个目录（默认当前目录）")
    ap.add_argument("--check", action="store_true", help="只校验，不写盘")
    args = ap.parse_args()

    zp = os.path.abspath(args.zip_path)
    if not os.path.isfile(zp):
        print("[FAIL] 找不到压缩包:", zp)
        return 1
    print("压缩包:", zp, "(%.1f MB)" % (os.path.getsize(zp) / 1024 ** 2))
    dest = os.path.abspath(args.dest)
    print("目标目录:", dest, "(只校验)" if args.check else "")

    bad = []
    total_files = 0
    total_bytes = 0
    with zipfile.ZipFile(zp) as z:
        entries = [i for i in z.infolist() if not i.is_dir()]
        print("条目数: %d, 解压后约 %.0f MB" % (len(entries), sum(i.file_size for i in entries) / 1024 ** 2))
        for idx, info in enumerate(entries, 1):
            data = z.read(info.filename)
            crc = zlib.crc32(data) & 0xFFFFFFFF
            if crc != info.CRC or len(data) != info.file_size:
                bad.append(info.filename)
                print("  [BAD] %s (CRC/大小不符)" % info.filename)
                continue
            total_files += 1
            total_bytes += len(data)
            if not args.check:
                out = os.path.join(dest, info.filename.replace("/", os.sep))
                os.makedirs(os.path.dirname(out), exist_ok=True)
                with open(out, "wb") as f:
                    f.write(data)
            if idx % 10 == 0 or idx == len(entries):
                print("  进度 %d/%d" % (idx, len(entries)), end="\r", flush=True)

    print()
    if bad:
        print("\n[FAIL] %d 个条目校验失败：压缩包本身损坏，请重新传输后再试。" % len(bad))
        return 2
    print("[OK] 全部 %d 个文件校验通过，共 %.1f MB%s"
          % (total_files, total_bytes / 1024 ** 2, "（只校验，未写盘）" if args.check else ""))
    if not args.check:
        print("\n下一步：")
        print("  cd %s\\B02_Train" % dest.rstrip("\\/"))
        print("  打开 操作步骤.md 从「第 3 步：装环境」继续")
    return 0


if __name__ == "__main__":
    sys.exit(main())
