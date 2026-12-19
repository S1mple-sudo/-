"""一键修复 model_association 导入错误（No module named 'model_association.bert_based'）。

用法（在训练包根目录 B02_Train/ 下）：
    python tools\\fix_env.py            # 清理 + 以 editable 方式重装 + 验证
    python tools\\fix_env.py --check    # 只诊断，不改动

原理：这个报错说明 site-packages 里那份 model_association 的 __init__.py
去 import 了 bert_based —— 也就是装进去的根本不是 houyi/model_association
（那份 __init__.py 只 import ._version），而是 point_cc/model 之类的内容。
所以做法是：把装错的那份彻底清掉，再从正确目录重装。
"""
import glob
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_PKG = os.path.join(ROOT, "houyi", "model_association")
EXPECTED_SUFFIX = os.path.join("src", "model_association")


def sp_dirs():
    paths = set()
    try:
        import sysconfig
        paths.add(sysconfig.get_paths()["purelib"])
        paths.add(sysconfig.get_paths()["platlib"])
    except Exception:
        pass
    for p in sys.path:
        if p and os.path.isdir(p) and ("site-packages" in p or "dist-packages" in p):
            paths.add(p)
    return sorted(paths)


def prob():
    """当前 model_association 解析到哪里 / 为什么失败。"""
    for mod in ("model_association",
                "model_association.point_cc.train_model",
                "model_association.point_cc.model.bert_based"):
        try:
            m = __import__(mod, fromlist=["__file__"])
            print("  [OK]   %-45s -> %s" % (mod, getattr(m, "__file__", "?")))
        except Exception as exc:  # noqa: BLE001
            print("  [FAIL] %-45s -> %s: %s" % (mod, type(exc).__name__, exc))


def leftovers():
    found = []
    for sp in sp_dirs():
        pats = [
            os.path.join(sp, "model_association"),
            os.path.join(sp, "model_association-*"),
            os.path.join(sp, "model_association*.dist-info"),
            os.path.join(sp, "model_association*.egg-info"),
            os.path.join(sp, "__editable__*model_association*"),
            os.path.join(sp, "__editable___model_association*"),
            os.path.join(sp, "*.pth"),
        ]
        for pat in pats:
            for p in glob.glob(pat):
                if pat.endswith("*.pth"):
                    try:
                        with open(p, "r", encoding="utf-8", errors="ignore") as f:
                            if "model_association" not in f.read():
                                continue
                    except Exception:
                        continue
                found.append(p)
    return sorted(set(found))


def purge(paths):
    for p in paths:
        try:
            if os.path.isdir(p):
                shutil.rmtree(p)
            else:
                os.remove(p)
            print("  [DEL] ", p)
        except Exception as exc:  # noqa: BLE001
            print("  [WARN] 删不掉 %s (%s)，请手动删除（可能需要管理员权限/关闭编辑器）" % (p, exc))


def main():
    check_only = "--check" in sys.argv
    print("训练包根目录:", ROOT)
    print("Python:", sys.version.split()[0])
    print("sys.executable:", sys.executable)

    print("\n[1] 当前状态")
    prob()

    print("\n[2] site-packages 里的相关残留")
    found = leftovers()
    for p in found:
        print("  ", p)
    if not found:
        print("  (无)")

    if check_only:
        print("\n--check 模式，未做任何修改。")
        return 0

    print("\n[3] 卸载并清理")
    subprocess.call([sys.executable, "-m", "pip", "uninstall", "-y", "model_association"])
    purge(found)
    # 清掉已加载的旧模块，避免本进程继续用坏的那份
    for name in list(sys.modules):
        if name == "model_association" or name.startswith("model_association."):
            del sys.modules[name]

    if not os.path.isdir(SRC_PKG):
        print("\n[FAIL] 找不到源码目录:", SRC_PKG)
        print("       训练包解压不完整，请重新解压 B02_Houyi_TrainPack.zip，或确认 houyi/model_association 存在。")
        return 1

    print("\n[4] editable 安装:", SRC_PKG)
    cmd = [sys.executable, "-m", "pip", "install", "-e", SRC_PKG, "--no-deps", "--no-build-isolation"]
    print("  ", " ".join(cmd))
    rc = subprocess.call(cmd)
    if rc != 0:
        print("  [WARN] editable 安装失败（退出码 %d）。可以改用 PYTHONPATH 方案：" % rc)
        print("         set PYTHONPATH=%s" % os.path.join(SRC_PKG, "src"))
        print("         然后在 B02_Train 下直接运行 python -m model_association.point_cc.train_model ...")
        return 1

    print("\n[5] 验证")
    code = (
        "import model_association, sys;"
        "print('pkg   :', model_association.__file__);"
        "import model_association.point_cc.train_model as t;"
        "print('train :', t.__file__);"
        "import model_association.point_cc.model.bert_based as b;"
        "print('bert  :', b.__file__);"
    )
    rc = subprocess.call([sys.executable, "-c", code])
    if rc != 0:
        print("\n[FAIL] 仍然导入失败。请把上面 [5] 的完整输出发给我。")
        return 1

    print("\n[6] 路径检查")
    out = subprocess.check_output(
        [sys.executable, "-c",
         "import model_association.point_cc.model.bert_based as b;print(b.__file__)"],
        text=True,
    ).strip()
    ok = EXPECTED_SUFFIX.replace("\\", os.sep) in out
    print("  bert_based ->", out)
    print("  " + ("[OK] 路径正确" if ok else "[WARN] 路径不含 src/model_association —— 可能还有别的同名包抢先，把上面这行发给我"))
    print("\n修复完成，接着跑： python tools\\check_env.py")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
