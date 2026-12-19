"""训练机环境自检：torch / CUDA / 显存 / 依赖 / 数据集 / 配置文件是否与 HDF5 匹配。

用法（在训练包根目录 B02_Train/ 下）：
    python tools\\check_env.py
"""
import json
import os
import shutil
import sys

OK, BAD, WARN, INFO = "[OK]  ", "[FAIL]", "[WARN]", "[INFO]"

EXPECTED_SAMPLE_LEN = 2000


def _sample_len(cfg):
    """collected_data_config.json 的真正结构是 {configs: {"0": {...}}, ...}。"""
    if not isinstance(cfg, dict):
        return None
    if "sample_len" in cfg:
        return cfg["sample_len"]
    for key in ("configs",):
        block = cfg.get(key)
        if isinstance(block, dict):
            for v in block.values():
                if isinstance(v, dict) and "sample_len" in v:
                    return v["sample_len"]
    dc = cfg.get("default_config")
    if isinstance(dc, dict):
        return dc.get("sample_len")
    return None


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    print("训练包根目录:", root)
    print("Python:", sys.version.split()[0], "|", sys.executable)

    fails = 0
    warns = 0

    try:
        import torch
    except Exception as exc:  # noqa: BLE001
        print(BAD, "torch 未安装:", exc)
        print("      pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128")
        return 1

    print(OK, "torch", torch.__version__)
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        total = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
        print(OK, "CUDA", torch.version.cuda, "|", name, "| 显存 %.1f GB" % total)
        if total < 11.0:
            print(WARN, "显存不足 11 GB，batch=1 也可能 OOM，见 README 第 5 节")
            warns += 1
    else:
        print(BAD, "CUDA 不可用 —— 训练代码默认 cuda=True，会直接失败")
        fails += 1

    for mod in ("transformers", "peft", "h5py", "numpy", "numba", "scipy", "typer", "pydantic"):
        try:
            m = __import__(mod)
            print(OK, mod, getattr(m, "__version__", "?"))
        except Exception as exc:  # noqa: BLE001
            print(BAD, mod, "缺失:", exc)
            fails += 1

    # route_tools / model_association 必须已安装（不是我随便 import 试试）
    for mod in ("route_tools", "model_association"):
        try:
            m = __import__(mod)
            print(OK, mod, "已安装 ->", getattr(m, "__file__", "?"))
        except Exception as exc:  # noqa: BLE001
            print(BAD, mod, "缺失:", exc)
            print("      cd houyi/model_association 然后： pip install -e .")
            fails += 1

    # 训练真正要用的模块路径（很多人卡在这一步）
    for mod in ("model_association.point_cc.train_model",
                "model_association.point_cc.model.bert_based"):
        try:
            __import__(mod)
            print(OK, mod, "可导入")
        except Exception as exc:  # noqa: BLE001
            print(BAD, mod, "导入失败:", exc)
            if "bert_base" in mod or "bert_based" in mod:
                print("      注意：模块名是 bert_based（带 d）。如果报 model_association.bert_base，")
                print("      说明 model_association 解析到了 houyi/HouyiBypassV2/code 下的同名包，")
                print("      不要在那个目录里运行，先 pip install -e houyi/model_association。")
            fails += 1

    ds = os.path.join(root, "dataset")
    for name in ("train.hdf5", "validate.hdf5", "test.hdf5", "collected_data_config.json"):
        p = os.path.join(ds, name)
        if os.path.isfile(p):
            print(OK, name, "%.1f MB" % (os.path.getsize(p) / 1024 ** 2))
        else:
            print(BAD, name, "缺失（必须在 dataset/ 下）")
            fails += 1

    cfg_path = os.path.join(ds, "collected_data_config.json")
    if os.path.isfile(cfg_path):
        with open(cfg_path, encoding="utf-8") as f:
            cfg = json.load(f)
        sl = _sample_len(cfg)
        print(OK if sl == EXPECTED_SAMPLE_LEN else BAD,
              "collected_data_config.json: sample_len=%s（应为 %d）" % (sl, EXPECTED_SAMPLE_LEN))
        if sl != EXPECTED_SAMPLE_LEN:
            fails += 1

    # 推理用的 data_config（部署时才需要，训练不读它）
    for p in (os.path.join(root, "configs", "data_config_2000.json"),
              os.path.join(root, "houyi", "model_association", "src", "model_association",
                           "point_cc", "data_config.json")):
        if os.path.isfile(p):
            with open(p, encoding="utf-8") as f:
                d = json.load(f)
            sl = d.get("sample_len")
            tag = OK if sl == EXPECTED_SAMPLE_LEN else INFO
            print(tag, os.path.relpath(p, root), "sample_len=%s" % sl)

    try:
        import h5py

        with h5py.File(os.path.join(ds, "train.hdf5"), "r") as f:
            for k in f.keys():
                print(OK, "hdf5", k, f[k].shape, f[k].dtype)
    except Exception as exc:  # noqa: BLE001
        print(WARN, "hdf5 读取失败:", exc)
        warns += 1

    free = shutil.disk_usage(root).free / 1024 ** 3
    print(OK if free > 20 else WARN, "剩余磁盘 %.0f GB（训练输出+缓存建议 ≥20 GB）" % free)

    print()
    if fails:
        print("有 %d 项未通过，先按上面的提示修完再开训。" % fails)
        return 1
    print("环境自检通过，可以按 README 第 4 节开训。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
