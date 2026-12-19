# T001523 v27 构建与运行结果

- 生成时间：2026-12-05 16:05（Asia/Shanghai）
- 运行机器：三五七 / Windows 11 家庭版（10.0.26300）
- Docker：Docker Desktop 29.10.1（Server: linux / amd64，WSL2 后端）
- 镜像：`t001523:v27`，ID `5a2d6bf3c752`，约 3.09 GB

本目录是按要求依次执行下面三条命令后留下的记录与产物：

```
docker info --format '{{.OSType}}'
docker build -t t001523:v27 .
docker run --rm -v <output-dir>:/output t001523:v27
```

构建在 `T001523_v27_code`（解压自桌面 `T001523_v27_code.zip`）目录下执行；
运行把输出挂载到本机 `<output-dir>`，本目录 `output/` 就是它的完整副本。

---

## 一、命令与输出

### 1. `docker info --format '{{.OSType}}'`

```
linux
```

退出码 0。说明 Docker 引擎运行在 Linux 容器模式（该镜像基于 `python:3.12-slim`，必须是 Linux 容器）。

### 2. `docker build -t t001523:v27 .`

退出码 0，最终输出：

```
#13 naming to docker.io/library/t001523:v27 done
#13 DONE 56.3s
```

完整日志见 `02_docker_build.log`。要点：

| 阶段 | 内容 | 结果 |
|---|---|---|
| 拉基础镜像 | `python:3.12-slim` | 命中（本地已有） |
| 安装系统依赖 | wine / wine64 / wine32:i386 / xvfb / util-linux | 408 MB，383 个新包 |
| Python 依赖 | numpy 2.5.5 | 安装成功 |
| 收尾校验 | `test -f data/official/serve.exe`、`command -v setsid` | 通过 |

首次构建整体耗时约 5 分钟（其中下载 408 MB 依赖约 3 分钟），镜像大小 3.09 GB。

### 3. `docker run --rm -v <output-dir>:/output t001523:v27`

退出码 0，输出见 `03_docker_run.log`。结尾：

```
[client] 完成：5 包 / 3596 圈 / 908636 个输入点 / 908636 个输出点
[demo] 收发完成：5 包 / 3596 圈 / 908636 个输出点
[demo] 服务端结果与逐圈记录检查通过。
```

---

## 二、运行结果

`output/run_summary.json`：

```
status        : success
packages      : 5
circles       : 3596
tracks        : 908636
wall_seconds  : 788.802
```

按包明细：

| 数据包 | 圈数 | 输出航迹 |
|---|---:|---:|
| train_001.dat | 720 | 219,111 |
| train_002.dat | 719 | 170,826 |
| train_003.dat | 719 | 177,088 |
| train_004.dat | 719 | 180,209 |
| train_005.dat | 719 | 161,402 |
| **合计** | **3596** | **908,636** |

即平均每圈输出约 252.7 条航迹，输入点与输出点数量完全相等（全量上报，无丢点）。

---

## 三、目录内容

```
T001523_v27_运行结果/
├─ README.md                本说明
├─ 01_docker_info.txt       命令 1 的记录
├─ 02_docker_build.log      命令 2 的完整构建日志
├─ 03_docker_run.log        命令 3 的完整运行日志
├─ docker_and_image.txt     docker 版本、镜像 ID/大小/入口
└─ output/                  容器输出（<output-dir> 的完整副本）
   ├─ run_summary.json      本次运行汇总
   ├─ train_001.dat … train_005.dat      五包航迹结果（官方加密格式）
   ├─ train_001_rt.dat … train_005_rt.dat 逐包耗时记录
   └─ logs/
      ├─ server.log         serve.exe 逐圈日志
      ├─ serve-config.json  serve.exe 启动参数
      └─ exe-runtime.log    wine/xvfb 启动记录
```

`*.dat` 是 serve.exe 生成的官方加密结果包，需用评测平台的 serve.exe 校验，
不能用文本编辑器直接查看；`run_summary.json` 与 `logs/` 是明文，可直接阅读。

---

## 四、复现方法

在任意装有 Docker 的机器上：

```bash
# 1. 解压代码包，进入含 Dockerfile 的目录
cd T001523_v27_code

# 2. 构建（首次约 5 分钟，需能访问 docker.io 与 deb.debian.org）
docker build -t t001523:v27 .

# 3. 运行（输出目录必须为空或不存在）
docker run --rm -v /path/to/empty_out:/output t001523:v27
```

Windows 下把 `/path/to/empty_out` 换成 `<output-dir>` 这类路径即可。

---

## 五、环境备注

1. **Docker Hub 需要代理**：本机直连 `registry-1.docker.io` 超时，已在 Docker Desktop
   中配置 `127.0.0.1:7897` 的 HTTP 代理用于拉取基础镜像；容器内没有注入代理变量，
   `deb.debian.org` 与 PyPI 走直连。
2. **WSL2 前提**：Windows 11 家庭版无 Hyper-V，Docker Desktop 使用 WSL2 后端，
   已安装 WSL 3.0.1（内核 6.18.40.1）并启用 `VirtualMachinePlatform`。
3. **输出目录约束**：程序要求 `/output` 为空目录，重复运行前需先清空。
4. 程序在容器内通过 wine + xvfb 运行官方的 Windows 版 `serve.exe`，
   因此容器启动时会有几秒的 Xvfb/Wine 初始化，属正常现象。
