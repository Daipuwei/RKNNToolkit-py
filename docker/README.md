# Docker 环境说明

本目录提供 RKNNToolkit-py 运行容器的初始化脚本与启动命令。
使用流程三步走：**拉取镜像 → init_docker.sh 启动容器 → SSH 连接容器**。

## 1. 目录结构

| 文件 | 说明 |
|---|---|
| `init_docker.sh` | 容器初始化脚本（通用）：解析参数 → 删除同名旧容器 → 按 CPU 核/挂载配置启动容器 → 校验 SSH 就绪 |
| `entrypoint.sh` | 容器 entrypoint（自动挂载到容器 `/entrypoint.sh`）：缺则装 openssh-server、允许 root 密码登录、`sshd -D` 前台运行作为主进程 |
| `run.sh` | RKNNToolkit-py 运行容器的启动命令（含镜像与 conda 环境说明） |
| `README.md` | 本文档 |

## 2. 前置要求

- 宿主机已安装 Docker（≥ 19.03），当前用户有 docker 权限（`docker ps` 可执行）；
- RKNN 模型转换在 **x86 CPU** 上完成，**无需 GPU**。

## 3. 拉取镜像

```bash
docker pull daipuwei/rknn_model_convert:rknn_toolkit1.7.5_rknn_toolkit2_2.3.2
```

> 不手动拉取也可以——`init_docker.sh` 启动时若本地无镜像会自动拉取，但手动拉取更可控。

## 4. 启动容器

命令与 `run.sh` 一致：

```bash
cd RKNNToolkit-py/docker

bash init_docker.sh --port 44877 \
                    --docker_container_name rknn_model_convert \
                    --docker_image_name daipuwei/rknn_model_convert:rknn_toolkit1.7.5_rknn_toolkit2_2.3.2 \
                    --start_cpu_id 0 \
                    --end_cpu_id 31 \
                    --mount "/home:/home,/data:/data"
```

参数说明（完整见 `init_docker.sh --help`）：

| 参数 | 必填 | 说明 |
|---|---|---|
| `--port` | 是 | 容器 SSH 端口（`-p <端口>:22`；之后 `ssh -p <端口>` 连接） |
| `--docker_container_name` | 是 | 容器名（启动前删除同名旧容器后重建） |
| `--docker_image_name` | 是 | 镜像名 |
| `--start_cpu_id` / `--end_cpu_id` | 否 | CPU 亲和性核区间；不传 = 全部核 |
| `--mount` | 否 | 自定义挂载，逗号分隔 `宿主机路径:容器路径`（`/home:/home` 为固定挂载） |

## 5. 连接容器

```bash
ssh root@127.0.0.1 -p 44877
```

容器内 sshd 由 entrypoint 前台启动，脚本启动后自动校验就绪。

## 6. 容器内环境

镜像预置两个 conda 环境（分别对应 RKNN Toolkit 两个大版本，**不可共存于同一环境**）：

| conda 环境 | Python | 目标平台 |
|---|---|---|
| `rknn-toolkit-1.7.5` | 3.6 | rv1126 / rv1109 / rk1808 / rk3399pro |
| `rknn-toolkit2-2.3.2` | 3.8 | rk3588 / rk3576 / rk356x / rv110x |

激活方式：

```bash
source /root/miniconda3/etc/profile.d/conda.sh
conda activate rknn-toolkit2-2.3.2    # 或 rknn-toolkit-1.7.5
```

转换/诊断脚本通过 `--toolkit` 参数（或自动检测）定位当前环境的 rknn 包版本。
项目代码（RKNNToolkit-py）与量化数据集经 `/home:/home`、`/data:/data` 挂载在容器内同路径可见。

## 7. 常见问题

| 现象 | 原因与处置 |
|---|---|
| docker pull 超时/极慢 | 配置国内镜像加速器（`/etc/docker/daemon.json` 的 `registry-mirrors`） |
| ssh 连接被拒 | 容器未启动或端口未生效，`docker ps` / `docker port rknn_model_convert` 排查 |
| `ImportError: No module named rknn` | 未激活对应 conda 环境，见第 6 节 |
| 平台报「与 RKNN Toolkit X.x 不匹配」 | 平台与 toolkit 版本不对应（rv1126 属 1.x、rk3588 属 2.x），激活正确的 conda 环境 |

环境安装与常见问题（rknn 包安装、平台×dtype 约束等）详见
**[INSTALL.md](../docs/INSTALL.md)**。
