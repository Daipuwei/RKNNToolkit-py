# RKNNToolkit-py 运行环境容器启动命令。
#
# 镜像 daipuwei/rknn_model_convert:rknn_toolkit1.7.5_rknn_toolkit2_2.3.2 内含两个 conda 环境：
#   - rknn-toolkit-1.7.5   （Python 3.6，平台 rv1126 / rv1109 / rk1808 / rk3399pro）
#   - rknn-toolkit2-2.3.2  （Python 3.8，平台 rk3588 / rk3576 / rk356x / rv110x）
#
# 注意：不要整文件执行——这是启动命令示例，按需复制其中命令块（见 docker/README.md）。

bash init_docker.sh --port 44877 \
                    --docker_container_name rknn_model_convert \
                    --docker_image_name daipuwei/rknn_model_convert:rknn_toolkit1.7.5_rknn_toolkit2_2.3.2 \
                    --start_cpu_id 0 \
                    --end_cpu_id 31 \
                    --mount "/home:/home,/data:/data"
