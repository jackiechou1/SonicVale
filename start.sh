#!/bin/bash

echo "[启动] Index-TTS 服务"

# 路径配置
INDEX_TTS_PATH=/app/index-tts         # 镜像内代码
WORKSPACE_PATH=/workspace             # 宿主机挂载目录
OUTPUT_PATH=$WORKSPACE_PATH/outputs
PROMPT_PATH=$WORKSPACE_PATH/prompts

# 确保运行目录存在
mkdir -p "$PROMPT_PATH" "$OUTPUT_PATH"

# 将/workspace/api.py 复制到/app/index-tts/ 下面，如果存在就覆盖
cp -f "$WORKSPACE_PATH/api.py" "$INDEX_TTS_PATH/"

# 启动服务（按需选择 API 或 WebUI）
echo "[启动] API 服务监听"
# 切换目录
cd "$INDEX_TTS_PATH" || exit 1
# exec uv run webui.py
exec uv run api.py
