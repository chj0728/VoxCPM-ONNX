#!/bin/bash

export VOX_STREAM_EMIT_STEPS=2          # 每 2 个 decode step 尝试输出一次
export VOX_STREAM_LEFT_CONTEXT_STEPS=2  # VAE 左侧上下文
export VOX_STREAM_RIGHT_CONTEXT_STEPS=2 # VAE 右侧 look-ahead
export VOX_STREAM_PACKET_SAMPLES=2048   # 128 ms PCM 网络包，16 kHz

export VOX_OUTPUT_DIR=./outputs
export VOX_SQLITE_PATH=./ref_feats.db
export VOX_DEVICE=cuda
export VOX_DEVICE_ID=0
export VOX_MODELS_DIR=./models/onnx_models
export VOX_TOKENIZER_DIR=./models/onnx_models
# export VOX_MODELS_DIR=./models/onnx_models_processed/onnxslim
# export VOX_TOKENIZER_DIR=./models/onnx_models_processed/onnxslim
export PYTHONPATH=./src

export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=4
export ONNXRUNTIME_SESSION_OPTIONS_INTRA_OP_NUM_THREADS=4

python -m uvicorn src.server.app_demo:app --host 0.0.0.0 --port 9000
