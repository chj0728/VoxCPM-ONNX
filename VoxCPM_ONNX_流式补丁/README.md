# VoxCPM ONNX 真流式补丁

本补丁把实际执行链路改为：

`prefill -> 每个 voxcpm_decode_step.onnx -> 累积少量 latent -> VAE 解码窗口 -> 立即发送 f32le PCM`

不是“先生成完整 WAV，再按字节切块”。

## 覆盖文件

```bash
cp onnx_infer/infer_loop.py /你的项目/onnx_infer/infer_loop.py
cp onnx_infer/vae.py        /你的项目/onnx_infer/vae.py
cp app_demo.py              /你的项目/app_demo.py
```

或在项目根目录应用 unified diff：

```bash
patch -p1 < voxcpm_streaming.patch
```

## 默认延迟 / 质量参数

默认值（单位是 `decode step`，一个 step 通常是 `patch_size=2` 个 latent）：

```bash
export VOX_STREAM_EMIT_STEPS=2          # 每 2 个 decode step 尝试输出一次
export VOX_STREAM_LEFT_CONTEXT_STEPS=2  # VAE 左侧上下文
export VOX_STREAM_RIGHT_CONTEXT_STEPS=2 # VAE 右侧 look-ahead
export VOX_STREAM_PACKET_SAMPLES=2048   # 128 ms PCM 网络包，16 kHz
```

首包最早在 `prefill + (EMIT_STEPS + RIGHT_CONTEXT_STEPS)` 个 decode step 后产生。
上面默认约为 4 个 step 的生成量；右侧上下文能抑制 VAE 分块接缝。

低延迟优先可试：

```bash
export VOX_STREAM_EMIT_STEPS=1
export VOX_STREAM_LEFT_CONTEXT_STEPS=1
export VOX_STREAM_RIGHT_CONTEXT_STEPS=1
```

若出现周期性爆音、接缝或音色在分块处突变，逐步将 `LEFT/RIGHT_CONTEXT_STEPS`
增加到 3 或 4；不要只把网络包调小，因为那不会降低模型首包延迟。

## 接口与数据格式

`GET/POST /tts/stream` 返回单声道 `float32 little-endian PCM`：

- `X-Audio-Format: f32le`
- `X-Audio-Sample-Rate: 16000`
- `X-Audio-Channels: 1`

WebSocket `/ws/tts` 先返回一个 JSON `start` 事件，随后是二进制 PCM 帧，结束时发送 `{"event":"done"}`。

## 反向代理

Nginx 必须禁用缓冲，否则服务器已经逐块 yield，客户端仍可能最后才收到：

```nginx
location /tts/stream {
    proxy_pass http://127.0.0.1:8000;
    proxy_http_version 1.1;
    proxy_buffering off;
    proxy_request_buffering off;
    proxy_cache off;
    chunked_transfer_encoding on;
    proxy_read_timeout 3600s;
}

location /ws/tts {
    proxy_pass http://127.0.0.1:8000;
    proxy_http_version 1.1;
    proxy_set_header Upgrade $http_upgrade;
    proxy_set_header Connection "upgrade";
    proxy_read_timeout 3600s;
}
```

## 上线前验证

1. 同一段文字用 `/tts` 与 `/tts/stream` 生成；后者拼接全部 PCM 后转 WAV。
2. 听每个约 160 ms / 320 ms 边界有无 click。
3. 记录从 HTTP 请求发出到第一个 body chunk 的时间（TTFA）。
4. 先调 `EMIT_STEPS`，再调 VAE context；不要修改 `STREAM_PACKET_SAMPLES` 来判断模型首包延迟。

说明：此补丁无法让 ONNX Runtime 从**单次** `session.run()` 的中间算子吐出数据。
它利用了当前已有的 `voxcpm_decode_step.onnx` 单步图，在 step 与 step 之间回调；这正是
VoxCPM 当前导出结构可以实现的最细粒度流式点。

## supervisor 管理

```bash
# 安装supervisor
sudo apt-get install supervisor

# 创建supervisor配置文件
sudo vim /etc/supervisor/conf.d/voxcpm_onnx_server.conf

# 在配置文件中添加以下内容
[program:voxcpm_onnx_server]
directory={VoxCPM-ONNX工作目录}
command=bash -c "source venv/bin/activate && ./run.sh"
autostart=true
autorestart=true
stderr_logfile=/var/log/voxcpm_onnx_server.err.log
stdout_logfile=/var/log/voxcpm_onnx_server.out.log 
```

## 重新加载supervisor配置

- `sudo supervisorctl update`: 会重载配置文件，通常用于配置文件变更后。对于新增的程序，会自动启动；对于已移除的程序，会停止。配置未变动的程序默认不受影响。

- `sudo supervisorctl reload`: 会重启 Supervisor 主管的所有程序。

- `sudo supervisorctl status`: 查看管理的所有进程状态
