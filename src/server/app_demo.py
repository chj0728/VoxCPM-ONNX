import asyncio
import json
import os
import queue
import shutil
import threading
import time
from pathlib import Path
from typing import Iterator, Optional, Tuple

import ffmpeg
import numpy as np
import soundfile as sf
from fastapi import (
    FastAPI,
    File,
    Form,
    HTTPException,
    Response,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from onnx_infer.constants import MAX_THREADS, SAMPLE_RATE
from onnx_infer.infer_loop import iter_inference_steps, run_inference
from onnx_infer.inputs import build_inputs, build_inputs_with_patches
from onnx_infer.runtime import (
    configure_providers,
    create_run_options,
    create_session,
    create_session_options,
    get_device_info_from_providers,
)
from onnx_infer.store import load_ref_features, save_ref_features
from onnx_infer.tokenize import load_tokenizer
from onnx_infer.vae import (
    LatentAudioStreamDecoder,
    decode_audio,
    encode_audio_to_patches,
)


class TTSRequest(BaseModel):
    # OpenAI 兼容字段
    model: str = "voxcpm-onnx"
    input: str
    voice: str = "default"
    response_format: str = "mp3"
    speed: float = 1.0
    feat_id: Optional[str] = None
    prompt_audio_path: Optional[str] = None
    prompt_text: Optional[str] = None
    min_len: int = 2
    max_len: int = 2000
    cfg_value: float = 2.0


app = FastAPI(title="VoxCPM ONNX TTS Service")


class TTSState:
    def __init__(self):
        self.initialized = False
        self.tokenizer = None
        self.prefill_sess = None
        self.decode_sess = None
        self.vae_enc_sess = None
        self.vae_dec_sess = None
        self.providers = None
        self.provider_options = None
        self.session_opts = None
        self.run_opts = None
        self.patch_size = 2
        self.device_type = "cpu"
        self.device_id = 0
        self.models_dir = None
        self.tokenizer_dir = None
        self.sqlite_path: Optional[str] = None

    def init(
        self,
        models_dir: str,
        tokenizer_dir: str,
        device: str,
        device_id: int,
        optimize: bool,
        max_threads: int,
        dtype: str,
        sqlite_path: str,
    ):
        if self.initialized:
            return
        self.models_dir = models_dir
        self.tokenizer_dir = tokenizer_dir
        self.sqlite_path = sqlite_path
        self.tokenizer = load_tokenizer(tokenizer_dir)
        self.providers, self.provider_options = configure_providers(
            device, max_threads, device_id
        )
        self.session_opts = create_session_options(max_threads, optimize)
        self.run_opts = create_run_options()
        self.prefill_sess = create_session(
            os.path.join(models_dir, "voxcpm_prefill.onnx"),
            self.session_opts,
            self.providers,
            self.provider_options,
        )
        self.decode_sess = create_session(
            os.path.join(models_dir, "voxcpm_decode_step.onnx"),
            self.session_opts,
            self.providers,
            self.provider_options,
        )
        self.vae_enc_sess = create_session(
            os.path.join(models_dir, "audio_vae_encoder.onnx"),
            self.session_opts,
            self.providers,
            self.provider_options,
        )
        self.vae_dec_sess = create_session(
            os.path.join(models_dir, "audio_vae_decoder.onnx"),
            self.session_opts,
            self.providers,
            self.provider_options,
        )

        try:
            with open(os.path.join(models_dir, "config.json"), "r") as f:
                cfg = json.load(f)
                self.patch_size = int(cfg.get("patch_size", 2))
        except Exception:
            self.patch_size = 2

        self.device_type, self.device_id = get_device_info_from_providers(
            self.providers, device_id
        )
        self.initialized = True


state = TTSState()

DEFAULT_MODELS_DIR = os.environ.get("VOX_MODELS_DIR", "/root/code/VoxCPM/onnx_models")
DEFAULT_TOKENIZER_DIR = os.environ.get("VOX_TOKENIZER_DIR", DEFAULT_MODELS_DIR)
DEFAULT_DEVICE = os.environ.get("VOX_DEVICE", "cuda")
DEFAULT_DEVICE_ID = int(os.environ.get("VOX_DEVICE_ID", "0"))
DEFAULT_OPTIMIZE = os.environ.get("VOX_OPTIMIZE", "1").lower() in ("1", "true", "yes")
DEFAULT_DTYPE = os.environ.get("VOX_DTYPE", "fp32")
DEFAULT_SQLITE_PATH = os.environ.get("VOX_SQLITE_PATH", "/tmp/voxcpm_ref.db")

# Stream is raw mono float32 PCM (f32le), 16 kHz.
# One latent frame corresponds to 640 samples (= 40 ms), and one decode step
# currently produces patch_size (=2) latent frames.
STREAM_PACKET_SAMPLES = max(
    256, int(os.environ.get("VOX_STREAM_PACKET_SAMPLES", "2048"))
)
STREAM_EMIT_STEPS = max(1, int(os.environ.get("VOX_STREAM_EMIT_STEPS", "2")))
# Keep a little latent look-ahead to avoid VAE convolution boundary artefacts.
# Set VOX_STREAM_RIGHT_CONTEXT_STEPS=0 only after verifying that the VAE decoder
# is causal or that chunk boundaries are artifact-free.
STREAM_LEFT_CONTEXT_STEPS = max(
    0, int(os.environ.get("VOX_STREAM_LEFT_CONTEXT_STEPS", "2"))
)
STREAM_RIGHT_CONTEXT_STEPS = max(
    0, int(os.environ.get("VOX_STREAM_RIGHT_CONTEXT_STEPS", "2"))
)
STREAM_QUEUE_MAXSIZE = max(1, int(os.environ.get("VOX_STREAM_QUEUE_MAXSIZE", "8")))


@app.on_event("startup")
def _startup_init():
    try:
        state.init(
            models_dir=DEFAULT_MODELS_DIR,
            tokenizer_dir=DEFAULT_TOKENIZER_DIR,
            device=DEFAULT_DEVICE,
            device_id=DEFAULT_DEVICE_ID,
            optimize=DEFAULT_OPTIMIZE,
            max_threads=MAX_THREADS,
            dtype=DEFAULT_DTYPE,
            sqlite_path=DEFAULT_SQLITE_PATH,
        )
        app.state.init_error = None
    except Exception as e:
        app.state.init_error = str(e)
        state.initialized = False


@app.get("/health")
def health():
    return {
        "status": "ok" if state.initialized else "error",
        "initialized": state.initialized,
        "models_dir": state.models_dir,
        "tokenizer_dir": state.tokenizer_dir,
        "device_type": state.device_type,
        "device_id": state.device_id,
        "sqlite_path": state.sqlite_path,
        "error": getattr(app.state, "init_error", None),
    }


@app.post("/ref_feat")
async def ref_feat(
    feat_id: str = Form(...),
    prompt_audio: UploadFile = File(...),
    prompt_text: Optional[str] = Form(None),
):
    """上传参考音频并编码存储特征到 sqlite"""
    if not state.initialized:
        raise HTTPException(
            status_code=503,
            detail=f"Model not initialized: {getattr(app.state, 'init_error', None)}",
        )

    inference_dtype = {
        "fp32": np.float32,
        "fp16": np.float16,
        "bf16": np.float32,
    }.get(DEFAULT_DTYPE, np.float32)

    output_dir = Path(os.environ.get("VOX_OUTPUT_DIR", "/tmp"))
    output_dir.mkdir(parents=True, exist_ok=True)
    tmp_audio = output_dir / f"ref_upload_{int(time.time()*1000)}.wav"
    try:
        with tmp_audio.open("wb") as f:
            shutil.copyfileobj(prompt_audio.file, f)
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to save uploaded audio: {e}"
        )

    try:
        audio, sr = sf.read(tmp_audio, always_2d=False)
        if audio.ndim == 2:
            audio = audio.mean(axis=1)
        if sr != SAMPLE_RATE:
            from onnx_infer.audio import resample_audio_linear

            audio = resample_audio_linear(audio, sr, SAMPLE_RATE)
        patches = encode_audio_to_patches(
            state.vae_enc_sess,
            audio,
            state.patch_size,
            inference_dtype,
            state.run_opts,
        )
        save_ref_features(
            state.sqlite_path,
            feat_id,
            prompt_text or "",
            state.patch_size,
            DEFAULT_DTYPE,
            patches,
        )
        return {"feat_id": feat_id, "patches_shape": patches.shape}
    finally:
        tmp_audio.unlink(missing_ok=True)


# ================== 核心生成函数（同步，返回音频数组） ==================
def _generate_audio_sync(
    input: str,
    voice: Optional[str] = None,
    prompt_text: Optional[str] = None,
    min_len: int = 2,
    max_len: int = 2000,
    cfg_value: float = 2.0,
    prompt_audio_path: Optional[str] = None,
) -> Tuple[np.ndarray, int]:
    """
    同步生成音频，返回 (audio_float32_1d, sample_rate)
    voice 与 prompt_audio_path 二选一；若 voice 存在则从 SQLite 载入预编码特征，
    否则从 prompt_audio_path 编码参考音频。
    """
    if not state.initialized:
        raise RuntimeError(
            f"Model not initialized: {getattr(app.state, 'init_error', None)}"
        )

    inference_dtype = {
        "fp32": np.float32,
        "fp16": np.float16,
        "bf16": np.float32,
    }.get(DEFAULT_DTYPE, np.float32)

    target_text = input

    if voice is not None:
        row = load_ref_features(state.sqlite_path, voice)
        if row is None:
            raise ValueError(f"voice alias '{voice}' not found in database")
        patches, patch_size, prompt_text_stored, _ = row
        text_token, text_mask, audio_feat, audio_mask = build_inputs_with_patches(
            state.tokenizer,
            target_text=target_text,
            prompt_text=prompt_text_stored,
            patches=patches,
            patch_size=patch_size,
            inference_dtype=inference_dtype,
        )
    else:
        if prompt_audio_path is None or not os.path.exists(prompt_audio_path):
            raise ValueError(
                "Either voice or a valid prompt_audio_path must be provided"
            )
        text_token, text_mask, audio_feat, audio_mask = build_inputs(
            state.tokenizer,
            target_text=target_text,
            prompt_text=prompt_text or "",
            prompt_wav_path=prompt_audio_path,
            vae_enc_sess=state.vae_enc_sess,
            patch_size=state.patch_size,
            inference_dtype=inference_dtype,
            run_options=state.run_opts,
        )

    latents = run_inference(
        state.prefill_sess,
        state.decode_sess,
        text_token,
        text_mask,
        audio_feat,
        audio_mask,
        min_len=min_len,
        max_len=max_len,
        cfg_value=cfg_value,
        device_type=state.device_type,
        device_id=state.device_id,
        inference_dtype=inference_dtype,
        run_options=state.run_opts,
    )

    audio = decode_audio(
        state.vae_dec_sess,
        latents,
        device_type=state.device_type,
        device_id=state.device_id,
        inference_dtype=inference_dtype,
        run_options=state.run_opts,
    )
    return audio, SAMPLE_RATE


# ================== 原有接口重构（保持完全兼容） ==================
async def _tts_core(
    model: str,
    input: str,
    voice: Optional[str],
    response_format: str,
    speed: float,
    prompt_text: Optional[str],
    min_len: int,
    max_len: int,
    cfg_value: float,
    prompt_audio: Optional[UploadFile] = None,
):
    """原有逻辑，现在复用 _generate_audio_sync，并处理文件转码"""
    # 处理上传的参考音频（若有）
    tmp_audio_path = None
    if prompt_audio is not None:
        output_dir = Path(os.environ.get("VOX_OUTPUT_DIR", "/tmp"))
        output_dir.mkdir(parents=True, exist_ok=True)
        tmp_audio_path = output_dir / f"tts_upload_{int(time.time()*1000)}.wav"
        try:
            with tmp_audio_path.open("wb") as f:
                shutil.copyfileobj(prompt_audio.file, f)
        except Exception as e:
            raise HTTPException(
                status_code=500, detail=f"Failed to save uploaded audio: {e}"
            )

    try:
        # 在线程中运行同步生成，避免阻塞事件循环
        audio, sr = await asyncio.to_thread(
            _generate_audio_sync,
            input=input,
            voice=voice,
            prompt_text=prompt_text,
            min_len=min_len,
            max_len=max_len,
            cfg_value=cfg_value,
            prompt_audio_path=str(tmp_audio_path) if tmp_audio_path else None,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if tmp_audio_path and tmp_audio_path.exists():
            tmp_audio_path.unlink(missing_ok=True)

    # 写临时 wav 文件，用于 ffmpeg 转码
    output_dir = Path(os.environ.get("VOX_OUTPUT_DIR", "/tmp"))
    output_dir.mkdir(parents=True, exist_ok=True)
    wav_path = output_dir / f"voxcpm_{int(time.time()*1000)}.wav"
    sf.write(wav_path, audio, sr, format="WAV")

    fmt = response_format.lower()
    if fmt not in {"mp3", "opus", "aac", "flac", "wav", "pcm"}:
        fmt = "mp3"

    out_path = wav_path
    media_type = "audio/wav"

    try:
        if fmt != "wav":
            converted_path = wav_path.with_suffix(f".{fmt}")
            try:
                stream = ffmpeg.input(str(wav_path))
                if fmt == "pcm":
                    stream = ffmpeg.output(
                        stream,
                        str(converted_path),
                        acodec="pcm_s16le",
                        ac=1,
                        ar=str(sr),
                    )
                else:
                    acodec_map = {
                        "mp3": "libmp3lame",
                        "opus": "libopus",
                        "aac": "aac",
                        "flac": "flac",
                    }
                    stream = ffmpeg.output(
                        stream, str(converted_path), acodec=acodec_map[fmt]
                    )
                ffmpeg.run(stream, overwrite_output=True, quiet=True)
                out_path = converted_path
                media_map = {
                    "mp3": "audio/mpeg",
                    "opus": "audio/opus",
                    "aac": "audio/aac",
                    "flac": "audio/flac",
                    "pcm": "audio/pcm",
                }
                media_type = media_map.get(fmt, "audio/mpeg")
            except ffmpeg.Error as e:
                raise HTTPException(
                    status_code=500,
                    detail=f"ffmpeg transcoding failed: {e.stderr.decode()}",
                )

        content = out_path.read_bytes()
        return Response(content=content, media_type=media_type)
    finally:
        keep_audio_files = os.environ.get("VOX_KEEP_AUDIO_FILES", "false").lower() in (
            "true",
            "1",
            "yes",
            "on",
        )
        if not keep_audio_files:
            wav_path.unlink(missing_ok=True)
            if out_path != wav_path and out_path.exists():
                out_path.unlink(missing_ok=True)
        else:
            print(f"Keeping audio file: {wav_path}")
            if out_path != wav_path and out_path.exists():
                print(f"Keeping audio file: {out_path}")


# 原有 POST /tts 不变（仅增加 data_type 参数，但默认行为完全不变）
@app.post("/tts")
async def tts(
    model: str = Form("voxcpm-onnx"),
    input: str = Form(...),
    voice: Optional[str] = Form(None),
    response_format: str = Form("mp3"),
    speed: float = Form(1.0),
    prompt_text: Optional[str] = Form(None),
    min_len: int = Form(2),
    max_len: int = Form(2000),
    cfg_value: float = Form(2.0),
    prompt_audio: Optional[UploadFile] = None,
):
    return await _tts_core(
        model=model,
        input=input,
        voice=voice,
        response_format=response_format,
        speed=speed,
        prompt_text=prompt_text,
        min_len=min_len,
        max_len=max_len,
        cfg_value=cfg_value,
        prompt_audio=prompt_audio,
    )


# 原有 GET /tts 不变
@app.get("/tts")
async def tts_get(
    input: str,
    model: str = "voxcpm-onnx",
    voice: Optional[str] = None,
    response_format: str = "mp3",
    speed: float = 1.0,
    prompt_text: Optional[str] = None,
    min_len: int = 2,
    max_len: int = 2000,
    cfg_value: float = 2.0,
):
    return await _tts_core(
        model=model,
        input=input,
        voice=voice,
        response_format=response_format,
        speed=speed,
        prompt_text=prompt_text,
        min_len=min_len,
        max_len=max_len,
        cfg_value=cfg_value,
        prompt_audio=None,
    )


# ================== 真正的流式 HTTP / WebSocket 接口 ==================


class _StreamWorkerError:
    def __init__(self, error: BaseException):
        self.error = error


_STREAM_DONE = object()


def _stream_headers() -> dict[str, str]:
    # Nginx must also disable proxy buffering; see deployment note below.
    return {
        "X-Audio-Format": "f32le",
        "X-Audio-Sample-Rate": str(SAMPLE_RATE),
        "X-Audio-Channels": "1",
        "Cache-Control": "no-cache",
        "X-Accel-Buffering": "no",
    }


def _build_tts_inputs(
    *,
    input_text: str,
    voice: Optional[str],
    prompt_text: Optional[str],
    prompt_audio_path: Optional[str],
    inference_dtype: np.dtype,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Prepare exactly the same model inputs as the non-streaming endpoint."""
    if voice is not None:
        patches, patch_size, stored_prompt_text, _ = load_ref_features(
            state.sqlite_path, voice
        )
        return build_inputs_with_patches(
            state.tokenizer,
            target_text=input_text,
            prompt_text=stored_prompt_text,
            patches=patches,
            patch_size=patch_size,
            inference_dtype=inference_dtype,
        )

    if prompt_audio_path is None or not os.path.exists(prompt_audio_path):
        raise ValueError("Either voice or a valid prompt_audio_path must be provided")

    return build_inputs(
        state.tokenizer,
        target_text=input_text,
        prompt_text=prompt_text or "",
        prompt_wav_path=prompt_audio_path,
        vae_enc_sess=state.vae_enc_sess,
        patch_size=state.patch_size,
        inference_dtype=inference_dtype,
        run_options=create_run_options(),
    )


def _pcm_packets(audio: np.ndarray) -> Iterator[bytes]:
    """Packetize already-generated audio without adding generation latency."""
    for offset in range(0, audio.shape[0], STREAM_PACKET_SAMPLES):
        packet = np.ascontiguousarray(
            audio[offset : offset + STREAM_PACKET_SAMPLES], dtype=np.float32
        )
        if packet.size:
            yield packet.tobytes()


def _iter_stream_pcm_sync(
    *,
    input_text: str,
    voice: Optional[str],
    prompt_text: Optional[str],
    min_len: int,
    max_len: int,
    cfg_value: float,
    prompt_audio_path: Optional[str] = None,
    cancel_event: Optional[threading.Event] = None,
) -> Iterator[bytes]:
    """Synchronous producer: decode step -> VAE window -> PCM packet.

    This function deliberately yields bytes while model inference is still in
    progress. It does not call `_generate_audio_sync`.
    """
    if not state.initialized:
        raise RuntimeError(
            f"Model not initialized: {getattr(app.state, 'init_error', None)}"
        )

    inference_dtype = {
        "fp32": np.float32,
        "fp16": np.float16,
        "bf16": np.float32,
    }.get(DEFAULT_DTYPE, np.float32)

    # RunOptions should be per request. A shared object is unsafe once request
    # cancellation/termination is added later.
    request_run_opts = create_run_options()
    text_token, text_mask, audio_feat, audio_mask = _build_tts_inputs(
        input_text=input_text,
        voice=voice,
        prompt_text=prompt_text,
        prompt_audio_path=prompt_audio_path,
        inference_dtype=inference_dtype,
    )

    stream_decoder = LatentAudioStreamDecoder(
        state.vae_dec_sess,
        state.patch_size,
        emit_latents=STREAM_EMIT_STEPS * state.patch_size,
        left_context_latents=STREAM_LEFT_CONTEXT_STEPS * state.patch_size,
        right_context_latents=STREAM_RIGHT_CONTEXT_STEPS * state.patch_size,
        device_type=state.device_type,
        device_id=state.device_id,
        inference_dtype=inference_dtype,
        run_options=request_run_opts,
    )

    for pred_feat in iter_inference_steps(
        state.prefill_sess,
        state.decode_sess,
        text_token,
        text_mask,
        audio_feat,
        audio_mask,
        min_len=min_len,
        max_len=max_len,
        cfg_value=cfg_value,
        device_type=state.device_type,
        device_id=state.device_id,
        inference_dtype=inference_dtype,
        run_options=request_run_opts,
        cancel_event=cancel_event,
    ):
        if cancel_event is not None and cancel_event.is_set():
            return
        for waveform in stream_decoder.push(pred_feat):
            for packet in _pcm_packets(waveform):
                yield packet

    # Flush the final VAE tail only after the stop token is observed.
    if cancel_event is None or not cancel_event.is_set():
        for waveform in stream_decoder.flush():
            for packet in _pcm_packets(waveform):
                yield packet


def _put_stream_item(
    output_queue: "queue.Queue[object]",
    item: object,
    cancel_event: threading.Event,
) -> bool:
    """Bounded queue gives backpressure instead of buffering a whole response."""
    while not cancel_event.is_set():
        try:
            output_queue.put(item, timeout=0.1)
            return True
        except queue.Full:
            continue
    return False


async def _stream_generator(
    input_text: str,
    voice: Optional[str],
    prompt_text: Optional[str],
    min_len: int,
    max_len: int,
    cfg_value: float,
):
    """Bridge the blocking ONNX producer thread to FastAPI's async response."""
    output_queue: "queue.Queue[object]" = queue.Queue(maxsize=STREAM_QUEUE_MAXSIZE)
    cancel_event = threading.Event()

    def producer() -> None:
        try:
            for packet in _iter_stream_pcm_sync(
                input_text=input_text,
                voice=voice,
                prompt_text=prompt_text,
                min_len=min_len,
                max_len=max_len,
                cfg_value=cfg_value,
                cancel_event=cancel_event,
            ):
                if not _put_stream_item(output_queue, packet, cancel_event):
                    return
        except BaseException as exc:
            _put_stream_item(output_queue, _StreamWorkerError(exc), cancel_event)
        finally:
            _put_stream_item(output_queue, _STREAM_DONE, cancel_event)

    producer_task = asyncio.create_task(asyncio.to_thread(producer))
    try:
        while True:
            item = await asyncio.to_thread(output_queue.get)
            if item is _STREAM_DONE:
                return
            if isinstance(item, _StreamWorkerError):
                raise item.error
            yield item  # bytes: raw f32le PCM
    finally:
        # ORT cannot emit a partial tensor from a single in-flight Run(). This
        # stops before the next autoregressive decode step and prevents queue
        # growth when the client disconnects.
        cancel_event.set()
        if not producer_task.done():
            # Do not block response cleanup waiting for a GPU call already in flight.
            producer_task.add_done_callback(
                lambda task: task.exception() if not task.cancelled() else None
            )


@app.get("/tts/stream")
async def tts_stream_get(
    input: str,
    voice: Optional[str] = None,
    prompt_text: Optional[str] = None,
    min_len: int = 2,
    max_len: int = 2000,
    cfg_value: float = 2.0,
):
    return StreamingResponse(
        _stream_generator(input, voice, prompt_text, min_len, max_len, cfg_value),
        media_type="application/octet-stream",
        headers=_stream_headers(),
    )


@app.post("/tts/stream")
async def tts_stream_post(
    input: str = Form(...),
    voice: Optional[str] = Form(None),
    prompt_text: Optional[str] = Form(None),
    min_len: int = Form(2),
    max_len: int = Form(2000),
    cfg_value: float = Form(2.0),
):
    return StreamingResponse(
        _stream_generator(input, voice, prompt_text, min_len, max_len, cfg_value),
        media_type="application/octet-stream",
        headers=_stream_headers(),
    )


# ================== WebSocket: binary frames are raw f32le PCM ==================
@app.websocket("/ws/tts")
async def ws_tts(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            data = await websocket.receive_json()
            if not isinstance(data, dict):
                await websocket.send_json(
                    {"event": "error", "detail": "Payload must be a JSON object"}
                )
                continue

            input_text = str(data.get("input", "")).strip()
            if not input_text:
                await websocket.send_json(
                    {"event": "error", "detail": "input is required"}
                )
                continue

            await websocket.send_json(
                {
                    "event": "start",
                    "format": "f32le",
                    "sample_rate": SAMPLE_RATE,
                    "channels": 1,
                }
            )
            async for packet in _stream_generator(
                input_text=input_text,
                voice=data.get("voice"),
                prompt_text=data.get("prompt_text"),
                min_len=int(data.get("min_len", 2)),
                max_len=int(data.get("max_len", 2000)),
                cfg_value=float(data.get("cfg_value", 2.0)),
            ):
                await websocket.send_bytes(packet)

            await websocket.send_json({"event": "done"})
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        try:
            await websocket.send_json({"event": "error", "detail": str(exc)})
        except Exception:
            pass


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
