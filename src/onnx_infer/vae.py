from __future__ import annotations

import math
from typing import List, Optional

import numpy as np
import onnxruntime as ort

from .constants import CHUNK_SIZE


def get_model_input_dtype(session: ort.InferenceSession, input_name: str) -> np.dtype:
    """Return numpy dtype matching an ONNX input.

    NodeArg.type is normally written as `tensor(float16)` by ONNX Runtime, not
    as a protobuf `tensor_type`, so the old `tensor_type` guard made fp16 models
    silently fall back to float32.
    """
    for inp in session.get_inputs():
        if inp.name == input_name:
            onnx_type = str(inp.type).lower()
            if "float16" in onnx_type:
                return np.float16
            if "float64" in onnx_type or "double" in onnx_type:
                return np.float64
            if "float" in onnx_type:
                return np.float32
            if "int64" in onnx_type:
                return np.int64
            if "int32" in onnx_type:
                return np.int32
    return np.float32


def encode_audio_to_patches(
    vae_enc_sess: ort.InferenceSession,
    audio: np.ndarray,
    patch_size: int,
    inference_dtype: np.dtype = np.float32,
    run_options: Optional[ort.RunOptions] = None,
) -> np.ndarray:
    patch_len = patch_size * CHUNK_SIZE
    if audio.shape[0] % patch_len != 0:
        pad_len = patch_len - (audio.shape[0] % patch_len)
        audio = np.pad(audio, (0, pad_len), mode="constant")
    vae_input_dtype = get_model_input_dtype(vae_enc_sess, "audio_data")
    inp = audio.reshape(1, 1, -1).astype(vae_input_dtype)
    z = vae_enc_sess.run(None, {"audio_data": inp}, run_options=run_options)[0]
    z = np.squeeze(z, axis=0)
    dim, length = z.shape
    assert dim == 64, f"Unexpected latent dim {dim}"
    assert (
        length % patch_size == 0
    ), f"Latent length {length} not divisible by patch_size {patch_size}"
    patches = z.reshape(dim, length // patch_size, patch_size).transpose(1, 2, 0)
    if patches.shape[0] > 0:
        patches = patches[:-1, ...]
    return patches.astype(inference_dtype, copy=False)


def decode_audio(
    vae_dec_sess: ort.InferenceSession,
    latents: np.ndarray,
    device_type: str = "cpu",
    device_id: int = 0,
    inference_dtype: np.dtype = np.float32,
    run_options: Optional[ort.RunOptions] = None,
) -> np.ndarray:
    """Decode [1, 64, L] latent frames to mono waveform."""
    if latents.shape[-1] == 0:
        return np.zeros((0,), dtype=inference_dtype)

    vae_dec_in_names = [inp.name for inp in vae_dec_sess.get_inputs()]
    vae_dec_out_names = [out.name for out in vae_dec_sess.get_outputs()]
    vae_input_dtype = get_model_input_dtype(vae_dec_sess, "z")
    latents_ort = ort.OrtValue.ortvalue_from_numpy(
        np.ascontiguousarray(latents, dtype=vae_input_dtype), device_type, device_id
    )
    audio_out = vae_dec_sess.run_with_ort_values(
        vae_dec_out_names,
        {vae_dec_in_names[0]: latents_ort},
        run_options=run_options,
    )[0]
    audio = np.squeeze(audio_out.numpy(), axis=1)[0]
    return audio.astype(inference_dtype, copy=False)


def _to_latent_frames(pred_feat: np.ndarray, latent_dim: int = 64) -> np.ndarray:
    """Normalize one decode-step output into [latent_frames, latent_dim]."""
    frames = np.asarray(pred_feat)
    if frames.ndim == 3 and frames.shape[0] == 1:
        frames = frames[0]
    if frames.ndim != 2:
        raise ValueError(
            f"Expected one decode-step latent tensor with 2 dimensions, got {frames.shape}"
        )
    if frames.shape[-1] == latent_dim:
        return np.ascontiguousarray(frames)
    if frames.shape[0] == latent_dim:
        return np.ascontiguousarray(frames.T)
    raise ValueError(
        f"Cannot find latent dimension {latent_dim} in decode-step output {frames.shape}"
    )


class LatentAudioStreamDecoder:
    """Turn decode-step latent patches into low-latency PCM chunks.

    The VAE decoder is invoked on short latent windows rather than on individual
    latent frames. Left/right context makes the emitted centre region match a
    whole-sequence decode much more closely at convolution boundaries.

    Context is counted in *latent frames*. Each latent frame maps to
    CHUNK_SIZE (=640) waveform samples for this VoxCPM export.
    """

    def __init__(
        self,
        vae_dec_sess: ort.InferenceSession,
        patch_size: int,
        *,
        emit_latents: int,
        left_context_latents: int = 0,
        right_context_latents: int = 0,
        device_type: str = "cpu",
        device_id: int = 0,
        inference_dtype: np.dtype = np.float32,
        run_options: Optional[ort.RunOptions] = None,
    ) -> None:
        if patch_size <= 0:
            raise ValueError("patch_size must be positive")
        self.vae_dec_sess = vae_dec_sess
        self.patch_size = int(patch_size)
        self.emit_latents = self._round_to_patch(emit_latents, allow_zero=False)
        self.left_context_latents = self._round_to_patch(
            left_context_latents, allow_zero=True
        )
        self.right_context_latents = self._round_to_patch(
            right_context_latents, allow_zero=True
        )
        self.device_type = device_type
        self.device_id = device_id
        self.inference_dtype = inference_dtype
        self.run_options = run_options
        self._frames = np.empty((0, 64), dtype=inference_dtype)
        self._next_emit = 0

    def _round_to_patch(self, value: int, *, allow_zero: bool) -> int:
        value = int(value)
        if value < 0 or (value == 0 and not allow_zero):
            raise ValueError("invalid streaming latent count")
        if value == 0:
            return 0
        return int(math.ceil(value / self.patch_size) * self.patch_size)

    def push(self, pred_feat: np.ndarray) -> List[np.ndarray]:
        frames = _to_latent_frames(pred_feat).astype(self.inference_dtype, copy=False)
        self._frames = np.concatenate((self._frames, frames), axis=0)
        return self._drain(final=False)

    def flush(self) -> List[np.ndarray]:
        return self._drain(final=True)

    def _drain(self, *, final: bool) -> List[np.ndarray]:
        emitted: List[np.ndarray] = []
        total = self._frames.shape[0]

        while self._next_emit < total:
            remaining = total - self._next_emit
            if not final and remaining < self.emit_latents + self.right_context_latents:
                break

            # In normal operation emit fixed blocks. At EOS, emit the tail too.
            emit_count = min(
                self.emit_latents,
                remaining if final else remaining - self.right_context_latents,
            )
            if emit_count <= 0:
                break

            window_start = max(0, self._next_emit - self.left_context_latents)
            window_end = min(
                total,
                self._next_emit
                + emit_count
                + (0 if final else self.right_context_latents),
            )
            window = self._frames[window_start:window_end].T[None, :, :]
            waveform = decode_audio(
                self.vae_dec_sess,
                window,
                device_type=self.device_type,
                device_id=self.device_id,
                inference_dtype=self.inference_dtype,
                run_options=self.run_options,
            )

            prefix_latents = self._next_emit - window_start
            start_sample = prefix_latents * CHUNK_SIZE
            end_sample = start_sample + emit_count * CHUNK_SIZE
            if waveform.shape[0] < end_sample:
                raise RuntimeError(
                    "Unexpected VAE decoder output length: "
                    f"got {waveform.shape[0]} samples for {window.shape[-1]} latents"
                )
            emitted.append(np.ascontiguousarray(waveform[start_sample:end_sample]))
            self._next_emit += emit_count

        return emitted


__all__ = [
    "get_model_input_dtype",
    "encode_audio_to_patches",
    "decode_audio",
    "LatentAudioStreamDecoder",
]
