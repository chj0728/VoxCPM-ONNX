from __future__ import annotations

from typing import Iterator, Optional
import threading

import numpy as np
import onnxruntime as ort


def iter_inference_steps(
    prefill_sess: ort.InferenceSession,
    decode_sess: ort.InferenceSession,
    text_token: np.ndarray,
    text_mask: np.ndarray,
    audio_feat: np.ndarray,
    audio_mask: np.ndarray,
    min_len: int,
    max_len: int,
    cfg_value: float,
    device_type: str = "cpu",
    device_id: int = 0,
    inference_dtype: np.dtype = np.float32,
    run_options: Optional[ort.RunOptions] = None,
    cancel_event: Optional[threading.Event] = None,
) -> Iterator[np.ndarray]:
    """Yield one VoxCPM predicted latent patch for every decode-step.

    The exported `voxcpm_decode_step.onnx` graph is already one autoregressive
    step.  Therefore this is the correct callback granularity: after every
    `decode_sess.run_with_ort_values()` invocation, before the next step starts.

    Yields:
        np.ndarray with the model's patch layout, currently expected to be
        [patch_size, 64] (the existing non-streaming code assumes [2, 64]).
    """
    prefill_in_names = [inp.name for inp in prefill_sess.get_inputs()]
    prefill_out_names = [out.name for out in prefill_sess.get_outputs()]
    decode_in_names = [inp.name for inp in decode_sess.get_inputs()]
    decode_out_names = [out.name for out in decode_sess.get_outputs()]

    text_token_ort = ort.OrtValue.ortvalue_from_numpy(text_token, device_type, device_id)
    text_mask_ort = ort.OrtValue.ortvalue_from_numpy(text_mask, device_type, device_id)
    audio_feat_ort = ort.OrtValue.ortvalue_from_numpy(
        audio_feat.astype(inference_dtype, copy=False), device_type, device_id
    )
    audio_mask_ort = ort.OrtValue.ortvalue_from_numpy(audio_mask, device_type, device_id)

    outputs = prefill_sess.run_with_ort_values(
        prefill_out_names,
        {
            prefill_in_names[0]: text_token_ort,
            prefill_in_names[1]: text_mask_ort,
            prefill_in_names[2]: audio_feat_ort,
            prefill_in_names[3]: audio_mask_ort,
        },
        run_options=run_options,
    )

    (
        dit_hidden_ort,
        base_next_keys_ort,
        base_next_values_ort,
        residual_next_keys_ort,
        residual_next_values_ort,
        prefix_feat_cond_ort,
    ) = outputs

    cfg_scalar = np.array(cfg_value, dtype=inference_dtype)
    cfg_scalar_ort = ort.OrtValue.ortvalue_from_numpy(cfg_scalar, device_type, device_id)

    for step_index in range(max_len):
        if cancel_event is not None and cancel_event.is_set():
            return

        noise = np.random.randn(*prefix_feat_cond_ort.shape()).astype(inference_dtype)
        noise_ort = ort.OrtValue.ortvalue_from_numpy(noise, device_type, device_id)

        dec_out = decode_sess.run_with_ort_values(
            decode_out_names,
            {
                decode_in_names[0]: dit_hidden_ort,
                decode_in_names[1]: base_next_keys_ort,
                decode_in_names[2]: base_next_values_ort,
                decode_in_names[3]: residual_next_keys_ort,
                decode_in_names[4]: residual_next_values_ort,
                decode_in_names[5]: prefix_feat_cond_ort,
                decode_in_names[6]: noise_ort,
                decode_in_names[7]: cfg_scalar_ort,
            },
            run_options=run_options,
        )

        (
            pred_feat_ort,
            dit_hidden_ort,
            base_next_keys_ort,
            base_next_values_ort,
            residual_next_keys_ort,
            residual_next_values_ort,
            stop_flag_ort,
        ) = dec_out
        prefix_feat_cond_ort = pred_feat_ort

        # This is intentionally the only device->host copy in the streaming path.
        # VAE decoding is batched below, rather than decoding every latent frame.
        pred_feat = pred_feat_ort.numpy().astype(inference_dtype, copy=False)
        yield pred_feat

        stop_flag = bool(stop_flag_ort.numpy().reshape(-1)[0])
        # Keep the original stopping semantics: it emits at least min_len + 1 steps.
        if (step_index + 1) > min_len and stop_flag:
            return


def run_inference(
    prefill_sess: ort.InferenceSession,
    decode_sess: ort.InferenceSession,
    text_token: np.ndarray,
    text_mask: np.ndarray,
    audio_feat: np.ndarray,
    audio_mask: np.ndarray,
    min_len: int,
    max_len: int,
    cfg_value: float,
    device_type: str = "cpu",
    device_id: int = 0,
    inference_dtype: np.dtype = np.float32,
    run_options: Optional[ort.RunOptions] = None,
) -> np.ndarray:
    """Compatibility wrapper returning the complete latent sequence."""
    pred_seq = list(
        iter_inference_steps(
            prefill_sess=prefill_sess,
            decode_sess=decode_sess,
            text_token=text_token,
            text_mask=text_mask,
            audio_feat=audio_feat,
            audio_mask=audio_mask,
            min_len=min_len,
            max_len=max_len,
            cfg_value=cfg_value,
            device_type=device_type,
            device_id=device_id,
            inference_dtype=inference_dtype,
            run_options=run_options,
        )
    )
    if not pred_seq:
        return np.zeros((1, 64, 0), dtype=inference_dtype)

    # Existing model layout: each predicted item is [patch_size, 64].
    seq = np.stack(pred_seq, axis=0)      # [T, P, 64]
    seq = np.transpose(seq, (2, 0, 1))    # [64, T, P]
    return seq.reshape(1, seq.shape[0], -1).astype(inference_dtype, copy=False)


__all__ = ["iter_inference_steps", "run_inference"]
