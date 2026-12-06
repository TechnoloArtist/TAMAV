"""Source-supported compositing for a reconstruction backend, not identity gold."""
def composite(source, prediction, support, *, feather_pixels=2):
    import cv2
    import numpy as np
    if (source.dtype != np.uint8 or prediction.dtype != np.uint8
            or source.shape != prediction.shape or source.ndim != 3 or source.shape[2] != 3):
        raise ValueError("Aligned uint8 source and prediction frames required")
    if (support.dtype != np.uint8 or support.shape != source.shape[:2]
            or np.any(support > 1) or type(feather_pixels) is not int or not 0 <= feather_pixels <= 8):
        raise ValueError("Native binary source support and bounded feather required")
    if not support.any():
        return source.copy(), dict(supported=False, edited_pixels=0, outside_support_edited_pixels=0)
    # A zero border is essential when support reaches the image boundary.
    distance = cv2.distanceTransform(np.pad(support, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    alpha = support.astype(np.float32) if not feather_pixels else np.minimum(1., distance / feather_pixels)
    result = np.rint(source * (1-alpha[..., None]) + prediction * alpha[..., None]).clip(0, 255).astype(np.uint8)
    changed = np.any(result != source, axis=2)
    return result, dict(supported=True, edited_pixels=int(changed.sum()),
        outside_support_edited_pixels=int((changed & (support == 0)).sum()),
        opaque_core_pixels=int((alpha == 1).sum()))


def plan(observation):
    if observation.get("source_mask_sha_verified") is not True:
        raise ValueError("Source-bound mask receipt required")
    if observation.get("same_frame_clock") is not True or observation.get("same_audio") is not True:
        raise ValueError("Repair cannot change frame clock or audio")
    values = [observation.get(k) for k in ("predicted_frames", "supported_frames", "outside_support_edited_pixels")]
    if any(type(v) is not int or v < 0 for v in values) or values[1] > values[0]:
        raise ValueError("Invalid reconstruction observation")
    return dict(route="source_supported_composite" if values[2] else "retain_prediction",
        reason="backend_paste_exceeds_current_source_mouth_support" if values[2] else "no_edit_leakage_observed",
        requires_source_mask=True, neural_retry_budget=0, audio_changes_authorized=False,
        unsupported_frames="source_passthrough_not_success", quality_approved=False,
        memory_or_training_admission=False)
