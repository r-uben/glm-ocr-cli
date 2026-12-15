"""Backend implementations for GLM-OCR."""

from typing import Any

from glm_ocr.backends.base import Backend, TransientError
from glm_ocr.backends.ollama import OllamaBackend
from glm_ocr.backends.vllm import VLLMBackend

__all__ = [
    "Backend",
    "TransientError",
    "OllamaBackend",
    "VLLMBackend",
    "create_backend",
]


def create_backend(
    backend_type: str = "ollama",
    model_name: str = "glm-ocr",
    max_dimension: int | None = None,
    max_retries: int | None = None,
    retry_delay: float | None = None,
    **kwargs: Any,
) -> Backend:
    """Factory function to create the appropriate backend.

    Args:
        backend_type: "ollama" (default), "transformers", or "vllm"
        model_name: Model name/identifier
        max_dimension: Maximum image dimension for resizing
        max_retries: Maximum number of retries for transient errors
        retry_delay: Base delay in seconds between retries
        **kwargs: Additional backend-specific arguments

    Returns:
        Backend instance
    """
    backend_type = backend_type.lower()

    if backend_type == "transformers":
        from glm_ocr.backends.transformers import DEFAULT_MODEL_ID, TransformersBackend

        # Map short default names to HuggingFace model IDs
        hf_model = (
            DEFAULT_MODEL_ID
            if not model_name or model_name in ("glm-ocr", "GLM-OCR")
            else model_name
        )
        return TransformersBackend(
            model_name=hf_model,
            max_dimension=max_dimension,
            max_retries=max_retries,
            retry_delay=retry_delay,
            device=kwargs.get("device"),
        )
    elif backend_type == "ollama":
        return OllamaBackend(
            model_name=model_name,
            max_dimension=max_dimension,
            max_retries=max_retries,
            retry_delay=retry_delay,
            ollama_url=kwargs.get("ollama_url"),
        )
    elif backend_type == "vllm":
        return VLLMBackend(
            model_name=model_name,
            max_dimension=max_dimension,
            max_retries=max_retries,
            retry_delay=retry_delay,
            base_url=kwargs.get("vllm_base_url"),
            api_key=kwargs.get("vllm_api_key"),
        )
    else:
        raise ValueError(
            f"Unknown backend type: {backend_type}. Use 'transformers', 'ollama', or 'vllm'."
        )
