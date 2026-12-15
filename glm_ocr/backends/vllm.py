"""vLLM backend for GLM-OCR (OpenAI-compatible API)."""

import base64
import io
import logging
import os
from pathlib import Path
from typing import Any

from PIL import Image

from glm_ocr.backends.base import Backend, TransientError, validate_response_text
from glm_ocr.config import settings
from glm_ocr.utils import clean_ocr_output, redact_credentials, resize_image_if_needed

logger = logging.getLogger(__name__)

VLLM_DEFAULT_URL = "http://localhost:8080/v1"
VLLM_DEFAULT_HF_MODEL = "zai-org/GLM-OCR"


class VLLMBackend(Backend):
    """vLLM backend using OpenAI-compatible API."""

    def __init__(
        self,
        model_name: str = "glm-ocr",
        base_url: str | None = None,
        max_dimension: int | None = None,
        max_retries: int | None = None,
        retry_delay: float | None = None,
        api_key: str | None = None,
    ):
        super().__init__(
            model_name=model_name,
            max_dimension=max_dimension if max_dimension is not None else settings.max_dimension,
            max_retries=max_retries if max_retries is not None else settings.max_retries,
            retry_delay=retry_delay if retry_delay is not None else settings.retry_delay,
        )
        self.base_url = base_url or getattr(settings, "vllm_base_url", None) or VLLM_DEFAULT_URL
        self._api_key = (
            api_key
            or getattr(settings, "vllm_api_key", None)
            or os.environ.get("OPENAI_API_KEY")
            or "EMPTY"
        )
        self._client: Any = None
        logger.info(
            f"Initialized VLLMBackend with model: {self.model_name} at {redact_credentials(self.base_url)}"
        )

    def _secrets(self) -> tuple[str, ...]:
        if self._api_key and self._api_key.upper() != "EMPTY":
            return (self._api_key,)
        return ()

    @property
    def backend_name(self) -> str:
        return "vllm"

    def load_model(self) -> None:
        """Initialize OpenAI client and verify vLLM server connection."""
        if self.model:
            logger.info("Model already loaded")
            return

        try:
            import openai
        except ImportError as e:
            raise RuntimeError(
                "openai package is required for vLLM backend. "
                "Install with: pip install 'glm-ocr-cli[vllm]'"
            ) from e

        safe_url = redact_credentials(self.base_url, self._secrets())
        logger.info(f"Connecting to vLLM at {safe_url}")

        self._client = openai.OpenAI(
            base_url=self.base_url,
            api_key=self._api_key,
        )

        # Verify connection by listing models
        try:
            models = self._client.models.list()
            model_ids = [m.id for m in models.data]
            logger.debug(f"Available models: {model_ids}")

            if self.model_name not in model_ids:
                if self.model_name == "glm-ocr" and VLLM_DEFAULT_HF_MODEL in model_ids:
                    logger.info(
                        f"Resolved default model 'glm-ocr' to served model '{VLLM_DEFAULT_HF_MODEL}'"
                    )
                    self.model_name = VLLM_DEFAULT_HF_MODEL
                else:
                    logger.warning(
                        f"Model '{self.model_name}' not found in available models: {model_ids}. "
                        f"Proceeding anyway as vLLM may use different model naming."
                    )
        except Exception as e:
            safe_err = redact_credentials(str(e), self._secrets())
            raise RuntimeError(
                f"Failed to connect to vLLM at {safe_url}: {safe_err}. Is the vLLM server running?"
            ) from e

        self.model = True
        logger.info(f"Connected to vLLM, model '{self.model_name}' ready")

    def unload_model(self) -> None:
        self._client = None
        self.model = False
        logger.info("vLLM client closed")

    def _image_to_base64_url(self, image: Image.Image) -> str:
        """Convert PIL Image to base64 data URL for OpenAI API."""
        if image.mode not in ("RGB", "L"):
            image = image.convert("RGB")
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=95)
        b64 = base64.b64encode(buffer.getvalue()).decode("utf-8")
        return f"data:image/jpeg;base64,{b64}"

    def _call_vllm_api(self, image_url: str, prompt: str) -> str:
        """Make the vLLM API call, raising TransientError for retryable failures."""
        import openai

        secrets = self._secrets()
        try:
            response = self._client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {"url": image_url},
                            },
                            {
                                "type": "text",
                                "text": prompt,
                            },
                        ],
                    }
                ],
                max_tokens=8192,
                temperature=0.0,
            )
            if not getattr(response, "choices", None):
                raise ValueError("Empty response: finish_reason=FINISH_REASON_UNSPECIFIED")
            choice = response.choices[0]
            content = choice.message.content if getattr(choice, "message", None) else ""
            finish_reason = getattr(choice, "finish_reason", None)
            return validate_response_text(content, finish_reason)

        except openai.APITimeoutError as e:
            raise TransientError(
                f"vLLM request timed out: {redact_credentials(str(e), secrets)}", original=e
            ) from e
        except openai.APIConnectionError as e:
            raise TransientError(
                f"Lost connection to vLLM: {redact_credentials(str(e), secrets)}", original=e
            ) from e
        except openai.RateLimitError as e:
            code = getattr(e, "status_code", 429) or 429
            raise TransientError(
                f"vLLM rate limit (HTTP {code}): {redact_credentials(str(e), secrets)}", original=e
            ) from e
        except openai.InternalServerError as e:
            code = getattr(e, "status_code", 500) or 500
            raise TransientError(
                f"vLLM server error (HTTP {code}): {redact_credentials(str(e), secrets)}",
                original=e,
            ) from e
        except openai.APIStatusError as e:
            safe_err = redact_credentials(str(e), secrets)
            if e.status_code in {408, 429, 500, 502, 503, 504}:
                raise TransientError(f"vLLM HTTP {e.status_code}: {safe_err}", original=e) from e
            raise RuntimeError(f"vLLM API error (HTTP {e.status_code}): {safe_err}") from e

    def process_image(
        self,
        image: Image.Image | Path | str,
        prompt: str | None = None,
        task: str = "text",
        return_raw: bool = False,
    ) -> str:
        """Process image and return OCR text using vLLM."""
        if not self.model or self._client is None:
            raise RuntimeError("Model not loaded. Call load_model() first")

        if isinstance(image, (Path, str)):
            image_path = Path(image)
            if not image_path.exists():
                raise FileNotFoundError(f"Image not found: {image_path}")
            with Image.open(image_path) as opened:
                image = opened.convert("RGB") if opened.mode != "RGB" else opened.copy()

        if prompt is None:
            prompt = self.get_prompt(task)

        logger.debug(f"Processing image with prompt: {prompt}")

        image = resize_image_if_needed(image, self.max_dimension)
        image_url = self._image_to_base64_url(image)

        raw_text = self._retry(self._call_vllm_api, image_url, prompt)
        if return_raw:
            return str(raw_text)
        return str(clean_ocr_output(raw_text))
