"""Ollama backend for GLM-OCR."""

import base64
import io
import logging
from pathlib import Path

import requests
from PIL import Image

from glm_ocr.backends.base import Backend, TransientError, validate_response_text
from glm_ocr.config import settings
from glm_ocr.utils import clean_ocr_output, redact_credentials, resize_image_if_needed

logger = logging.getLogger(__name__)

OLLAMA_API_URL = "http://localhost:11434"
_ERROR_BODY_CHARS = 300

# HTTP status codes that indicate transient errors worth retrying
_TRANSIENT_STATUS_CODES = {408, 429, 500, 502, 503, 504}


class OllamaBackend(Backend):
    """Ollama backend for GLM-OCR model inference."""

    def __init__(
        self,
        model_name: str = "glm-ocr",
        ollama_url: str | None = None,
        max_dimension: int | None = None,
        max_retries: int | None = None,
        retry_delay: float | None = None,
    ):
        super().__init__(
            model_name=model_name,
            max_dimension=max_dimension if max_dimension is not None else settings.max_dimension,
            max_retries=max_retries if max_retries is not None else settings.max_retries,
            retry_delay=retry_delay if retry_delay is not None else settings.retry_delay,
        )
        self.ollama_url = ollama_url or settings.ollama_url or OLLAMA_API_URL
        logger.info(f"Initialized OllamaBackend with model: {self.model_name}")

    @property
    def backend_name(self) -> str:
        return "ollama"

    def _check_ollama_running(self) -> bool:
        try:
            response = requests.get(f"{self.ollama_url}/api/tags", timeout=5)
            return response.status_code == 200
        except requests.RequestException:
            return False

    def _check_model_available(self) -> bool:
        try:
            response = requests.get(f"{self.ollama_url}/api/tags", timeout=5)
            if response.status_code == 200:
                models = response.json().get("models", [])
                return any(
                    m.get("name", "") == self.model_name
                    or m.get("name", "").startswith(f"{self.model_name}:")
                    or self.model_name in m.get("name", "")
                    for m in models
                )
            return False
        except Exception:
            return False

    def load_model(self) -> None:
        """Verify Ollama connection and model availability."""
        if self.model:
            logger.info("Model already loaded")
            return

        safe_url = redact_credentials(self.ollama_url)
        logger.info(f"Connecting to Ollama at {safe_url}")

        if not self._check_ollama_running():
            raise RuntimeError(
                f"Ollama is not running at {safe_url}. Please start Ollama with: ollama serve"
            )

        if not self._check_model_available():
            raise RuntimeError(
                f"Model '{self.model_name}' not found in Ollama. "
                f"Please pull it with: ollama pull {self.model_name}"
            )

        self.model = True
        logger.info(f"Connected to Ollama, model '{self.model_name}' ready")

    def unload_model(self) -> None:
        self.model = False
        logger.info("Model connection closed")

    def _image_to_base64(self, image: Image.Image) -> str:
        if image.mode not in ("RGB", "L"):
            image = image.convert("RGB")
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=95)
        return base64.b64encode(buffer.getvalue()).decode("utf-8")

    def _call_ollama_api(self, image_b64: str, prompt: str) -> str:
        """Make the Ollama API call, raising TransientError for retryable failures."""
        safe_url = redact_credentials(self.ollama_url)
        try:
            response = requests.post(
                f"{self.ollama_url}/api/generate",
                json={
                    "model": self.model_name,
                    "prompt": prompt,
                    "images": [image_b64],
                    "stream": False,
                    "options": {
                        "num_ctx": 32768,
                        "temperature": 0.0,
                    },
                },
                timeout=600,
            )
        except requests.exceptions.Timeout as e:
            raise TransientError("Ollama request timed out", original=e) from e
        except requests.exceptions.ConnectionError as e:
            raise TransientError(f"Lost connection to Ollama at {safe_url}", original=e) from e
        except requests.RequestException as e:
            raise RuntimeError(f"Ollama request failed: {redact_credentials(str(e))}") from e

        if response.status_code in _TRANSIENT_STATUS_CODES:
            body = redact_credentials(response.text or "")[:_ERROR_BODY_CHARS]
            raise TransientError(f"Ollama API returned HTTP {response.status_code}: {body}")

        if not (200 <= response.status_code < 300):
            body = redact_credentials(response.text or "")[:_ERROR_BODY_CHARS]
            raise RuntimeError(f"Ollama API error (HTTP {response.status_code}): {body}")

        try:
            data = response.json()
        except ValueError as e:
            raise RuntimeError(
                f"Ollama API returned invalid JSON (HTTP {response.status_code})"
            ) from e

        if isinstance(data, dict) and data.get("error"):
            err = redact_credentials(str(data["error"]))
            raise RuntimeError(f"Ollama API error: {err}")

        raw_text = str(data.get("response") or "") if isinstance(data, dict) else ""
        done_reason = data.get("done_reason") if isinstance(data, dict) else None
        return validate_response_text(raw_text, done_reason)

    def process_image(
        self,
        image: Image.Image | Path | str,
        prompt: str | None = None,
        task: str = "text",
        return_raw: bool = False,
    ) -> str:
        """Process image and return OCR text."""
        if not self.model:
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
        image_b64 = self._image_to_base64(image)

        raw_text = self._retry(self._call_ollama_api, image_b64, prompt)
        if return_raw:
            return str(raw_text)
        return str(clean_ocr_output(raw_text))
