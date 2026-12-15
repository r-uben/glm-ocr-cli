"""Abstract base class for OCR backends."""

import logging
import random
import re
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

from ocr_output_contract import TRUNCATION_FINISH_REASONS
from PIL import Image

from glm_ocr.utils import redact_credentials

logger = logging.getLogger(__name__)

T = TypeVar("T")


def normalize_finish_reason(finish_reason: Any) -> str:
    """Normalize a finish_reason / done_reason to an upper-case token."""
    if finish_reason is None:
        return ""
    name = getattr(finish_reason, "name", None)
    raw = name if isinstance(name, str) else str(finish_reason)
    return re.sub(r"[^A-Za-z0-9]", "", raw).upper()


def validate_response_text(text: str | None, finish_reason: Any = None) -> str:
    """Validate model output against truncation and empty-answer signals.

    Raises ValueError carrying a structured ``finish_reason=...`` token so
    upstream callers (including ``socr``) can distinguish truncation from an
    empty model response.
    """
    norm = normalize_finish_reason(finish_reason)
    display_reason = norm or "FINISH_REASON_UNSPECIFIED"
    if norm in TRUNCATION_FINISH_REASONS:
        raise ValueError(f"Truncated response: finish_reason={display_reason}")
    if not text or not text.strip():
        raise ValueError(f"Empty response: finish_reason={display_reason}")
    return text


class TransientError(Exception):
    """Wraps a transient error that should be retried."""

    def __init__(self, message: str, original: Exception | None = None):
        super().__init__(message)
        self.original = original


class Backend(ABC):
    """Abstract base class defining the backend interface for OCR processing."""

    # GLM-OCR task prompts
    PROMPTS = {
        "text": "Text Recognition:",
        "formula": "Formula Recognition:",
        "table": "Table Recognition:",
        "figure": "Figure Recognition:",
        # Aliases for consistency with other OCR CLIs
        "convert": "Text Recognition:",
        "ocr": "Text Recognition:",
    }

    def __init__(
        self,
        model_name: str,
        max_dimension: int | None = None,
        max_retries: int = 3,
        retry_delay: float = 1.0,
    ):
        self.model_name = model_name
        self.max_dimension = max_dimension
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.model: bool = False

    @property
    @abstractmethod
    def backend_name(self) -> str:
        """Return the backend identifier (e.g., 'ollama', 'vllm')."""
        ...

    @abstractmethod
    def load_model(self) -> None:
        """Initialize connection to the backend and verify model availability."""
        ...

    @abstractmethod
    def unload_model(self) -> None:
        """Clean up backend connection."""
        ...

    @abstractmethod
    def process_image(
        self,
        image: Image.Image | Path | str,
        prompt: str | None = None,
        task: str = "text",
        return_raw: bool = False,
    ) -> str:
        """Process a single image and return OCR text.

        Args:
            image: PIL Image, file path, or path string
            prompt: Custom prompt (overrides task prompt)
            task: Task type (text, formula, table, figure)
            return_raw: If True, return raw model output without cleaning

        Returns:
            OCR text result
        """
        ...

    def _retry(self, func: Callable[..., T], *args: Any, **kwargs: Any) -> T:
        """Execute func with exponential backoff retry on TransientError."""
        last_error: TransientError | None = None
        for attempt in range(self.max_retries + 1):
            try:
                return func(*args, **kwargs)
            except TransientError as e:
                last_error = e
                safe_msg = redact_credentials(str(e))
                if attempt < self.max_retries:
                    delay = self.retry_delay * (2**attempt) + random.uniform(0, 0.5)
                    logger.warning(
                        f"[{self.backend_name}] Transient error (attempt {attempt + 1}/"
                        f"{self.max_retries + 1}): {safe_msg}. Retrying in {delay:.1f}s..."
                    )
                    time.sleep(delay)
                else:
                    logger.error(
                        f"[{self.backend_name}] Max retries ({self.max_retries}) exhausted: {safe_msg}"
                    )
        raise RuntimeError(
            f"Max retries ({self.max_retries}) exhausted: {redact_credentials(str(last_error))}"
        )

    def process_images_batch(
        self,
        images: list,
        prompt: str | None = None,
        task: str = "text",
    ) -> list:
        """Process multiple images sequentially.

        Default implementation; backends can override for optimization.
        """
        results = []
        for image in images:
            result = self.process_image(image, prompt=prompt, task=task)
            results.append(result)
        return results

    def describe_figure(self, image: Image.Image | Path | str) -> str:
        """Generate a description of a figure/chart/diagram."""
        return self.process_image(
            image,
            prompt=self.PROMPTS["figure"],
            task="figure",
        )

    def get_prompt(self, task: str) -> str:
        """Get the default prompt for a task."""
        return self.PROMPTS.get(task, self.PROMPTS["text"])
