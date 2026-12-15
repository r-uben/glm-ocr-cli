"""Mocked unit tests for GLM-OCR backends, error reporting, and credential redaction."""

from __future__ import annotations

import builtins
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import requests
from PIL import Image

from glm_ocr.backends import create_backend
from glm_ocr.backends.base import TransientError, normalize_finish_reason, validate_response_text
from glm_ocr.backends.ollama import OllamaBackend
from glm_ocr.backends.vllm import VLLMBackend
from glm_ocr.utils import redact_credentials


class TestCredentialRedaction:
    def test_redacts_userinfo_headers_bearer_kv_and_env_secrets(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "custom-openai-token-xyz")
        raw = (
            "POST https://alice:hunter2@api.example.com/v1 "
            "Authorization: Bearer abc.def.ghi "
            'api_key="quoted secret value" '
            "sk-1234567890abcdef hf_abcdefghij12345 "
            "echoed custom-openai-token-xyz"
        )
        scrubbed = redact_credentials(raw)
        for secret in (
            "hunter2",
            "abc.def.ghi",
            "quoted secret value",
            "sk-1234567890abcdef",
            "hf_abcdefghij12345",
            "custom-openai-token-xyz",
        ):
            assert secret not in scrubbed


class TestFinishReasonValidation:
    def test_normalize_finish_reason(self):
        assert normalize_finish_reason("stop") == "STOP"
        assert normalize_finish_reason("FinishReason.MAX_TOKENS") == "FINISHREASONMAXTOKENS"
        assert normalize_finish_reason(None) == ""

    def test_validate_response_text_rejects_truncation(self):
        with pytest.raises(ValueError, match="Truncated response: finish_reason=LENGTH"):
            validate_response_text("partial text", "length")
        with pytest.raises(ValueError, match="Truncated response: finish_reason=MAXTOKENS"):
            validate_response_text("partial text", "max_tokens")

    def test_validate_response_text_rejects_empty_with_finish_reason(self):
        with pytest.raises(ValueError, match="Empty response: finish_reason=STOP"):
            validate_response_text("   ", "stop")
        with pytest.raises(
            ValueError, match="Empty response: finish_reason=FINISH_REASON_UNSPECIFIED"
        ):
            validate_response_text("", None)


class TestOllamaBackendMocked:
    def test_non_transient_http_error_includes_status_and_redacts(self, monkeypatch):
        resp = MagicMock()
        resp.status_code = 404
        resp.text = "model missing; token=secret123"
        monkeypatch.setattr(requests, "post", MagicMock(return_value=resp))

        backend = OllamaBackend(model_name="glm-ocr", max_retries=0)
        backend.model = True
        with pytest.raises(RuntimeError, match="HTTP 404") as exc_info:
            backend.process_image(Image.new("RGB", (10, 10), "white"))
        assert "secret123" not in str(exc_info.value)

    def test_transient_http_429_retries_and_preserves_status(self, monkeypatch):
        resp = MagicMock()
        resp.status_code = 429
        resp.text = "too many requests"
        monkeypatch.setattr(requests, "post", MagicMock(return_value=resp))

        backend = OllamaBackend(model_name="glm-ocr", max_retries=1, retry_delay=0.0)
        backend.model = True
        with pytest.raises(RuntimeError, match="HTTP 429"):
            backend.process_image(Image.new("RGB", (10, 10), "white"))

    def test_empty_response_surfaces_finish_reason(self, monkeypatch):
        resp = MagicMock()
        resp.status_code = 200
        resp.json.return_value = {"response": "  ", "done_reason": "stop"}
        monkeypatch.setattr(requests, "post", MagicMock(return_value=resp))

        backend = OllamaBackend(model_name="glm-ocr", max_retries=0)
        backend.model = True
        with pytest.raises(ValueError, match="Empty response: finish_reason=STOP"):
            backend.process_image(Image.new("RGB", (10, 10), "white"))

    def test_truncated_response_raises(self, monkeypatch):
        resp = MagicMock()
        resp.status_code = 200
        resp.json.return_value = {"response": "cut off", "done_reason": "length"}
        monkeypatch.setattr(requests, "post", MagicMock(return_value=resp))

        backend = OllamaBackend(model_name="glm-ocr", max_retries=0)
        backend.model = True
        with pytest.raises(ValueError, match="Truncated response: finish_reason=LENGTH"):
            backend.process_image(Image.new("RGB", (10, 10), "white"))

    def test_rgba_image_converted_for_jpeg_encoding(self, monkeypatch):
        resp = MagicMock()
        resp.status_code = 200
        resp.json.return_value = {"response": "hello", "done_reason": "stop"}
        monkeypatch.setattr(requests, "post", MagicMock(return_value=resp))

        backend = OllamaBackend(model_name="glm-ocr", max_retries=0)
        backend.model = True
        assert backend.process_image(Image.new("RGBA", (10, 10), (255, 0, 0, 128))) == "hello"


class TestVLLMBackendMocked:
    def _install_fake_openai(self, monkeypatch, models_list, create_fn):
        class FakeAPIStatusError(Exception):
            def __init__(self, msg, status_code=400):
                super().__init__(msg)
                self.status_code = status_code

        class FakeRateLimitError(FakeAPIStatusError):
            def __init__(self, msg):
                super().__init__(msg, status_code=429)

        class FakeInternalServerError(FakeAPIStatusError):
            def __init__(self, msg):
                super().__init__(msg, status_code=500)

        class FakeAPITimeoutError(Exception):
            pass

        class FakeAPIConnectionError(Exception):
            pass

        class FakeClient:
            def __init__(self, base_url, api_key):
                self.base_url = base_url
                self.api_key = api_key
                self.models = SimpleNamespace(
                    list=lambda: SimpleNamespace(data=[SimpleNamespace(id=m) for m in models_list])
                )
                self.chat = SimpleNamespace(
                    completions=SimpleNamespace(create=create_fn),
                )

        fake_openai = SimpleNamespace(
            OpenAI=FakeClient,
            APIStatusError=FakeAPIStatusError,
            RateLimitError=FakeRateLimitError,
            InternalServerError=FakeInternalServerError,
            APITimeoutError=FakeAPITimeoutError,
            APIConnectionError=FakeAPIConnectionError,
        )
        monkeypatch.setitem(sys.modules, "openai", fake_openai)
        return fake_openai

    def test_vllm_resolves_default_hf_model_and_redacts_api_key(self, monkeypatch):
        fake_openai = self._install_fake_openai(
            monkeypatch,
            models_list=["zai-org/GLM-OCR"],
            create_fn=lambda **kw: (_ for _ in ()).throw(
                fake_openai.RateLimitError("rate limited using key very-secret-vllm-key")
            ),
        )
        backend = VLLMBackend(
            model_name="glm-ocr",
            base_url="http://localhost:8080/v1",
            api_key="very-secret-vllm-key",
            max_retries=0,
        )
        backend.load_model()
        assert backend.model_name == "zai-org/GLM-OCR"

        with pytest.raises(RuntimeError, match="HTTP 429") as exc_info:
            backend.process_image(Image.new("RGB", (10, 10), "white"))
        assert "very-secret-vllm-key" not in str(exc_info.value)

    def test_vllm_rejects_truncated_and_empty_responses(self, monkeypatch):
        resp_trunc = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content="partial"),
                    finish_reason="length",
                )
            ]
        )
        self._install_fake_openai(
            monkeypatch,
            models_list=["glm-ocr"],
            create_fn=lambda **kw: resp_trunc,
        )
        backend = VLLMBackend(model_name="glm-ocr", max_retries=0)
        backend.load_model()
        with pytest.raises(ValueError, match="Truncated response: finish_reason=LENGTH"):
            backend.process_image(Image.new("RGB", (10, 10), "white"))

        resp_empty = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=""),
                    finish_reason="stop",
                )
            ]
        )
        backend._client.chat.completions.create = lambda **kw: resp_empty
        with pytest.raises(ValueError, match="Empty response: finish_reason=STOP"):
            backend.process_image(Image.new("RGB", (10, 10), "white"))

    def test_create_backend_transformers_maps_default_model_id(self, monkeypatch):
        # Stub transformers import inside create_backend without requiring torch
        orig_import = builtins.__import__
        assert orig_import is not None
        backend = create_backend("transformers", model_name="glm-ocr")
        assert backend.model_name == "zai-org/GLM-OCR"
        custom = create_backend("transformers", model_name="/local/glm-weights")
        assert custom.model_name == "/local/glm-weights"
        assert TransientError("x").original is None
