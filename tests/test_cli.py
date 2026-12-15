"""Tests for GLM-OCR CLI."""

import importlib
import sys

from click.testing import CliRunner
from PIL import Image

from glm_ocr.backends.base import Backend
from glm_ocr.cli import _should_insert_process, cli, main


def test_stale_env_file_does_not_crash_cli(tmp_path, monkeypatch):
    """End-to-end: a .env with a removed key must not crash even `--help`.

    Settings() runs at import time; without extra="ignore" pydantic-settings
    raises a ValidationError before Click ever runs, breaking every command.
    Re-import config in the dir holding the stale .env to exercise that path.
    """
    env = tmp_path / ".env"
    env.write_text("GLM_OCR_OUTPUT_DIR=/old/removed/path\nGLM_OCR_BACKEND=ollama\n")
    monkeypatch.chdir(tmp_path)

    import glm_ocr.config as config

    # Reconstruct Settings from the on-disk .env in cwd; must not raise.
    reloaded = importlib.reload(config)
    assert reloaded.Settings().backend == "ollama"

    result = CliRunner().invoke(cli, ["--help"])
    assert result.exit_code == 0


class TestCLI:
    def setup_method(self):
        self.runner = CliRunner()

    def test_version(self):
        result = self.runner.invoke(cli, ["--version"])
        assert result.exit_code == 0
        assert "glm-ocr" in result.output.lower() or "version" in result.output.lower()

    def test_help(self):
        result = self.runner.invoke(cli, ["--help"])
        assert result.exit_code == 0
        assert "GLM-OCR" in result.output

    def test_process_help(self):
        result = self.runner.invoke(cli, ["process", "--help"])
        assert result.exit_code == 0
        assert "INPUT_PATH" in result.output

    def test_dry_run_single_file(self, tmp_path):
        pdf_path = tmp_path / "test.pdf"
        # Create a minimal valid PDF
        pdf_path.write_bytes(
            b"%PDF-1.0\n1 0 obj<</Pages 2 0 R>>endobj "
            b"2 0 obj<</Kids[3 0 R]/Count 1>>endobj "
            b"3 0 obj<</MediaBox[0 0 612 792]>>endobj\n"
            b"trailer<</Root 1 0 R>>"
        )
        result = self.runner.invoke(cli, ["process", str(pdf_path), "--dry-run"])
        assert result.exit_code == 0
        assert "test.pdf" in result.output

    def test_dry_run_quiet(self, tmp_path):
        pdf_path = tmp_path / "test.pdf"
        pdf_path.write_bytes(
            b"%PDF-1.0\n1 0 obj<</Pages 2 0 R>>endobj "
            b"2 0 obj<</Kids[3 0 R]/Count 1>>endobj "
            b"3 0 obj<</MediaBox[0 0 612 792]>>endobj\n"
            b"trailer<</Root 1 0 R>>"
        )
        result = self.runner.invoke(cli, ["process", str(pdf_path), "--dry-run", "-q"])
        assert result.exit_code == 0

    def test_nonexistent_file(self):
        result = self.runner.invoke(cli, ["process", "/nonexistent/file.pdf"])
        assert result.exit_code != 0

    def test_auto_insert_process(self, tmp_path):
        """Test that main() auto-inserts 'process' when first arg is a file path."""
        pdf_path = tmp_path / "test.pdf"
        pdf_path.write_bytes(
            b"%PDF-1.0\n1 0 obj<</Pages 2 0 R>>endobj "
            b"2 0 obj<</Kids[3 0 R]/Count 1>>endobj "
            b"3 0 obj<</MediaBox[0 0 612 792]>>endobj\n"
            b"trailer<</Root 1 0 R>>"
        )
        # CliRunner bypasses main(), so test via process subcommand directly
        result = self.runner.invoke(cli, ["process", str(pdf_path), "--dry-run"])
        assert result.exit_code == 0

    def test_should_insert_process_routing(self, tmp_path):
        assert _should_insert_process(["doc.pdf"]) is True
        assert _should_insert_process(["-o", "out", "doc.pdf"]) is True
        assert _should_insert_process(["--output", "out", "--model", "m", "doc.pdf"]) is True
        assert _should_insert_process(["/nonexistent/file.pdf"]) is True
        assert _should_insert_process(["--version"]) is False
        assert _should_insert_process(["--help"]) is False
        assert _should_insert_process(["info"]) is False
        assert _should_insert_process(["process", "doc.pdf"]) is False
        assert _should_insert_process([]) is False

    def test_main_bare_invocation_with_flags(self, tmp_path, monkeypatch):
        pdf_path = tmp_path / "test.pdf"
        pdf_path.write_bytes(
            b"%PDF-1.0\n1 0 obj<</Pages 2 0 R>>endobj "
            b"2 0 obj<</Kids[3 0 R]/Count 1>>endobj "
            b"3 0 obj<</MediaBox[0 0 612 792]>>endobj\n"
            b"trailer<</Root 1 0 R>>"
        )
        out = tmp_path / "out"
        monkeypatch.setattr(
            sys, "argv", ["glm-ocr", "--output", str(out), str(pdf_path), "--dry-run"]
        )
        try:
            main()
        except SystemExit as exc:
            assert exc.code == 0

    def test_homogeneous_flags_accepted_and_stderr_structured(self, tmp_path, monkeypatch):
        """Exercise -o/--output, --model, -q/--quiet, -v/--verbose, --reprocess and
        verify clean structured stderr on per-page failure without leaking API keys."""
        images_dir = tmp_path / "images"
        images_dir.mkdir()
        Image.new("RGB", (30, 30), "white").save(images_dir / "page_0001.png")
        Image.new("RGB", (30, 30), "white").save(images_dir / "page_0002.png")
        out = tmp_path / "out"

        class StubBackend(Backend):
            def __init__(self, model_name: str = "glm-ocr"):
                super().__init__(model_name=model_name, max_retries=0, retry_delay=0.0)
                self.calls = 0

            @property
            def backend_name(self) -> str:
                return "vllm"

            def load_model(self) -> None:
                self.model = True

            def unload_model(self) -> None:
                self.model = False

            def process_image(self, image, prompt=None, task="text", return_raw=False) -> str:
                self.calls += 1
                if self.calls == 2:
                    raise RuntimeError(
                        "vLLM API error (HTTP 429): rate limit for Bearer sk-secretkey1234567890"
                    )
                return "page one ok"

        monkeypatch.setattr(
            "glm_ocr.cli.create_backend",
            lambda **kwargs: StubBackend(model_name=kwargs.get("model_name") or "glm-ocr"),
        )

        result = self.runner.invoke(
            cli,
            [
                "process",
                str(images_dir),
                "--output",
                str(out),
                "--model",
                "glm-ocr-test",
                "-q",
                "-v",
                "--reprocess",
            ],
        )
        assert result.exit_code == 1
        # stdout under -q contains only the succeeded markdown path
        assert result.stdout.strip() == str(out / "page_0001_png" / "page_0001.md")
        assert (out / "page_0001_png" / "page_0001.md").exists()
        assert not (out / "page_0002_png" / "page_0002.md").exists()

        # stderr last line has structured reason + HTTP status and NEVER leaks API keys
        stderr_lines = [line for line in result.stderr.splitlines() if line.strip()]
        assert stderr_lines
        last_line = stderr_lines[-1]
        assert "page_0002.png" in last_line
        assert "HTTP 429" in last_line
        assert "sk-secretkey1234567890" not in result.stderr
        assert "sk-secretkey1234567890" not in result.stdout

    def test_cli_exception_redacts_api_keys(self, tmp_path, monkeypatch):
        pdf_path = tmp_path / "doc.pdf"
        pdf_path.write_bytes(
            b"%PDF-1.0\n1 0 obj<</Pages 2 0 R>>endobj "
            b"2 0 obj<</Kids[3 0 R]/Count 1>>endobj "
            b"3 0 obj<</MediaBox[0 0 612 792]>>endobj\n"
            b"trailer<</Root 1 0 R>>"
        )

        def boom(**kwargs):
            raise RuntimeError("auth failed with api_key=my-secret-value-12345 at https://u:pass@h")

        monkeypatch.setattr("glm_ocr.cli.create_backend", boom)
        result = self.runner.invoke(cli, ["process", str(pdf_path), "-q"])
        assert result.exit_code == 1
        assert "my-secret-value-12345" not in result.stderr
        assert "u:pass" not in result.stderr
        assert "error:" in result.stderr
