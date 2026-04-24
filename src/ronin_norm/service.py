from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import tempfile

from fastapi import FastAPI, File, HTTPException, UploadFile
import uvicorn

from ronin_norm.config import load_project_env
from ronin_norm.document import load_document
from ronin_norm.llm import LLMSettings, VLLMNormLLM
from ronin_norm.pipeline import NormAnalyzer, PipelineSettings
from ronin_norm.schemas import AnalyzeRequest, AnalyzeResponse, SourceDocument


load_project_env()


@dataclass(slots=True)
class ServiceSettings:
    host: str = "0.0.0.0"
    port: int = 9010
    llm_base_url: str = "http://127.0.0.1:8000"
    llm_model: str = "llm-model"
    llm_api_key: str | None = None
    llm_timeout_seconds: float = 180.0
    llm_disable_thinking: bool = True
    batch_size: int = 12
    max_issue_chars: int = 1800

    @classmethod
    def from_env(cls) -> "ServiceSettings":
        return cls(
            host=os.getenv("RONIN_NORM_HOST", "0.0.0.0"),
            port=int(os.getenv("RONIN_NORM_PORT", "9010")),
            llm_base_url=os.getenv("RONIN_NORM_LLM_BASE_URL", "http://127.0.0.1:8000"),
            llm_model=os.getenv("RONIN_NORM_LLM_MODEL", "llm-model"),
            llm_api_key=os.getenv("RONIN_NORM_LLM_API_KEY") or None,
            llm_timeout_seconds=float(os.getenv("RONIN_NORM_LLM_TIMEOUT", "180")),
            llm_disable_thinking=os.getenv("RONIN_NORM_LLM_DISABLE_THINKING", "1").strip().lower() not in {"0", "false", "no"},
            batch_size=int(os.getenv("RONIN_NORM_BATCH_SIZE", "12")),
            max_issue_chars=int(os.getenv("RONIN_NORM_MAX_ISSUE_CHARS", "1800")),
        )


def create_app(settings: ServiceSettings | None = None) -> FastAPI:
    service_settings = settings or ServiceSettings.from_env()
    llm = VLLMNormLLM(
        LLMSettings(
            base_url=service_settings.llm_base_url,
            model=service_settings.llm_model,
            api_key=service_settings.llm_api_key,
            timeout_seconds=service_settings.llm_timeout_seconds,
            disable_thinking=service_settings.llm_disable_thinking,
        )
    )
    analyzer = NormAnalyzer(
        llm,
        PipelineSettings(
            batch_size=service_settings.batch_size,
            max_issue_chars=service_settings.max_issue_chars,
        ),
    )

    app = FastAPI(title="RONIN NORM", version="0.1.0")

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/v1/analyze", response_model=AnalyzeResponse)
    async def analyze(request: AnalyzeRequest) -> AnalyzeResponse:
        document = SourceDocument(filename=request.filename, text=request.text)
        try:
            return await analyzer.analyze(document)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/v1/analyze-upload", response_model=AnalyzeResponse)
    async def analyze_upload(file: UploadFile = File(...)) -> AnalyzeResponse:
        suffix = Path(file.filename or "document.txt").suffix or ".txt"
        temp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
                temp_file.write(await file.read())
                temp_path = Path(temp_file.name)
            document = load_document(temp_path)
            if file.filename:
                document.filename = file.filename
            return await analyzer.analyze(document)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        finally:
            try:
                if temp_path is not None:
                    temp_path.unlink(missing_ok=True)
            except Exception:
                pass

    return app


app = create_app()


def main() -> None:
    settings = ServiceSettings.from_env()
    uvicorn.run(
        "ronin_norm.service:app",
        host=settings.host,
        port=settings.port,
        reload=False,
    )
