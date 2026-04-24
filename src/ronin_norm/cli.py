from __future__ import annotations

import asyncio
from pathlib import Path

import orjson
import typer

from ronin_norm.config import load_project_env
from ronin_norm.document import load_document
from ronin_norm.llm import LLMSettings, VLLMNormLLM
from ronin_norm.pipeline import NormAnalyzer, PipelineSettings


load_project_env()


app = typer.Typer(no_args_is_help=True, add_completion=False)


@app.command("analyze")
def analyze_command(
    source_path: Path = typer.Argument(..., exists=True, dir_okay=False),
    json_out: Path | None = typer.Option(None, "--json-out"),
    md_out: Path | None = typer.Option(None, "--md-out"),
    llm_base_url: str = typer.Option("http://127.0.0.1:8000", "--llm-base-url"),
    llm_model: str = typer.Option("llm-model", "--llm-model"),
    llm_disable_thinking: bool = typer.Option(True, "--llm-disable-thinking/--llm-allow-thinking"),
    batch_size: int = typer.Option(12, "--batch-size", min=1),
    max_issue_chars: int = typer.Option(1800, "--max-issue-chars", min=400),
) -> None:
    async def _run() -> None:
        document = load_document(source_path)
        llm = VLLMNormLLM(
            LLMSettings(
                base_url=llm_base_url,
                model=llm_model,
                disable_thinking=llm_disable_thinking,
            )
        )
        analyzer = NormAnalyzer(
            llm,
            PipelineSettings(batch_size=batch_size, max_issue_chars=max_issue_chars),
        )
        result = await analyzer.analyze(document)

        typer.echo(
            f"Документ: {result.filename or source_path.name} | "
            f"претензий: {result.issue_count} | кластеров: {result.cluster_count}"
        )
        for cluster in result.clusters[:10]:
            typer.echo(f"- {cluster.cluster_id}: {cluster.title} ({len(cluster.issue_ids)})")

        if json_out is not None:
            json_out.write_bytes(orjson.dumps(result.model_dump(), option=orjson.OPT_INDENT_2))
            typer.echo(f"JSON: {json_out.resolve()}")
        if md_out is not None and result.markdown is not None:
            md_out.write_text(result.markdown, encoding="utf-8")
            typer.echo(f"Markdown: {md_out.resolve()}")

    asyncio.run(_run())


@app.command("serve")
def serve_command(
    host: str = typer.Option("0.0.0.0", "--host"),
    port: int = typer.Option(9010, "--port"),
) -> None:
    import uvicorn

    uvicorn.run("ronin_norm.service:create_app", host=host, port=port, factory=True, reload=False)
