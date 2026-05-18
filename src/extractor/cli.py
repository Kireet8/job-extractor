"""CLI entry point.

Commands:
    extractor extract PATH [--strategy NAME]
    extractor eval [--strategy NAME] [--out DIR]
    extractor compare [--out DIR]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import click
from rich.console import Console
from rich.table import Table

from .client import LLMClient
from .eval import (
    ALL_SCORED_FIELDS,
    StrategyReport,
    load_dataset,
    report_to_json,
    run_eval,
)
from .strategies import all_strategies, get_strategy

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RAW = REPO_ROOT / "data" / "raw"
DEFAULT_LABELS = REPO_ROOT / "data" / "labels"
DEFAULT_RESULTS = REPO_ROOT / "results"

console = Console()


@click.group()
def cli() -> None:
    """Structured extraction from job postings."""


@cli.command("extract")
@click.argument("path", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option(
    "--strategy",
    "strategy_name",
    default="single_shot",
    show_default=True,
    help="Extraction strategy to use.",
)
def extract_cmd(path: Path, strategy_name: str) -> None:
    """Extract structured data from a single job posting file."""
    text = path.read_text(encoding="utf-8")
    strategy = get_strategy(strategy_name)
    client = LLMClient()
    result = strategy.extract(text, client)
    if result.posting is None:
        console.print(f"[red]Failed to parse:[/red] {result.parse_error}")
        console.print("\n[dim]Raw response:[/dim]")
        console.print(result.raw_response)
        sys.exit(1)
    click.echo(result.posting.model_dump_json(indent=2))


@cli.command("eval")
@click.option("--strategy", "strategy_name", default="single_shot", show_default=True)
@click.option("--raw", type=click.Path(path_type=Path), default=DEFAULT_RAW, show_default=True)
@click.option(
    "--labels", type=click.Path(path_type=Path), default=DEFAULT_LABELS, show_default=True
)
@click.option("--out", type=click.Path(path_type=Path), default=DEFAULT_RESULTS, show_default=True)
def eval_cmd(strategy_name: str, raw: Path, labels: Path, out: Path) -> None:
    """Run a single strategy over the labeled set and write results."""
    examples = load_dataset(raw, labels)
    if not examples:
        console.print(f"[red]No labeled examples found in[/red] {labels}")
        sys.exit(1)
    console.print(f"Running [bold]{strategy_name}[/bold] on {len(examples)} examples...")
    report = run_eval(examples, strategy_name)
    _print_report(report)
    out.mkdir(parents=True, exist_ok=True)
    out_path = out / f"{strategy_name}.json"
    out_path.write_text(report_to_json(report))
    console.print(f"\n[green]Wrote[/green] {out_path}")


@cli.command("compare")
@click.option("--raw", type=click.Path(path_type=Path), default=DEFAULT_RAW, show_default=True)
@click.option(
    "--labels", type=click.Path(path_type=Path), default=DEFAULT_LABELS, show_default=True
)
@click.option("--out", type=click.Path(path_type=Path), default=DEFAULT_RESULTS, show_default=True)
def compare_cmd(raw: Path, labels: Path, out: Path) -> None:
    """Run every strategy and print a side-by-side comparison."""
    examples = load_dataset(raw, labels)
    if not examples:
        console.print(f"[red]No labeled examples found in[/red] {labels}")
        sys.exit(1)
    out.mkdir(parents=True, exist_ok=True)
    reports: list[StrategyReport] = []
    for strat in all_strategies():
        console.print(f"Running [bold]{strat.name}[/bold] on {len(examples)} examples...")
        rep = run_eval(examples, strat.name)
        reports.append(rep)
        (out / f"{strat.name}.json").write_text(report_to_json(rep))

    _print_comparison(reports)
    summary_path = out / "summary.md"
    summary_path.write_text(_markdown_summary(reports))
    console.print(f"\n[green]Wrote[/green] {summary_path}")


def _print_report(rep: StrategyReport) -> None:
    table = Table(title=f"{rep.strategy} — per-field F1")
    table.add_column("Field")
    table.add_column("F1", justify="right")
    for f_name in ALL_SCORED_FIELDS:
        table.add_row(f_name, f"{rep.per_field_f1[f_name]:.3f}")
    table.add_row("[bold]macro F1[/bold]", f"[bold]{rep.macro_f1:.3f}[/bold]")
    console.print(table)
    console.print(
        f"parsed: {rep.n_parsed}/{rep.n_examples}  "
        f"input_tok: {rep.total_input_tokens}  "
        f"output_tok: {rep.total_output_tokens}  "
        f"latency: {rep.total_latency_s:.1f}s"
    )


def _print_comparison(reports: list[StrategyReport]) -> None:
    table = Table(title="Strategy comparison (per-field F1)")
    table.add_column("Field")
    for r in reports:
        table.add_column(r.strategy, justify="right")
    for f_name in ALL_SCORED_FIELDS:
        row = [f_name]
        vals = [r.per_field_f1[f_name] for r in reports]
        best = max(vals)
        for v in vals:
            cell = f"{v:.3f}"
            row.append(f"[bold green]{cell}[/bold green]" if v == best else cell)
        table.add_row(*row)
    macro_row = ["[bold]macro F1[/bold]"]
    macros = [r.macro_f1 for r in reports]
    best = max(macros)
    for v in macros:
        cell = f"{v:.3f}"
        macro_row.append(f"[bold green]{cell}[/bold green]" if v == best else cell)
    table.add_row(*macro_row)
    console.print(table)

    cost_table = Table(title="Cost & latency")
    cost_table.add_column("Strategy")
    cost_table.add_column("Parsed", justify="right")
    cost_table.add_column("Input tok", justify="right")
    cost_table.add_column("Output tok", justify="right")
    cost_table.add_column("Total latency (s)", justify="right")
    for r in reports:
        cost_table.add_row(
            r.strategy,
            f"{r.n_parsed}/{r.n_examples}",
            str(r.total_input_tokens),
            str(r.total_output_tokens),
            f"{r.total_latency_s:.1f}",
        )
    console.print(cost_table)


def _markdown_summary(reports: list[StrategyReport]) -> str:
    """Write a markdown summary that can be committed to results/."""
    lines: list[str] = []
    lines.append("# Strategy comparison\n")
    lines.append(f"_{reports[0].n_examples} labeled examples._\n")
    headers = ["Field"] + [r.strategy for r in reports]
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("|" + "|".join(["---"] * len(headers)) + "|")
    for f_name in ALL_SCORED_FIELDS:
        row = [f_name] + [f"{r.per_field_f1[f_name]:.3f}" for r in reports]
        lines.append("| " + " | ".join(row) + " |")
    macro_row = ["**macro F1**"] + [f"**{r.macro_f1:.3f}**" for r in reports]
    lines.append("| " + " | ".join(macro_row) + " |")
    lines.append("")
    lines.append("## Cost")
    lines.append("| Strategy | Parsed | Input tokens | Output tokens | Latency (s) |")
    lines.append("|---|---|---|---|---|")
    for r in reports:
        lines.append(
            f"| {r.strategy} | {r.n_parsed}/{r.n_examples} | {r.total_input_tokens} | "
            f"{r.total_output_tokens} | {r.total_latency_s:.1f} |"
        )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    cli()
