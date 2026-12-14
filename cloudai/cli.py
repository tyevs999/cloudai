"""cloudai CLI entry point."""

from __future__ import annotations

import sys
from pathlib import Path

import click
from rich.console import Console

from cloudai.config import VALID_KEYS, load_config, set_config_value
from cloudai.session import (
    create_session,
    delete_session,
    list_sessions,
    load_session,
)

console = Console()
err_console = Console(stderr=True)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_provider(provider_name: str, model: str, system_prompt: str):
    """Instantiate and return the requested provider."""
    from cloudai.providers import get_provider

    try:
        return get_provider(provider_name, model=model, system_prompt=system_prompt)
    except EnvironmentError as e:
        err_console.print(f"[red]Error:[/red] {e}")
        sys.exit(1)
    except ValueError as e:
        err_console.print(f"[red]Error:[/red] {e}")
        sys.exit(1)


def _resolve_opts(cfg, provider, model, system):
    """Merge CLI flags with config defaults."""
    p = provider or cfg["provider"]
    m = model or cfg["model"]
    s = system if system is not None else cfg["system_prompt"]
    return p, m, s


# ---------------------------------------------------------------------------
# Root group
# ---------------------------------------------------------------------------


@click.group()
@click.version_option(package_name="cloudai")
def main():
    """cloudai — free cloud AI from the command line.

    Supported providers: groq, gemini

    Set API keys as environment variables:

    \b
        export GROQ_API_KEY=your_key
        export GEMINI_API_KEY=your_key
    """


# ---------------------------------------------------------------------------
# ask — one-shot command
# ---------------------------------------------------------------------------


@main.command()
@click.argument("prompt", required=False)
@click.option("--provider", "-p", default=None, help="AI provider (groq, gemini).")
@click.option("--model", "-m", default=None, help="Model name.")
@click.option("--system", "-s", default=None, help="System prompt.")
@click.option("--no-stream", "no_stream", is_flag=True, default=False,
              help="Return full response instead of streaming.")
def ask(prompt, provider, model, system, no_stream):
    """Send a one-shot prompt and print the response.

    PROMPT can be omitted to read from stdin (pipe-friendly):

    \b
        echo "What is 2+2?" | cloudai ask
        cloudai ask "What is the capital of France?"
    """
    cfg = load_config()
    provider_name, model_name, system_prompt = _resolve_opts(cfg, provider, model, system)
    stream = not no_stream and cfg["stream"]

    # Read from stdin if no prompt given or prompt is "-"
    if not prompt or prompt == "-":
        if sys.stdin.isatty():
            err_console.print("[yellow]Reading from stdin — type your prompt and press Ctrl+D.[/yellow]")
        prompt = sys.stdin.read().strip()

    if not prompt:
        err_console.print("[red]Error:[/red] No prompt provided.")
        sys.exit(1)

    prov = _make_provider(provider_name, model_name, system_prompt)

    messages: list[dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    try:
        if stream:
            for chunk in prov.chat(messages, stream=True):
                print(chunk, end="", flush=True)
            print()
        else:
            with console.status("[dim]Thinking…[/dim]", spinner="dots"):
                result = prov.chat(messages, stream=False)
            console.print(result)
    except EnvironmentError as e:
        err_console.print(f"[red]Error:[/red] {e}")
        sys.exit(1)
    except Exception as e:
        err_console.print(f"[red]Provider error:[/red] {e}")
        sys.exit(1)


# ---------------------------------------------------------------------------
# chat — interactive REPL
# ---------------------------------------------------------------------------


@main.command()
@click.option("--session", "-n", "session_name", default=None,
              help="Named session to load or create.")
@click.option("--provider", "-p", default=None, help="AI provider (groq, gemini).")
@click.option("--model", "-m", default=None, help="Model name.")
@click.option("--system", "-s", default=None, help="System prompt.")
def chat(session_name, provider, model, system):
    """Start an interactive chat session.

    Use --session to resume a named conversation:

    \b
        cloudai chat
        cloudai chat --session myproject
        cloudai chat --session myproject --provider gemini
    """
    from cloudai.repl import run_repl

    cfg = load_config()
    provider_name, model_name, system_prompt = _resolve_opts(cfg, provider, model, system)

    # Resolve session
    if session_name:
        try:
            session = load_session(session_name)
            # CLI flags override stored session settings
            if provider:
                session["provider"] = provider_name
            if model:
                session["model"] = model_name
            if system is not None:
                session["system_prompt"] = system_prompt
            console.print(
                f"[dim]Resumed session '[cyan]{session_name}[/cyan]' "
                f"({len(session['messages'])} messages).[/dim]"
            )
        except FileNotFoundError:
            session = create_session(
                session_name,
                provider=provider_name,
                model=model_name,
                system_prompt=system_prompt,
            )
            console.print(f"[dim]Created new session '[cyan]{session_name}[/cyan]'.[/dim]")
    else:
        # Anonymous in-memory session
        session = {
            "name": "_anon",
            "provider": provider_name,
            "model": model_name,
            "system_prompt": system_prompt,
            "messages": [],
        }

    prov = _make_provider(
        session["provider"], session["model"], session["system_prompt"]
    )
    run_repl(provider=prov, session=session)


# ---------------------------------------------------------------------------
# config subcommands
# ---------------------------------------------------------------------------


@main.group("config")
def config_group():
    """Manage cloudai configuration."""


@config_group.command("show")
def config_show():
    """Print the current configuration."""
    import yaml

    cfg = load_config()
    path_str = str(Path.home() / ".config" / "cloudai" / "config.yaml")
    console.print(f"[dim]Config file: {path_str}[/dim]\n")
    for key, val in sorted(cfg.items()):
        console.print(f"  [cyan]{key}[/cyan] = {val}")


@config_group.command("set")
@click.argument("key")
@click.argument("value")
def config_set(key, value):
    """Set a configuration value.

    Valid keys: provider, model, system_prompt, stream

    \b
        cloudai config set provider gemini
        cloudai config set model gemini-1.5-flash
        cloudai config set stream false
    """
    try:
        set_config_value(key, value)
        console.print(f"[dim]Set [cyan]{key}[/cyan] = {value}[/dim]")
    except (KeyError, ValueError) as e:
        err_console.print(f"[red]Error:[/red] {e}")
        sys.exit(1)


# ---------------------------------------------------------------------------
# sessions subcommands
# ---------------------------------------------------------------------------


@main.group("sessions")
def sessions_group():
    """Manage saved chat sessions."""


@sessions_group.command("list")
def sessions_list():
    """List all saved sessions."""
    names = list_sessions()
    if not names:
        console.print("[dim]No saved sessions.[/dim]")
    else:
        console.print("[bold]Saved sessions:[/bold]")
        for name in names:
            console.print(f"  [cyan]{name}[/cyan]")


@sessions_group.command("delete")
@click.argument("name")
@click.option("--yes", "-y", is_flag=True, help="Skip confirmation prompt.")
def sessions_delete(name, yes):
    """Delete a saved session by name."""
    if not yes:
        click.confirm(f"Delete session '{name}'?", abort=True)
    try:
        delete_session(name)
        console.print(f"[dim]Deleted session '[cyan]{name}[/cyan]'.[/dim]")
    except FileNotFoundError as e:
        err_console.print(f"[red]Error:[/red] {e}")
        sys.exit(1)
