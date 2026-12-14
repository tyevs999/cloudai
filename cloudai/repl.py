"""Interactive REPL for cloudai."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from rich.console import Console
from rich.markup import escape

from cloudai.session import (
    Session,
    append_message,
    create_session,
    delete_session,
    list_sessions,
    load_session,
    save_session,
)

if TYPE_CHECKING:
    from cloudai.providers.base import Provider

console = Console()

HELP_TEXT = """\
[bold]cloudai chat commands[/bold]

  [cyan]/help[/cyan]              Show this help
  [cyan]/exit[/cyan], [cyan]/quit[/cyan]      End the session
  [cyan]/clear[/cyan]             Clear conversation history
  [cyan]/system <text>[/cyan]     Set the system prompt for this session
  [cyan]/save <name>[/cyan]       Save conversation as a named session
  [cyan]/load <name>[/cyan]       Load a named session (replaces current history)
  [cyan]/list[/cyan]              List all saved sessions
  [cyan]/delete <name>[/cyan]     Delete a named session

  Any other input is sent to the AI.
"""


# ---------------------------------------------------------------------------
# Command parsing
# ---------------------------------------------------------------------------


def parse_command(line: str) -> tuple[str, str]:
    """Split a /command line into (command, rest).

    Returns ("", line) if the line is not a command.
    """
    stripped = line.strip()
    if not stripped.startswith("/"):
        return "", stripped
    parts = stripped.split(None, 1)
    cmd = parts[0].lower()
    rest = parts[1] if len(parts) > 1 else ""
    return cmd, rest


# ---------------------------------------------------------------------------
# Main REPL entry point
# ---------------------------------------------------------------------------


def run_repl(
    provider: "Provider",
    session: Session,
    sessions_base: Path | None = None,
) -> None:
    """Run the interactive REPL loop.

    Args:
        provider:      Configured AI provider instance.
        session:       Active session dict (mutated in place).
        sessions_base: Override for session storage directory (tests).
    """
    console.print(
        f"\n[bold green]cloudai[/bold green] — "
        f"[dim]{provider.name}[/dim] / [dim]{provider.model}[/dim]\n"
        f"Type [cyan]/help[/cyan] for commands, [cyan]/exit[/cyan] to quit.\n"
    )

    while True:
        try:
            user_input = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]Goodbye.[/dim]")
            break

        if not user_input:
            continue

        cmd, rest = parse_command(user_input)

        # ----------------------------------------------------------------
        # Built-in commands
        # ----------------------------------------------------------------
        if cmd in ("/exit", "/quit"):
            console.print("[dim]Goodbye.[/dim]")
            break

        elif cmd == "/help":
            console.print(HELP_TEXT)

        elif cmd == "/clear":
            session["messages"].clear()
            save_session(session, base=sessions_base)
            console.print("[dim]Conversation history cleared.[/dim]")

        elif cmd == "/system":
            if not rest:
                console.print("[yellow]Usage: /system <prompt text>[/yellow]")
            else:
                session["system_prompt"] = rest
                provider.system_prompt = rest
                save_session(session, base=sessions_base)
                console.print(f"[dim]System prompt updated.[/dim]")

        elif cmd == "/save":
            if not rest:
                console.print("[yellow]Usage: /save <name>[/yellow]")
            else:
                try:
                    # Try to create; if exists, overwrite via save_session
                    try:
                        new_s = create_session(
                            rest,
                            provider=session["provider"],
                            model=session["model"],
                            system_prompt=session["system_prompt"],
                            base=sessions_base,
                        )
                    except FileExistsError:
                        new_s = load_session(rest, base=sessions_base)
                        new_s["messages"] = session["messages"]
                        new_s["system_prompt"] = session["system_prompt"]

                    new_s["messages"] = list(session["messages"])
                    save_session(new_s, base=sessions_base)
                    # Update current session's name
                    session["name"] = rest
                    save_session(session, base=sessions_base)
                    console.print(f"[dim]Saved as '[cyan]{rest}[/cyan]'.[/dim]")
                except ValueError as e:
                    console.print(f"[red]{e}[/red]")

        elif cmd == "/load":
            if not rest:
                console.print("[yellow]Usage: /load <name>[/yellow]")
            else:
                try:
                    loaded = load_session(rest, base=sessions_base)
                    # Replace current session contents
                    session["name"] = loaded["name"]
                    session["provider"] = loaded["provider"]
                    session["model"] = loaded["model"]
                    session["system_prompt"] = loaded["system_prompt"]
                    session["messages"] = loaded["messages"]
                    provider.system_prompt = loaded["system_prompt"]
                    console.print(
                        f"[dim]Loaded '[cyan]{rest}[/cyan]' "
                        f"({len(session['messages'])} messages).[/dim]"
                    )
                except FileNotFoundError as e:
                    console.print(f"[red]{e}[/red]")

        elif cmd == "/list":
            names = list_sessions(base=sessions_base)
            if not names:
                console.print("[dim]No saved sessions.[/dim]")
            else:
                console.print("[bold]Saved sessions:[/bold]")
                for n in names:
                    marker = " [green]◀ current[/green]" if n == session["name"] else ""
                    console.print(f"  [cyan]{n}[/cyan]{marker}")

        elif cmd == "/delete":
            if not rest:
                console.print("[yellow]Usage: /delete <name>[/yellow]")
            else:
                try:
                    delete_session(rest, base=sessions_base)
                    console.print(f"[dim]Deleted session '[cyan]{rest}[/cyan]'.[/dim]")
                except FileNotFoundError as e:
                    console.print(f"[red]{e}[/red]")

        elif cmd and cmd not in (
            "/exit", "/quit", "/help", "/clear", "/system",
            "/save", "/load", "/list", "/delete",
        ):
            console.print(
                f"[yellow]Unknown command '{escape(cmd)}'. "
                f"Type /help for available commands.[/yellow]"
            )

        else:
            # ----------------------------------------------------------------
            # Regular chat message
            # ----------------------------------------------------------------
            append_message(session, "user", user_input)

            # Build messages with system prompt at the top if set
            messages: list[dict[str, str]] = []
            if session["system_prompt"]:
                messages.append({"role": "system", "content": session["system_prompt"]})
            messages.extend(session["messages"])

            try:
                console.print(f"\n[bold]{provider.name}>[/bold] ", end="")
                full_response = ""

                stream = provider.chat(messages, stream=True)
                for chunk in stream:
                    print(chunk, end="", flush=True)
                    full_response += chunk

                print()  # newline after streamed response
                append_message(session, "assistant", full_response)
                save_session(session, base=sessions_base)

            except EnvironmentError as e:
                console.print(f"\n[red]Error: {e}[/red]")
            except Exception as e:
                console.print(f"\n[red]Provider error: {escape(str(e))}[/red]")
