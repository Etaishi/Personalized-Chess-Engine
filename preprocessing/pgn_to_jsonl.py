"""Convert user-supplied PGN files into the ALLIE fine-tuning JSONL format.

Drop your PGN file(s) into ``data/`` and run::

    python preprocessing/pgn_to_jsonl.py

Every ``data/*.pgn`` becomes ``data/<player>.jsonl``. The player name is taken
from ``--player`` when given, otherwise from the PGN file name (``<player>.pgn``),
and if that name does not appear in the games it is inferred from the most
frequent ``White``/``Black`` header.

One output line per game, with the keys ALLIE expects plus ``player-color``:

    time-control, white-elo, black-elo, result, termination,
    moves-uci, moves-seconds, player-color

``moves-seconds`` is emitted as zeros: the ``%clk`` annotations are not read.
The input PGN is converted as-is; pre-cut the games yourself if you need a
specific time-control protocol.

Usage:
    python preprocessing/pgn_to_jsonl.py
    python preprocessing/pgn_to_jsonl.py --input data/PLAYER.pgn --player PLAYER
    python preprocessing/pgn_to_jsonl.py --input_dir player_games --output_dir data
"""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import chess
from tqdm import tqdm

VALID_TIME_CONTROLS = {
    "180+0", "180+1", "180+2", "180+3", "180+4", "180+5",
    "240+0", "240+1", "240+2", "240+3", "240+4", "240+5",
    "300+0", "300+1", "300+2", "300+3", "300+4", "300+5",
    "360+0", "360+1", "360+2", "360+3", "360+4", "360+5",
    "420+0", "420+1", "420+2", "420+3", "420+4", "420+5",
    "480+0", "480+1", "480+2", "480+3", "480+4", "480+5",
}

PLAYER_HEADER_RE = re.compile(r'\[(White|Black)\s+"([^"]*)"\]')


def parse_moves_to_uci(moves_text):
    """Parse a PGN movetext string into a list of UCI moves.

    Returns ``None`` if any SAN token fails to parse, so a corrupt game is
    dropped rather than silently truncated.
    """
    clean = re.sub(r"\{[^}]*\}", "", moves_text)
    clean = re.sub(r"\d+\.+", "", clean)
    clean = re.sub(r"(1-0|0-1|1/2-1/2|\*)", "", clean)
    clean = re.sub(r"[!?]", "", clean)

    tokens = clean.split()
    if not tokens:
        return None

    board = chess.Board()
    uci_moves = []

    for token in tokens:
        token = token.rstrip("+#")
        if not token:
            continue
        try:
            move = board.parse_san(token)
            uci_moves.append(move.uci())
            board.push(move)
        except Exception:
            return None

    return uci_moves if uci_moves else None


def detect_player_name(content, fallback):
    """Pick the player name from the PGN headers when the file name is generic."""
    counts = Counter()
    for match in PLAYER_HEADER_RE.finditer(content):
        name = match.group(2).strip()
        if name and name not in ("?", "-"):
            counts[name] += 1
    if not counts:
        return fallback
    return counts.most_common(1)[0][0]


def parse_pgn_file(pgn_path, max_games, player_name):
    """Return ``(records, player_name)`` for one PGN file.

    ``player_name`` may be ``None``: the name is then resolved from the file
    stem first and from the game headers if that name is not present.
    """
    with open(pgn_path, "r", encoding="utf-8", errors="ignore") as f:
        content = f.read()

    fallback = pgn_path.stem
    if player_name is None:
        player_name = fallback
        if not PLAYER_HEADER_RE.search(content) or not _name_is_playing(content, player_name):
            player_name = detect_player_name(content, fallback)

    records = []

    game_chunks = re.split(r"(?=\[Event )", content.strip())

    for chunk in game_chunks:
        if len(records) >= max_games:
            break

        chunk = chunk.strip()
        if not chunk:
            continue

        headers = {}
        move_lines = []
        for line in chunk.splitlines():
            line = line.strip()
            if line.startswith("["):
                m = re.match(r'\[(\w+)\s+"([^"]*)"\]', line)
                if m:
                    headers[m.group(1)] = m.group(2)
            elif line:
                move_lines.append(line)

        if not move_lines:
            continue

        moves_text = " ".join(move_lines)

        try:
            white_elo = int(headers.get("WhiteElo", "?"))
            black_elo = int(headers.get("BlackElo", "?"))
        except ValueError:
            continue

        result = headers.get("Result", "*")
        if result not in ("1-0", "0-1", "1/2-1/2"):
            continue

        time_control = headers.get("TimeControl", "-")
        if time_control not in VALID_TIME_CONTROLS:
            continue

        white_player = headers.get("White", "")
        black_player = headers.get("Black", "")
        if white_player.lower() == player_name.lower():
            player_color = "white"
        elif black_player.lower() == player_name.lower():
            player_color = "black"
        else:
            continue

        uci_moves = parse_moves_to_uci(moves_text)
        if uci_moves is None:
            continue

        records.append(
            {
                "time-control": time_control,
                "white-elo": white_elo,
                "black-elo": black_elo,
                "result": result,
                "termination": headers.get("Termination", "Normal"),
                "moves-uci": " ".join(uci_moves),
                "moves-seconds": [0] * len(uci_moves),
                "player-color": player_color,
            }
        )

    return records, player_name


def _name_is_playing(content, name):
    """True if ``name`` appears as a White/Black header in the PGN."""
    lowered = name.lower()
    return any(
        match.group(2).strip().lower() == lowered
        for match in PLAYER_HEADER_RE.finditer(content)
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--input_dir", default="data", help="dir of <player>.pgn (default: data)")
    parser.add_argument("--input", default=None, help="single PGN file; overrides --input_dir")
    parser.add_argument("--output_dir", default="data", help="dir for <player>.jsonl (default: data)")
    parser.add_argument("--player", default=None,
                        help="target player name; default: file stem / most frequent header")
    parser.add_argument("--max_games", type=int, default=5000)
    parser.add_argument("--min_games", type=int, default=100)
    parser.add_argument("--players", default=None, help="comma-separated subset of file stems")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.input:
        input_path = Path(args.input)
        if not input_path.is_file():
            print(f"ERROR: input file not found: {input_path}")
            return
        pgn_files = [input_path]
    else:
        input_dir = Path(args.input_dir)
        pgn_files = sorted(input_dir.glob("*.pgn"))
        if not pgn_files:
            print(f"ERROR: no PGN files in {input_dir}")
            return

    player_filter = None
    if args.players:
        player_filter = {p.strip() for p in args.players.split(",")}
        print(f"filter: {player_filter}")
        pgn_files = [f for f in pgn_files if f.stem in player_filter]
        print(f"{len(pgn_files)} players found: {[f.stem for f in pgn_files]}")

    if args.player and len(pgn_files) > 1:
        print("ERROR: --player is only valid for a single input file")
        return

    print(f"{len(pgn_files)} PGN file(s) found.")
    print(f"max {args.max_games} games/player, min {args.min_games}\n")

    total_written = 0
    skipped = 0
    failed = 0

    for pgn_path in tqdm(pgn_files, desc="processing"):
        try:
            records, player_name = parse_pgn_file(pgn_path, args.max_games, args.player)
        except Exception as e:
            tqdm.write(f"  error: {pgn_path.name} - {e}")
            failed += 1
            continue

        output_path = output_dir / f"{player_name}.jsonl"

        if output_path.exists():
            tqdm.write(f"  skip: {player_name} already exists")
            continue

        if len(records) < args.min_games:
            tqdm.write(f"  skip: {player_name} ({len(records)} < {args.min_games})")
            skipped += 1
            continue

        white_count = sum(1 for r in records if r["player-color"] == "white")
        black_count = sum(1 for r in records if r["player-color"] == "black")

        with open(output_path, "w", encoding="utf-8") as f:
            for record in records:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

        total_written += len(records)
        tqdm.write(
            f"  ok: {player_name} -> {len(records)} games "
            f"(white: {white_count}, black: {black_count})"
        )

    print(f"\n{'=' * 50}")
    print(
        f"processed: {len(pgn_files) - skipped - failed} | "
        f"skipped: {skipped} | failed: {failed}"
    )
    print(f"total written: {total_written} games")
    print(f"output: {output_dir}")


if __name__ == "__main__":
    main()
