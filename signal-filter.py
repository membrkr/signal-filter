#!/usr/bin/env python3
"""Extract and redact a single chat from Signal's native main.jsonl export.

Python 3.9+, standard library only. Output: .txt, .csv, or .jsonl.
Only message text, optional quoted text, time, and sender are exported.
"""

import argparse
import csv
import json
import os
import re
import sys
from datetime import date, datetime, timezone
from pathlib import Path


def iso_date(value):
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected YYYY-MM-DD") from exc


def records(path):
    with path.open("r", encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                result = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {number}") from exc
            if not isinstance(result, dict):
                raise ValueError(f"Expected an object on line {number}")
            yield result


def contact_name(contact, recipient_id):
    name = " ".join(
        str(contact.get(k) or "") for k in ("profileGivenName", "profileFamilyName")
    ).strip()
    return name or contact.get("e164") or f"Contact {recipient_id}"


def group_name(group, recipient_id):
    snapshot = group.get("snapshot") or {}
    title = snapshot.get("title") if isinstance(snapshot, dict) else None
    if isinstance(title, dict):
        title = title.get("title")
    return title or group.get("title") or f"Group {recipient_id}"


def load_index(path):
    people, chats, own_ids = {}, {}, set()
    first = True
    for obj in records(path):
        if first:
            first = False
            if str(obj.get("version")) != "1":
                raise ValueError("Expected a Signal main.jsonl v1 export")
            continue
        recipient = obj.get("recipient")
        if isinstance(recipient, dict) and "id" in recipient:
            rid = str(recipient["id"])
            if "self" in recipient:
                own_ids.add(rid)
                people[rid] = "Me"
            elif isinstance(recipient.get("contact"), dict):
                people[rid] = contact_name(recipient["contact"], rid)
            elif isinstance(recipient.get("group"), dict):
                people[rid] = group_name(recipient["group"], rid)
        chat = obj.get("chat")
        if isinstance(chat, dict) and "id" in chat and "recipientId" in chat:
            chats[str(chat["id"])] = str(chat["recipientId"])
    if not chats:
        raise ValueError("No chats found in the export")
    return people, chats, own_ids


def redactor(words_path, placeholder):
    """Build one-pass, case-insensitive replacements from a UTF-8 words file.

    Format (one entry per line):
        secret               -> [REDACTED] (or --placeholder value)
        Project Falcon - X   -> X

    The separator is a hyphen surrounded by whitespace. Matching is for whole
    words/phrases, not substrings. A single regex prevents replacement text
    from being replaced again by another rule.
    """
    replacements = {}
    for line_number, raw in enumerate(
        words_path.read_text(encoding="utf-8-sig").splitlines(), 1
    ):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = re.split(r"\s+-\s+", line, maxsplit=1)
        word = parts[0].strip()
        mask = parts[1].strip() if len(parts) == 2 else placeholder
        if not word or not mask:
            raise ValueError(f"Invalid redaction rule at line {line_number}")
        normalized = word.casefold()
        if normalized in replacements and replacements[normalized][1] != mask:
            raise ValueError(
                f"Conflicting redaction rules for {word!r} at line {line_number}"
            )
        replacements[normalized] = (word, mask)
    if not replacements:
        raise ValueError("The redaction words file is empty")

    rules = sorted(replacements.values(), key=lambda pair: len(pair[0]), reverse=True)
    # Named alternatives identify the rule reliably even for unusual Unicode case folds.
    masks = {f"rule_{i}": mask for i, (_, mask) in enumerate(rules)}
    alternatives = "|".join(
        f"(?P<rule_{i}>{re.escape(word)})" for i, (word, _) in enumerate(rules)
    )
    matcher = re.compile(r"(?<!\w)(?:" + alternatives + r")(?!\w)", re.IGNORECASE)
    return lambda s: matcher.sub(lambda match: masks[match.lastgroup], s)


def messages(path, chat_id, start, end, people, own_ids, redact):
    for obj in records(path):
        item = obj.get("chatItem")
        if not isinstance(item, dict) or str(item.get("chatId")) != chat_id:
            continue
        standard = item.get("standardMessage")
        if not isinstance(standard, dict):
            continue  # Skip calls, system events, stickers, etc.
        text = standard.get("text")
        body = text.get("body") if isinstance(text, dict) else None
        if not isinstance(body, str) or not body:
            continue  # Text-only export: no attachment-only messages.
        try:
            revisions = item.get("revisions") or []
            original = revisions[0] if revisions else item
            timestamp_ms = int(original["dateSent"])
            dt = datetime.fromtimestamp(timestamp_ms / 1000, timezone.utc).astimezone()
        except (KeyError, TypeError, ValueError, OverflowError, OSError):
            continue
        if (start is not None and dt.date() < start) or (
            end is not None and dt.date() > end
        ):
            continue
        author = str(item.get("authorId", ""))
        sender = (
            "Me"
            if author in own_ids or "outgoing" in item
            else people.get(author, "Unknown")
        )
        quote = standard.get("quote") or {}
        quote_text = quote.get("text") if isinstance(quote, dict) else None
        quoted = quote_text.get("body") if isinstance(quote_text, dict) else ""
        yield {
            "timestamp": dt.isoformat(timespec="seconds"),
            "sender": redact(sender),
            "message": redact(body),
            "quoted": redact(quoted) if isinstance(quoted, str) else "",
        }


def csv_safe(text):
    # Avoid Excel/Numbers interpreting chat content as a formula.
    return "'" + text if re.match(r"^\s*[=+@\-\t\r]", text) else text


def write_result(target, items):
    ext = target.suffix.lower()
    if ext not in {".txt", ".csv", ".jsonl"}:
        raise ValueError("Output filename must end in .txt, .csv, or .jsonl")
    # Exclusive creation prevents overwriting the original or any existing file;
    # chmod equivalent 0600 restricts access to the current user.
    fd = os.open(str(target), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    count = 0
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as out:
            writer = csv.writer(out) if ext == ".csv" else None
            if writer:
                writer.writerow(["timestamp", "sender", "message", "quoted"])
            for item in items:
                if ext == ".jsonl":
                    out.write(json.dumps(item, ensure_ascii=False) + "\n")
                elif writer:
                    writer.writerow(
                        [
                            csv_safe(item[k])
                            for k in ("timestamp", "sender", "message", "quoted")
                        ]
                    )
                else:
                    out.write(
                        f"[{item['timestamp']}] {item['sender']}: {item['message']}\n"
                    )
                    if item["quoted"]:
                        out.write(f"    [quoted] {item['quoted']}\n")
                count += 1
    except BaseException:
        target.unlink(missing_ok=True)
        raise
    return count


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", required=True, type=Path, help="main.jsonl or its folder")
    p.add_argument("--list", action="store_true", help="List chat IDs and names")
    p.add_argument("--chat", help="Chat ID selected from --list")
    p.add_argument(
        "--start", type=iso_date, help="Optional first date, YYYY-MM-DD (inclusive)"
    )
    p.add_argument(
        "--end", type=iso_date, help="Optional last date, YYYY-MM-DD (inclusive)"
    )
    p.add_argument(
        "--words", type=Path, help="UTF-8 file: 'word' or 'word - custom mask' per line"
    )
    p.add_argument("--placeholder", default="[REDACTED]")
    p.add_argument("--out", type=Path, help="Output .txt, .csv, or .jsonl")
    args = p.parse_args()

    source = args.input.expanduser()
    if source.is_dir():
        source = source / "main.jsonl"
    if not source.is_file():
        p.error(f"Input not found: {source}")
    try:
        people, chats, own_ids = load_index(source)
        if args.list:
            for cid, rid in sorted(
                chats.items(),
                key=lambda t: (0, int(t[0])) if t[0].isdigit() else (1, t[0]),
            ):
                print(f"{cid}\t{people.get(rid, 'Unknown chat')}")
            return
        if not all((args.chat, args.out, args.words)):
            p.error("Export requires --chat, --words, and --out")
        if args.chat not in chats:
            p.error(f"Unknown chat ID: {args.chat}. Run with --list first.")
        if args.start and args.end and args.start > args.end:
            p.error("--start must be on or before --end")
        target = args.out.expanduser()
        if target.resolve() == source.resolve():
            p.error("Output cannot be the original export file")
        redact = redactor(args.words.expanduser(), args.placeholder)
        count = write_result(
            target,
            messages(source, args.chat, args.start, args.end, people, own_ids, redact),
        )
        print(f"Saved {count} text messages to {target}")
        print("Source export was not changed.")
    except (OSError, ValueError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
