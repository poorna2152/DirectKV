"""Prepare immutable token-ID traces before any serving process starts."""

import hashlib
import json
import math
import random
from pathlib import Path


def json_lines(path, rows):
    path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows))


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prefix_length(first, second):
    return next((i for i, (a, b) in enumerate(zip(first, second)) if a != b),
                min(len(first), len(second)))


def fits(ids, output, context):
    # SGLang 0.4.9.post6 reserves one slot in max_req_len, one for
    # generation, and a larger margin when validating the prompt alone.
    return len(ids) + output <= context - 2 and len(ids) <= context - 6


def validate(rows, context):
    sessions = {}
    request_ids = set()
    for row in rows:
        rid, session = row["request_id"], row["session_id"]
        previous = sessions.get(session)
        ids = row["input_ids"]
        output = row["output_tokens"]
        if rid in request_ids or not ids or any(type(i) is not int or i < 0 for i in ids):
            raise ValueError(f"Invalid request ID or token IDs for {rid}")
        if type(output) is not int or output <= 0 or not fits(ids, output, context):
            raise ValueError(f"{rid} exceeds the context budget or has invalid output length")
        expected_turn = previous["turn"] + 1 if previous else 1
        shared = prefix_length(previous["input_ids"], ids) if previous else 0
        if row["turn"] != expected_turn or row["expected_shared_prefix"] != shared:
            raise ValueError(f"Invalid turn or shared prefix for {rid}")
        if (previous and row["arrival_s"] is not None) or (
            not previous and row["arrival_s"] is None
        ):
            raise ValueError(f"Invalid dependency timing for {rid}")
        timings = [row["wait_s"]] if previous else [row["wait_s"], row["arrival_s"]]
        if any(not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0
               for value in timings):
            raise ValueError(f"Invalid time for {rid}")
        sessions[session] = row
        request_ids.add(rid)
    if not rows:
        raise ValueError("Trace has no requests")
    return rows


def build(args, tokenizer, items=None, stats=None):
    rng = random.Random(args.seed)
    lengths = random.Random(args.seed + 1)
    arrival = 0.0
    rows = []

    def add(index, turn, ids, output, shared, wait=0):
        rows.append(dict(request_id=f"s{index:06d}-t{turn}", session_id=f"s{index:06d}",
                         turn=turn, input_ids=ids, output_tokens=output,
                         expected_shared_prefix=shared,
                         arrival_s=arrival if turn == 1 else None, wait_s=wait))

    def advance(rate):
        return rng.expovariate(rate) if rate else 0.0

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    if args.workload == "synthetic":
        tags = list(set(tokenizer.get_vocab().values()) - set(tokenizer.all_special_ids))
        tags.sort()
        rng.shuffle(tags)
        # Consume the same random numbers in each matched locality condition.
        if len(tags) < 2 * args.count + 1:
            raise ValueError("Tokenizer vocabulary is too small for distinct session tags")
        for i in range(args.count):
            prompt_n = int(lengths.choice(stats["prompt_tokens"])) if stats else args.prompt_tokens
            output = int(lengths.choice(stats["output_tokens"])) if stats else args.output_tokens
            wait = float(lengths.choice(stats["tool_wait_seconds"])) if stats else args.wait
            prompt_n = min(prompt_n, args.context - output - args.suffix_tokens - 2,
                           args.context - args.suffix_tokens - 6)
            if prompt_n < 2 or args.suffix_tokens < 1:
                raise ValueError("Two-turn trace needs space for the prefix, suffix and output")
            first = [tags[2 * i]] + lengths.choices(tags, k=prompt_n - 1)
            second = first + lengths.choices(tags, k=args.suffix_tokens)
            if args.no_reuse:
                second[0] = tags[2 * i + 1]
            add(i, 1, first, output, 0)
            add(i, 2, second, output, 0 if args.no_reuse else len(first), wait)
            arrival += advance(args.rate)
    else:
        indices = list(range(len(items)))
        rng.shuffle(indices)
        index = 0
        for idx in indices:
            item = items[idx]
            if args.workload == "alpaca":
                ids = encode((item["instruction"] + "\n" + item.get("input", "")).strip())
                output = min(args.output_tokens, len(encode(item["output"])))
                turns = [(ids, output, 0)]
            else:
                history = []
                turns = []
                messages = item.get("conversations", item.get("conversation", []))
                for user, assistant in zip(messages[::2], messages[1::2]):
                    if user["from"] not in ("human", "user") or assistant["from"] not in ("gpt", "assistant"):
                        break
                    ids = history + encode("\nUser: " + user["value"] + "\nAssistant:")
                    answer = encode(" " + assistant["value"])
                    output = min(args.output_tokens, len(answer))
                    if not ids or output < 1 or not fits(ids, output, args.context):
                        break
                    shared = prefix_length(turns[-1][0], ids) if turns else 0
                    if turns and shared != len(turns[-1][0]):
                        raise ValueError("Recorded conversation lost its token prefix")
                    turns.append((ids, output, shared))
                    history = ids + answer
                if len(turns) < 2:
                    continue
            if any(not ids or not output or not fits(ids, output, args.context)
                   for ids, output, _ in turns):
                continue
            for turn, (ids, output, shared) in enumerate(turns, 1):
                add(index, turn, ids, output, shared, args.wait if turn > 1 else 0)
            index += 1
            if index == args.count:
                break
            arrival += advance(args.rate)
        if index != args.count:
            raise ValueError(f"Dataset yielded {index}/{args.count} eligible sessions")
    return validate(rows, args.context)


def local_assets(model):
    return {name: digest(model / name) for name in (
        "config.json", "generation_config.json", "tokenizer_config.json",
        "special_tokens_map.json", "tokenizer.json", "vocab.json", "merges.txt",
        "pytorch_model.bin.index.json", "model.safetensors.index.json",
    ) if (model / name).is_file()}


def prepare(args):
    from importlib.metadata import version
    from transformers import AutoConfig, AutoTokenizer

    if args.count < 1 or args.output_tokens < 1 or args.context < 4:
        raise ValueError("Count, output length and context must be positive")
    if args.workload == "alpaca" and not args.rate:
        raise ValueError("Specify a positive --rate for Alpaca Poisson arrivals")
    if args.rate is not None and (not math.isfinite(args.rate) or args.rate <= 0):
        raise ValueError("--rate must be positive and finite")
    if (args.no_reuse or args.tracelab_stats) and args.workload != "synthetic":
        raise ValueError("No-reuse and TraceLab inputs are for synthetic workloads")
    local = Path(args.model).is_dir()
    model = str(Path(args.model).resolve()) if local else args.model
    config = AutoConfig.from_pretrained(model, revision=args.revision)
    revision = args.revision
    if local:
        recorded = Path(model) / "download_revision.txt"
        revision = revision or (recorded.read_text().strip() if recorded.is_file() else None)
        if not revision:
            raise ValueError("Local models require --revision or download_revision.txt")
    else:
        revision = config._commit_hash
        if not revision:
            raise ValueError("Could not resolve model to a Hugging Face commit")
    tokenizer = AutoTokenizer.from_pretrained(model, revision=None if local else revision)
    if args.context > config.max_position_embeddings:
        raise ValueError("Trace context exceeds the model position limit")
    dataset = json.loads(args.dataset.read_text()) if args.dataset else None
    if dataset is None and args.workload == "alpaca":
        from datasets import load_dataset
        dataset = load_dataset("tatsu-lab/alpaca", split="train")
    if dataset is None and args.workload == "sharegpt":
        raise ValueError("ShareGPT requires --dataset pointing to the conversation JSON")
    stats = json.loads(args.tracelab_stats.read_text()) if args.tracelab_stats else None
    rows = build(args, tokenizer, dataset, stats)
    first_ids = {r["input_ids"][0] for r in rows}
    vocab = set(tokenizer.get_vocab().values()) - set(tokenizer.all_special_ids)
    warmup_id = min(vocab - first_ids)
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    trace = out / "trace.jsonl"
    json_lines(trace, rows)
    write_json(out / "manifest.json", dict(
        schema=1, workload="TraceLab-informed synthetic" if stats else args.workload,
        model=model, model_revision=revision, tokenizer=model, tokenizer_revision=revision,
        tokenizer_class=type(tokenizer).__name__, transformers_version=version("transformers"),
        trace_sha256=digest(trace), context_limit=args.context, requests=len(rows),
        seed=args.seed, sessions=args.count, rate=args.rate, no_reuse=args.no_reuse,
        dataset_sha256=digest(args.dataset) if args.dataset else None,
        dataset_fingerprint=getattr(dataset, "_fingerprint", None),
        local_assets=local_assets(Path(model)) if local else None,
        tracelab_sha256=digest(args.tracelab_stats) if args.tracelab_stats else None,
        warmup_token_id=warmup_id,
    ))


def load(directory):
    manifest = json.loads((directory / "manifest.json").read_text())
    trace = directory / "trace.jsonl"
    if manifest["schema"] != 1 or digest(trace) != manifest["trace_sha256"]:
        raise ValueError("Trace hash or schema mismatch")
    rows = validate([json.loads(line) for line in trace.read_text().splitlines()],
                    manifest["context_limit"])
    if len(rows) != manifest["requests"]:
        raise ValueError("Trace request count differs from manifest")
    assets = manifest.get("local_assets")
    if assets is not None and assets != local_assets(Path(manifest["model"])):
        raise ValueError("Local model or tokenizer metadata differs from trace provenance")
    return manifest, rows
