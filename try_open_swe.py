import json
import os
import time

import requests
from datasets import load_dataset
from transformers import AutoTokenizer

model_path = os.environ["DIRECTKV_OPT_MODEL"]
server = os.environ.get("SGLANG_URL", "http://127.0.0.1:30000")
tokenizer = AutoTokenizer.from_pretrained(model_path)
output_tokens = 16
context_limit = 1536

dataset = load_dataset(
    "nvidia/Open-SWE-Traces", "v2.0",
    split="claudecode", streaming=True,
)

for row in dataset.take(200):
    messages = row["messages"]
    if isinstance(messages, str):
        messages = json.loads(messages)

    first_assistant = next(
        (i for i, msg in enumerate(messages) if msg["role"] == "assistant"),
        None,
    )
    if first_assistant is None or first_assistant == 0:
        continue

    next_assistant = next(
        (i for i in range(first_assistant + 1, len(messages))
         if messages[i]["role"] == "assistant"),
        len(messages),
    )
    recorded_step = messages[first_assistant:next_assistant]
    if not any(msg["role"] == "tool" for msg in recorded_step):
        continue

    # Encode the original history once so its token IDs match exactly.
    first_ids = tokenizer.encode(
        json.dumps(messages[:first_assistant], ensure_ascii=False)
    )
    extra_ids = tokenizer.encode(
        "\nRecorded assistant action and tool results:\n"
        + json.dumps(recorded_step, ensure_ascii=False),
        add_special_tokens=False,
    )
    second_ids = first_ids + extra_ids

    if len(second_ids) + output_tokens <= context_limit:
        break
else:
    raise SystemExit("No suitable trajectory found in the first 200 records.")

print("Trajectory:", row["trajectory_id"])
print(f"Prompt lengths: {len(first_ids)}, {len(second_ids)}")
print(f"Known shared prefix: {len(first_ids)} tokens")

for turn, ids in enumerate((first_ids, second_ids), start=1):
    if turn == 2:
        time.sleep(1)

    response = requests.post(
        f"{server}/generate",
        json={
            "input_ids": ids,
            "sampling_params": {
                "temperature": 0,
                "max_new_tokens": output_tokens,
                "ignore_eos": True,
            },
        },
        timeout=120,
    )
    response.raise_for_status()
    print(f"Turn {turn} server metadata:", response.json().get("meta_info"))