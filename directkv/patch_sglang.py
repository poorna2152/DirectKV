"""Installation hooks for the SGLang 0.4.9.post6 source layout."""

from importlib.metadata import version
from pathlib import Path
import sys


def replace_once(path, original, replacement):
    text = path.read_text()
    if replacement in text:
        return
    if text.count(original) != 1:
        raise RuntimeError(f"Unexpected SGLang source at {path}: {original!r}")
    path.write_text(text.replace(original, replacement, 1))


def main(site):
    if version("sglang") != "0.4.9.post6":
        raise RuntimeError("DirectKV installation requires SGLang 0.4.9.post6")
    root = site / "sglang" / "srt"
    model_runner = root / "model_executor" / "model_runner.py"
    marker = '        if self.server_args.attention_backend == "ascend" and not self.use_mla_backend:\n'
    replace_once(
        model_runner,
        marker,
        '''        from directkv_startup_hook import init_eager_opt_pool
        if init_eager_opt_pool(self):
            pass
''' + marker.replace('        if ', '        elif ', 1),
    )
    scheduler = root / "managers" / "scheduler.py"
    marker = "        ret[\"load\"] = self.get_load()\n"
    replace_once(
        scheduler, marker,
        '''        pool = self.token_to_kv_pool_allocator.get_kvcache()
        if hasattr(pool, "execution_rows"):
            from directkv_startup_hook import directkv_stats

            ret["directkv"] = directkv_stats(self, pool)

''' + marker,
    )
    # A chunked request can hold a radix lock between batches while both
    # waiting_queue and running_batch are empty.
    marker = ("            len(self.waiting_queue) == 0\n"
              "            and self.running_batch.is_empty()\n"
              "            and (self.pp_size")
    replace_once(
        scheduler, marker,
        marker.replace("            and self.running_batch", "            and self.chunked_req is None\n"
                       "            and self.running_batch"),
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
