# Sampling configurations for `--provider-config`

These are the local LM Studio and Unsloth Studio sampling configurations used in recorded sweeps
and diagnostics in `docs/`. They are tracked
because a figure whose sampling is not stated cannot be compared, and until
2026-08-31 they lived only in the gitignored `runs/` tree — so the numbers were
published and the sampler that produced them was not.

**Why these files exist at all.** LM Studio applies its own Inference panel to
any parameter the client omits, and `configuration_sha256` cannot see it. Two
runs at an identical configuration hash can therefore have been produced under
different samplers, with nothing in the artifact saying so. Sending the values
explicitly is the only way to close that, and `--provider-config` is how they
are sent. `docs/analysis_tools.md` and the operator skill both record the
measurement behind this: `repeat_penalty` is a logit modifier applied *before*
selection, so even greedy decoding is not immune to LM Studio's 1.1 default.

**Each file holds that model's own published values, not a house style.**
`top_k`/`top_p` truncate a distribution and are no-ops only at temperature 0, so
at the temperature these sweeps use they are part of the measurement. Copying
one model's file onto another model is a silent change of sampler.

| file | source of the values |
| --- | --- |
| `gemma-4-26b-a4b.json` | Gemma's published `generation_config` — `top_k 64`, `top_p 0.95`, no repetition penalty (1.0 disables LM Studio's 1.1 default) |
| `qwen3.6-35b-a3b.json` | The Qwen family's published sampling. This MLX conversion ships no `generation_config.json`, so the values come from the family's model cards: `top_k 20`, `top_p 0.95`, `min_p 0`, `repeat_penalty 1.0` |
| `inkling-2-mini.json` | Thinking Machines Lab / Unsloth Studio published defaults for Inkling 2 Mini (`--preset unsloth-studio`, `--temperature 1.0`) — `max_tokens 16384`, `top_p 1.0`, `extra_body`: `top_k 0`, `min_p 0.0`, `repetition_penalty 1.0`, `enable_thinking true`, `enable_tools false` (disables Unsloth Studio's built-in side-channel tools), `permission_mode "off"` |
| `muse-glimmer-1.5-30b.json` | Meta Superintelligence Labs / `mlx-community/Muse-Glimmer-1.5-30B-oQ4e` published `generation_config.json` defaults (`--preset unsloth-studio`, `--temperature 1.0`, `--reasoning-effort xhigh`, `--reasoning-history keep --reasoning-history-budget 250000`) — `max_tokens 24576`, `top_p 0.95`, `extra_body`: `top_k 64`, `min_p 0.0`, `repetition_penalty 1.0`, `enable_tools false`, `permission_mode "off"`, and pinned `chat_template_kwargs.current_date` so midnight rollovers do not invalidate the MLX KV prefix cache |

**Temperature is not in these files, deliberately.** Pass it as `--temperature`:
`_provider_and_configuration` sets `options["temperature"]` *after* loading the
provider config, so the flag wins and a value here would be silently ignored.
When `--temperature` is omitted, `cli.py` defaults to `1.0` under
`--preset gemini` and `0.1` for local servers.

Recent Qwen thinking runs (`R03c` and `R04`) pass Qwen's published thinking
temperature (`--temperature 0.6`), and Inkling 2 Mini runs under
`--preset unsloth-studio` pass its published `--temperature 1.0` alongside
`examples/sampling/inkling-2-mini.json`. By contrast, the historical August 2026
sweeps (such as §7.24 of `docs/proto_inventory_design.md`) pinned
`--temperature 1.0` across models—Gemma's published temperature—so
`--provider-seed-base` produced independent draws under one shared sampler, and
recorded that deviation beside the figure rather than burying it. A comparison
at one pinned temperature is not a comparison at each model's own defaults.

**Verify rather than assume.** Nothing in a trajectory records what the server
actually received. LM Studio's own request log does:

```bash
grep -o '"min_p"[^,]*\|"top_k"[^,]*' "$(ls -t ~/.lmstudio/server-logs/*/* | head -1)"
```

`min_p` and `repeat_penalty` are not OpenAI parameters and survive only as
LiteLLM passthroughs, so they are the two worth re-checking after a LiteLLM
upgrade.
