# cheap-ai

<p align="center">
  <img alt="cheap-ai logo" src="https://img.shields.io/badge/cheap--ai-benchmark%20first-7c3aed?style=for-the-badge">
  <img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-3776ab?style=for-the-badge&logo=python&logoColor=white">
  <img alt="MIT license" src="https://img.shields.io/badge/license-MIT-green?style=for-the-badge">
  <img alt="Dependencies" src="https://img.shields.io/badge/deps-stdlib%20only-111827?style=for-the-badge">
</p>

**Benchmark-first prompt packing experiments for AI agents.**

The idea: compress prompt text, pack the bytes into a PNG, send the PNG to an image-capable agent, and compare real token usage. The current Copilot CLI result is useful because it is honest: **the PNG route costs more tokens today**.

## Reality check

Real Copilot CLI sample on `gpt-4.1`:

```txt
Raw tokens: 55340
Encoded tokens: 111260
Tokens saved: -55920 (-101.04%)
```

```mermaid
flowchart LR
  Raw["Raw prompt<br/>55.3k input + 40 output<br/>55,340 total"]
  Encoded["PNG + decoder instructions<br/>111.1k input + 160 output<br/>111,260 total"]
  Verdict["Verdict<br/>-55,920 tokens<br/>PNG loses in Copilot CLI"]

  Raw --> Verdict
  Encoded --> Verdict
```

Skipped victory claims. Add agent integration only when a real model can decode the payload without burning more context than the raw prompt.

## How it works

```mermaid
flowchart LR
  Text["prompt.txt"]
  Zlib["zlib compress"]
  PNG["PNG RGB pixels"]
  Agent["image-capable agent"]
  Decode["decode instructions"]
  Usage["real usage stats"]

  Text --> Zlib --> PNG --> Agent
  Decode --> Agent
  Agent --> Usage
```

`cheap-ai` uses only the Python standard library:

1. UTF-8 prompt text becomes bytes.
2. `zlib` compresses the bytes.
3. The compressed payload is stored in PNG RGB pixels with opaque alpha.
4. `decode()` reverses the process locally.
5. `compare` / `compare-copilot` report actual token deltas.

## CLI demo

```bash
python3 -m cheap_ai encode prompt.txt prompt.png
python3 -m cheap_ai decode prompt.png restored.txt
python3 -m cheap_ai compare raw.json encoded.json
```

`prompt.txt`, `raw.json`, and `encoded.json` are checked-in demo inputs. `prompt.png` and `restored.txt` are generated.

Demo output:

```txt
Raw tokens: 150
Encoded tokens: 105
Tokens saved: 45 (30.0%)
```

Those numbers come from the checked-in JSON files. They prove the command path, not the product idea.

## Real Copilot CLI benchmark

Copilot CLI reports usage at the end of non-interactive runs. Capture both stdout and stderr because the usage summary is printed outside the model answer.

```bash
MODEL=gpt-4.1

python3 -m cheap_ai encode prompt.txt prompt.png

copilot --stream off --no-custom-instructions --no-auto-update --model "$MODEL" \
  -p "$(cat prompt.txt)" \
  2>&1 | tee raw.copilot.txt

copilot --stream off --no-custom-instructions --no-auto-update --model "$MODEL" \
  -p "Answer the task stored in @prompt.png. $(python3 -m cheap_ai instructions)" \
  2>&1 | tee encoded.copilot.txt

python3 -m cheap_ai compare-copilot raw.copilot.txt encoded.copilot.txt
```

Known Copilot CLI limitation: `@prompt.png` gets read, but the model does not reliably extract RGB bytes and `zlib`-decompress them. In the first real run, it asked for a script instead of answering the packed prompt.

## Python API

```python
import cheap_ai

encoded = cheap_ai.encode("Summarize this code...")
encoded.png
encoded.instructions

assert cheap_ai.decode(encoded.png) == "Summarize this code..."

cheap_ai.compare_usage(
    {"usage": {"input_tokens": 100, "output_tokens": 20}},
    {"usage": {"input_tokens": 70, "output_tokens": 10}},
)
```

## Status

| Piece | Status |
| --- | --- |
| Stdlib PNG codec | Done |
| CLI encode/decode | Done |
| Human-readable token savings | Done |
| Copilot CLI benchmark parser | Done |
| Copilot CLI token savings | Fails today: image path costs more |
| Custom Huffman | Skipped until zlib baseline wins |

