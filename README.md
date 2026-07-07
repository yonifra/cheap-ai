# cheap-ai

Benchmark-first prompt packing experiments for AI agents.

```python
import cheap_ai

encoded = cheap_ai.encode("Summarize this code...")
encoded.png           # PNG bytes to attach
encoded.instructions  # decoder instructions to send with it

cheap_ai.decode(encoded.png)

cheap_ai.compare_usage(
    {"usage": {"input_tokens": 100, "output_tokens": 20}},
    {"usage": {"input_tokens": 70, "output_tokens": 10}},
)
```

## Actionable tasks

1. Codec: pack UTF-8 text with stdlib `zlib`, store bytes in PNG RGBA pixels, and round-trip it locally. Done.
2. Benchmark: compare raw vs encoded runs from actual API `usage` fields. Done.
3. Prove value: run the same prompts as raw text and encoded image against one model, then keep this only if `saved_percent` stays positive and answers remain correct.

Skipped custom Huffman and image dependencies; add them only after this zlib+PNG baseline proves useful.
