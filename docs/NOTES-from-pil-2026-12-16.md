# Notes from the PIL project on the broker, 2026-12-16

Context: bulk local judging and generation (many short independent requests). Seats were raised from 6 to 32 (window 39936 per conversation) with `bin/switch-kf4-32slot.sh`. The engine accepted 32 seats on the existing hardware: 103-156 MB of recurrent state per extra seat and card, 3.07 and 2.58 GiB free per card afterwards.

Friction met while doing it:

1. The switch script only exists for the 8-slot preset. I copied it with `sed` for 12, 16 and 32 slots. A generic `switch-preset.sh <preset-dir>` would remove the copies.
2. The preset needs the window the engine will report, not the arithmetic one. Pool 1290240 / 32 = 40320, but the engine served 39936 (rounded down to a multiple of 1024), so the readiness check failed and the script rolled back after a full reload. The script could read the engine's `max_model_len` after start and update the config check, or the preset could omit `max_context_tokens` for qengine and let the broker take it from the engine.
3. No way to ask the broker what a seat count would cost before switching. The engine prints the per-seat state size and free VRAM only at start. A `config plan --seats N` that reads the model file and prints seats, window and expected free VRAM per card would have saved two reload cycles.
4. `gpu_status` shows `max_sequences` but not the configured seat count of other presets. A list of available presets with their seats and windows would help choose.
5. The 8-slot preset pins the image `w64-r21`, which is no longer present locally; only `w64-r22` is. The preset would fail on switch. It should reference the current digest or be regenerated from the active file.
6. Rollback after a failed readiness check reloads the model once more (about 1 minute). Checking the engine limits before the chat warm-up request would fail faster.

## 7. Tokenizer fails on a burst of new long requests

When a client starts 32 parallel requests at once (each a 1-3k-token Russian prompt with thinking on), many of them get 503 `tokenizer_unavailable` within the first second; the broker log shows `tokenizer failure ReadError('')` from `src/engines.py`. Steady load at 32 seats works; only the start burst fails (2026-12-16: 481 of 581 calls in the first minute of one run, 78 of 110 in the next). A smaller burst of 40 short prompts did not fail. It looks like the backend tokenizer endpoint drops connections under a burst; the client sees a retryable 503 although nothing is wrong with the request.

Update 18:45: it is not only the start burst. During a steady 32-worker replay run (chat requests with a long system prompt and tools), 268 ReadError, 126 ConnectError ('All connection attempts failed') and 4 RemoteProtocolError tokenizer failures came in 25 minutes, against about 420 successful requests. `count_prompt_tokens` posts to the qengine `/tokenize` endpoint with a 30 s timeout; the engine side seems to drop or refuse those connections while it decodes 32 sequences. Clients lose about half their requests to a retryable 503 even though seats are free.
