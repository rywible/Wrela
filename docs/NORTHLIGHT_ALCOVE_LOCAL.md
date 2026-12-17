# Local Northlight Alcove observer

From the repository root, use the [pinned toolchains](../README.md#quick-start). Build both programs from the same checkout.

```sh
(cd spec && lake build)
cargo build --locked -p wrela-cli
target/debug/wrela dialogue --world northlight-living --bind 127.0.0.1:8787 \
  --oracle spec/.lake/build/bin/wrela-oracle --alcove-observer --repl
```

The terminal controls the same visitor used by the local dialogue session:

- `/move <x> <y> <z>` or `/step <dx> <dy> <dz>` uses the existing motion route, in millimetres.
- `/look <x> <y> <z>` sets the direction in signed Q14. For example, `/look 0 0 16384` looks along +Z.
- `/frame alcove.bmp` waits up to ten seconds for a checked frame at the actual pose and saves a **new** 160 × 90 BMP. Existing files are never overwritten. Open the file in your system image viewer.
- Type your own text at the prompt to use the existing paid acoustic path. The terminal prints the world response, including an audibility disposition; an absent reply is not evidence that a resident silently drafted one.

For a brief control, save one frame, turn, and save another. Enter a short question of your choice. Inspect the emitted bytes, speaker ledger, tick and each visitor reply disposition. The session starts without text training; silence is normal. Neither a new tick nor a new acoustic receipt necessarily changes the pixels at a fixed pose. A new filename is required for each capture.

```text
/frame start.bmp
/look -16384 0 0
/frame left.bmp
```

Type `/quit` to end the local session. Without `--repl`, the local HTTP dialogue session stays available. The observer route printed on startup is `GET /api/alcove.bmp`; it rejects pose overrides, query strings and request bodies. Requests must use the numeric loopback origin with its matching Host. This is a local-peer/Host restriction, not account authentication. An accepted render request returns 202 while pending, 200 with exact pixels and the session, committed world/frame ticks and pose headers, or 503 if no checked view is available. Existing `POST /api/move`, `POST /api/look` and `POST /api/talk` are the only routes used by these controls.

This is a read-only native CPU optical probe of one live Alcove, not the separate Wrela browser walk or a replacement presentation path. The standalone `wrela-web --dialogue` transport does not mount a checked Northlight world; use the `wrela dialogue` command above. No film-rate, hardware, conversation-quality or product acceptance gate is implied.
