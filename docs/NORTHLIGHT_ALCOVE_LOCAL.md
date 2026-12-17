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
- `/frame alcove.bmp` waits up to ten seconds for a checked frame at the actual pose and saves a **new** 160 × 90 BMP. For a more detailed still, start the same local dialogue session with `--alcove-still` instead of `--alcove-observer`; it saves 320 × 180 actual checked pixels. The choice is fixed for that launch and keeps the same pose, scene, fuel/deadline and loopback rules. It is not a higher frame-rate mode. Existing files are never overwritten. Open the file in your system image viewer.
- `/say <text>` sends up to 128 UTF-8 bytes through that same paid visitor route. It prints the tick, your actual byte and energy totals, and only the replies that reached you. The terminal escapes control characters; it never fills silence with a suggestion.
- `/sleep [ticks] [resident]` asks for 1–16 replay iterations (default 4) for one owner or, if omitted, all three. The IDs are 0 hearth_keeper, 1 mill_observer, 2 alcove_archivist. For example, `/sleep 4 0` replays only the first owner's eligible journal. Read the returned per-owner report. These are optimizer iterations, **not** paid world ticks.
- `/chatter <speaker> [rounds]` requests 1–4 rounds (default 1) from a named speaker's existing eligible context. It does not inject your text. You might hear neither side or just one. This is an externally requested interaction, not evidence of initiative.
- Type your own text at the prompt to use the existing paid acoustic path. The terminal prints the world response, including an audibility disposition; an absent reply is not evidence that a resident silently drafted one.

To try a learning turn, use `/say` with your own short utterance, then `/sleep 4 0`, then `/say ?` followed by your own short cue on the same line. A leading question mark after the space is a **query marker**: the marker is stripped and the cue still travels as paid speech, but the turn is excluded from replay. A final question mark alone does not do that. Do not infer learning from a changed reply, or independent knowledge from an echo. Draft computation and replay have no calibrated world-energy charge yet.

For a brief control, save one frame, turn, and save another. Enter a short question of your choice. Inspect the emitted bytes, speaker ledger, tick and each visitor reply disposition. The session starts without text training; silence is normal. Neither a new tick nor a new acoustic receipt necessarily changes the pixels at a fixed pose. A new filename is required for each capture.

```text
/frame start.bmp
/look 0 0 -16384
/frame hearth.bmp
/look 14654 0 7327
/frame mill.bmp
```

At the starting eye, the second and third views face the two nearby
emitters. These directions are examples, not tracking controls. Walk a body
and the same ray can miss. The checked observer places each initialized
eight-plate NativeRig at its public acoustic center and uses the same prism
intersections as the path tracer. A paid active pulse can perturb a plate;
there is no live grip or gaze control. Basalt is opaque. The first quartz
facet can transmit light through its measured thickness and reflect the
room, floor, mount or sky along its actual normal. Secondary rays use
matte lighting and do not recurse through the other plates. A wet floor
can separately reflect one view of a rig.

Direct light reaching the floor now passes through the same moving
prisms. Quartz attenuates that light, basalt blocks it and a ray through
a gap keeps the original lighting. This does not add body shadows on
the walls or an indirect-light solver. A plate in front of the ground
still blocks the corresponding direct substrate receipt, even when
translucent. The local sensor and the visitor remain separate observers.

Type `/quit` to end the local session. Without `--repl`, the local HTTP dialogue session stays available. The observer route printed on startup is `GET /api/alcove.bmp`; it rejects pose overrides, query strings and request bodies. Requests must use the numeric loopback origin with its matching Host. This is a local-peer/Host restriction, not account authentication. An accepted render request returns 202 while pending, 200 with exact pixels and the session, committed world/frame ticks and pose headers, or 503 if no checked view is available. The controls above use existing POST routes: `/api/move`, `/api/look`, `/api/talk`, `/api/sleep` and `/api/chatter`.

This is a read-only native CPU optical probe of one live Alcove, not the separate Wrela browser walk or a replacement presentation path. The standalone `wrela-web --dialogue` transport does not mount a checked Northlight world; use the `wrela dialogue` command above. No film-rate, hardware, conversation-quality or product acceptance gate is implied.
