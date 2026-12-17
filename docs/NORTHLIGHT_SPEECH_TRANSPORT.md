# Northlight visitor speech transport v1

This is an executable development path, not a language-learning or embodied intelligence result. It connects the dialogue HTTP service to the checked Northlight acoustic cartridge in both directions. The separate film preview does not yet share this session.

## Wire contract

- The visitor sends text to `POST /api/talk` from their current server-side position. v1 accepts at most 128 UTF-8 bytes; text is trimmed. A leading `?` bypasses learning journals, not the simulation. It still advances world ticks and pays for delivered or undelivered sound. Override fields for intensity, tokens and pointing are rejected before speech starts.
- The new four checked input channels are `visitor_speech_v1` and `visitor_speech_{x,y,z}_mm_v1`. Speech words 1–256 encode one byte plus one; 0 is idle; −1 requests a listening frame. Out-of-chart origins cannot emit or decode. The chart covers x = −20…28 m, y = 0…16 m, z = −12…32 m in Northlight coordinates, quantized to decimetres by Wrela.
- The world must debit 8 mJ to radiate a visitor pulse: 4 mJ to heat and 4 mJ to the acoustic ledger. Position, wall and inverse-square coupling determine each arrival separately. Visitor and peer reception use the same checked path. The inverse-square reference radius is 20 dm. At zero separation the distance is zero and the gain is one, not four. Each receiver samples at most the emitted 4,000 µJ independently. These samples are not additional energy deposits. This model does not include multipath, re-radiation, or noise. The decoder compares the received pulse with its 40 µJ threshold. Ordinary stone passes attenuated sound; a visual occlusion is not a soundproof boundary.
- Each visitor prompt uses only the addressed owner's `obs_visitor_byte_v1` receipts. During non-query turns the replay journal also receives that owner's own `obs_peer_byte_v1` pulses, even if no peer was designated or the visitor heard nothing. Replay contains received bytes, with no copied target reply or salience label. A software-scheduled draft is not speech; the visitor receives only decoded bytes from paid resident actuator pulses.
- Existing HTTP transcript fields show UTF-8 with replacement for invalid sequences. Token symbols contain exact hex bytes, one pulse per token. `pitch_q8` and `snr_q12` are zero because this route does not measure them. Response energy covers only the explicit resident speech acts, not basal resident costs during the turn. Pointing receipts are unavailable in v1. The Northlight backend rejects standalone `POST /api/point` with 400, without publishing an event or inferring visibility from a resident index. A replacement must attest the visitor gesture and referent independently in the same committed world. `/api/chatter` is explicitly visitor-initiated: a resident with lived context may draft an utterance, and a second resident may draft a reply only after its peer sensor decodes the paid speech. An untrained mind or missing context may yield no exchange. The API shows only pulses the visitor also decoded, never a hidden peer transcript or its private draft.
- The v1 channels and fields change the compiled world layout/ABI hash. Rebuild the world artifact; do not reinterpret old raw state bytes as the new layout. The dialogue service's on-disk checkpoints contain resident `WMIND04` slabs, not this world, and retain their existing format. This change does not add cold restore of the world or persistent speech queues.

## Required controls

`northlight_causal_speech` exercises freshly compiled physical receipts: no pulse without payment; raw zero distinct from no byte; distance attenuation; ordinary versus soundproof stone; same soundproof partition from the opposite side; invalid-chart and stale-receipt rejection; open versus blocked resident-to-visitor egress; and unchanged downstream resident state when only an unavailable byte changes. `live_dialogue_e2e` checks the HTTP path and CPU/GPU agreement when a device is present.

Still open: shared film/session state; pulse travel time; multiple concurrent sources; independent sound/noise validation; unscripted initiative; a checked multi-resident policy selecting and paying for drafts; genuine learned response quality and long-lived archive.

## Development telemetry

Resident state reports actual successful WMIND04 sleep requests, and a sleep report counts distinct journal episodes presented in its completed training batches. The legacy `associations_consolidated` field aliases `trainer_batches_completed`; it does not count learned associations. Unmeasured quantities such as role-swap clarity, compression, learned parameter count, heard vocabulary and prototype clusters are omitted rather than reported as measurements. `byte_params` is model capacity. The standalone ByteLatentMindWorld still has separate law and backend tests; its state does not back live resident telemetry. The unauthenticated local development dashboard contains checkpoint digests, paths and journal counts; do not expose it to untrusted clients.


### Observing a silent reply

The optional `reply_disposition` field on each HTTP outcome is `reply_received` only after the visitor decoder recovers at least one reply pulse. `no_audible_reply` does not reveal whether a resident privately considered a draft or tried to speak. Older responses without the field still deserialize. The isolated, loopback-only `wrela dialogue --check` additionally reports observed draft and pulse counts from its own test turn. That is development evidence for transport, accounting and persistence, not evidence of language, initiative or listener role-swap.

For this bounded live reply only, the checked frame plan admits 1–128 decoded
bytes, 1–24 candidate bytes, and up to four drafts. Each draw keeps its
original reset, all of that resident's received bytes and all of that
draft's generated bytes. It no longer rotates a long payload onto a new
128-input suffix origin. The checked source returns a peak width (at most
154) and exact logical decode/rank row allowances; the host refuses a shape
or further dispatch beyond the allowance. A stale compute artifact lacking
the checked planner refuses at dialogue-session startup, before any
visitor pulse can commit. Limits count actual unpadded inputs separately
from rectangular storage, including drafts that already stopped. These
are logical row visits, not an energy charge or a hardware timing. At
the full profile the cap is 13,584 decode plus 616 rank rows per resident
reply (14,200 total), not a single allowance for all residents in a turn.

The local self-CE rank policy now scores one complete same-origin input
window for this profile, not two independent 128-position windows. This
can change the winner for long drafts. The delimiter, sampling, visibility
filter, EOS score target and checked rank comparator are unchanged. Arbitrary
generic decoder callers keep the legacy 128-tail/detached-window behavior.
The same receipt ownership and physical egress checks remain authoritative;
longer custody does not supply missing conversation training or prove
anything about the meaning of the selected text.

The cold start illustrates the distinction: the compiled initial readout produces tied byte scores (zero weights and biases), the legacy top-eight index tiebreak limits candidates to control bytes, and the display filter discards them. Some drafts may stop at a control-byte end marker; a greedy draft can run out of its byte budget without ever producing a printable byte. No reply pulse is paid in this case. Neither forcing a printable prefix nor screening random bytes until a plausible answer appears would demonstrate learning.

### Next evidence: physically grounded learning

Use matched cold-start worlds. Train only from byte sequences that crossed paid acoustic boundaries and arrived in the recipient's sensory journal. Compare an open-exposure arm, a soundproof matched-action arm and an open no-replay arm, plus a simple byte-frequency predictor using only the same permitted data. Keep withheld probe speakers and situations out of all journals. During a separate, journal-read-only probe, score next-byte predictions on the bytes each resident physically received, preserving the episode resets and byte framing in the same compiled evaluator. A client sending a successful pulse is not evidence that a resident predicted a byte. Report decode coverage and resource/tick counts separately, and never treat a no-arrival trial as a learned score of zero. Require independent held-out discrimination, transfer on new situations, and delayed retention before claiming language improvement. No such claim is made by the current smoke check.

### Journal framing and scope

Sleep is an in-memory transaction across the requested residents. The server stages one checkpoint and all twelve optimizer planes per nonempty target, plus replay cursors and successful request counts. A failed dispatch publishes none of these changes. Retrying runs against the prior committed state. Staging costs an extra copy of each active target, not each batch. This is not a durable save, a physical debit for training, or a refund of actual compute.

Each requested sleep batch serializes **one complete received episode**, in arrival order, into the existing compiled trainer ABI. A 128-byte utterance yields 129 positions including framing. There is no 32-byte cut, repetition to fill a row, padding, or concatenation across episode boundaries. Only the opening token has the reset bit; there are no reply salience labels. A per-resident cursor advances after successful batches, wraps when no newer receipt is present, and tracks oldest-entry eviction. It is a transport position, not a learned priority. Invalid sleep resident IDs are rejected, not redirected to the last resident.

The receipt journal and read cursor are live session state, not part of WMIND04. One changed late byte can change a trained slab in the receiving resident; this is a causal sensitivity check, not a language assessment. No claim is made that every intermediate clock preserves ragged suffixes or that its gradients are exact.

A paid utterance opens one episode at the first byte decoded by each receiver. Visitor arrivals precede replies in every journal. A later failed dispatch does not undo an already captured prefix. A leading `?` skips recording the entire turn, including any response, but still changes world state. Self-speech is not copied. The visitor teaching counter counts only visitor episodes. Overheard bystander and ordinary response bytes can participate in sleep; only a still-retained visitor or designated chatter arrival can directly prompt visitor-initiated chatter. A paid echo from another emitter may recur and is not independent evidence. The HTTP visitor projection remains restricted to visitor-decoded speech. Aggregate local diagnostics and learned weights are not a proof of noninterference.

### Weight import boundary

The development checkpoint load validates and decodes all three WMIND04 files, including each embedded resident slot, before replacing any resident. A missing, corrupt or swapped file leaves the prior live session untouched. Named and legacy filenames are accepted for their matching slots. Startup can still initialize absent slots from scratch; a single explicit mind file targets Hearth (slot 0), and its embedded identity must agree.

Successful load imports weights with fresh optimizer buffers. It does not rewind the world or its existing journals, reconstruct momentum, or certify a common save generation. Saves remain atomic per file only. A durable whole-session checkpoint requires a separate cross-file commit protocol and replay evidence.

### Shelf transport is not a teacher

`POST /api/scroll` supports one slot (0). `list` is an occupancy query only: no tick, event or ink. `write` (alias `inscribe`) requires exactly one explicit i32 word. `read` takes no payload and returns at most one word, the chosen body's public preview. The default actor remains slot 2. A valid attempt advances the world; `ok` reports the checked actor's command receipt, not mounted custody or successful reading. Unsupported actions and malformed requests are refused before dispatch. There is no host corruption or restoration switch.

`POST /api/library/read` returns an open page to the operator only after a checked shelf debit. Sealed requests, pages outside the volume or three-bit ABI, and requests for unsupported speech do not dispatch. Body glyphs are legacy previews, not evidence of seeing, speaking, or learning. Neither endpoint appends text to a replay journal.


### Final draft selection

Both emitted backends call `MindTrainer.draft_rank8` on eight signed losses
and an eight-bit display mask. The Rust transport retains exact historical
ASCII filtering and trimming before setting mask bits; hidden drafts never
become public through this interface. The old strict-improvement fold starts
at signed MAX, so a tie never displaces an earlier lane and an all-MAX or
empty set abstains. A missing entry, invalid output, or a choice outside
the display mask fails rather than invoking a second host selection policy.

`WrelaVerify.ByteDraw.first_loss8_contract` proves minimum, first tie and
abstention for the eight **masked** scores. It is an ordering theorem, not a
compiler refinement theorem. The tests compare the actual emitters with the
previous strict fold and challenge a changed source law. This still ranks
the speaker's own cross-entropy; it does not measure a listener's knowledge,
show fluent language or give free execution a physical price.
