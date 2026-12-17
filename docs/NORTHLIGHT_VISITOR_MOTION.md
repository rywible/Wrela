# Northlight visitor pose admission

Northlight now admits visitor motion inside its ordinary checked world tick
and has a canonical committed pose. The Wrela ports below are not a new
network route, resident actuator, tariff or sensor. A dialogue bridge must use
this receipt before it publishes a camera or reports an accepted move. This
does not make legacy fixture placement a physical arrival or authorize
pointing.

## What it checks

`northlight_visitor_path_mm` converts both positions to the exact finite chart
used for the Alcove camera: floor(mm/100) + (120, 0, 60) in decimetres. For
negative coordinates it biases before dividing, so camera and collision agree
about the boundary between two negative millimetre poses. The chart is
x=[-20,28] m, y=[0,16] m, z=[-12,32] m in world coordinates. A point at the
floor is not a valid viewing/motion point.

`northlight_segment_clear_dm` tests a closed straight segment in that chart.
It uses the same `alcove_inside` occupancy of the open/walled Northlight
shell as optics, including the x and z legs of the Alcove partition and all
four outer rims. There are no duplicated wall coordinates or object IDs.
Missing/exhausted long raymarch traces are never used as evidence of clearance.

The work envelope limits a segment to 64 dm per axis. This is a computation
bound, **not** a walking speed or maximum physical displacement per tick.
Power-of-two subdivision limits the change in each coordinate to at most
one dm per interval. For each interval the sweep checks the integer points
in the enclosing floor/ceiling-rounded box. This tests up to 27 points per
interval and includes start/end boundaries. An interval enclosure has the
same coordinates as the SDF. Every closed component of the current shell is
an axis-aligned integer-edged box. If one of those boxes intersects an
interval enclosure, the overlap has a lattice witness (choose the maximum
of the two lower endpoints in each axis), so the conservative sweep checks
it. Testing the enclosure can reject a truly clear line near a corner; it
does not add clearance. A future off-lattice or non-box shell must re-establish
coverage or use a different checked sweep before adopting this implementation.
The north/south rim cases include clear endpoints with an obstruction strictly
between them. The model is a point pose and canonical floor, not a complete
visitor body volume, continuous sub-dm contact, terrain obstacle collision,
or kinetic model.

## Checked wire and bridge

The initial point pose is `[0, 8000, 0]` mm in the Study. On the successful
frame read the three `visitor_pose_{x,y,z}_mm_v1` state fields and
`visitor_motion_receipt_v1`. These are committed per basin; the receipt is
overwritten every tick (not sticky).

- `visitor_motion_v1`: 0 idle and all other pins empty; 1 proposes an
  absolute destination, 2 proposes a world-chart delta from the stored origin.
- `visitor_motion_{x,y,z}_mm_v1`: three signed-millimetre values encoded as
  `mm + 32769` (1–65536 inclusive). Raw 0 is an absent ring word, not a
  coordinate. Zero delta therefore uses 32769. Y=0 is in the camera chart but
  is a floor contact and cannot be an ordinary committed body destination.
  All three coordinate words must be present and in range on an active move.
- A valid stationary request may be admitted. Positive receipt (1) means
  admitted; negative (−1) means the request did not change the pose. All-empty
  receipt 0 is idle. There is no setup opcode, host origin pin, or public object
  label. Nonempty motion cannot share the frame with the visitor's speech or
  listening; both are denied in that case. A motion request cannot use a
  library or chess frame as a move.
- Each submitted frame is a physical tick, including a rejected move. Normal
  world physics may advance but no motion tariff is defined or charged. Do
  not read an older frame's result after a failed host transaction or paint a
  rejected input's requested location as if the body moved.

- A live motion transition may accept only the **proposed destination** (or a
  bounded direction/velocity intent) from its input. The origin and wall state
  come from the same committed world/session identity, not a request origin or
  camera interpolant. Motion is permitted only if the path admits it within
  the actuation/time policy; a denial publishes no new physical pose. An
  accepted result publishes exactly one next pose together with its committed
  action/frame receipt. Do not reuse a prior result after the wall, origin,
  identity, or valid time window changes.
- View output is a read-only render of that actual pose. A host may serialize
  destinations and receipts, not re-derive collisions. The active speech
  bridge forwards the three committed visitor coordinates. Explicit
  low-level acoustic and optics fixtures may still supply fixture origins
  using existing pins. That is experimental setup, not an ordinary motion,
  a physical arrival, or proof of grounded-language capability. Persist and
  replay actual accepted state rather than upgrading a saved legacy camera
  position in place. The closed Alcove connects the two partition walls to
  the rims; tests may open the scene, take actual moves, and then close it
  behind the visitor. They must not use a through-wall legacy reposition as
  proof of an ordinary route into the closed room.
- No price is defined here. The current checked visitor energy account is
  charged only by its explicit world transactions. Neither point geometry
  nor camera/viewing can mint a paid movement/gesture receipt or expose
  owner-private state. Preserve those invariants when adding movement policy,
  recovery, paid gestures and dual LOS.

## Control run

Use the real linked production cartridge with a test-only input/result
extension, not a parallel world or Rust collision rule:

```sh
cargo test -p wrela-cli --test phase45_northlight_living \
  northlight_visitor_motion
```

The CPU test switches the actual committed wall state open/closed/reopened.
It tests swept partitions in both directions, a diagonal through the corner,
all rims, occupied starts, floor contact, negative-mm edge rounding and
boundary/range rejection. It compares complete checked frames and the ten
physical conservation ledgers with actual Wasmtime execution. The production
motion test checks default pose, idle/torn/mixed requests, successful finite
moves, occlusion after a wall change, physically paid acoustic reach after
moving, and camera-matched negative-coordinate conversion. These tests do
not qualify Metal/Vulkan, avatar physics, a deployed dialogue host bridge,
durable cold restore, or pointing.

### Live transport

The local dialogue service now binds `POST /api/move` (REPL `/move` or `/step`) to this gate. Supply exactly one of `position_mm` or `delta_mm` as a signed 16-bit mm triple. A malformed request returns 400. A physically rejected proposal returns 409. The cartridge evaluates a trial tick for each representable move; the HTTP transaction **rolls back the entire frame** on a denial or dispatch failure. Only acceptance publishes a new frame and pose. Speech input takes its origin from the committed Wrela fields. This is bounded point motion, not a speed model, physical gait or paid locomotive act. The added input rings and state change the compiled layout: rebuild the world and never reuse an old raw frame.
