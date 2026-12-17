//! CPU acceptance for the committed Northlight acoustic boundary. All
//! observations are read from a freshly linked/compiled checkout, not HTTP
//! DTOs or a synthetic propagation model. These controls test transport,
//! not language learning, the sampler, GPU parity or sound rendering.

use std::{cell::RefCell, path::Path};

use wrela_host::{CartridgeManifest, ModuleCache, WrelaInstance};
use wrela_tune::{
    oracle::{Operation, OracleClient},
    world::World,
};

const STUDY: [i32; 3] = [0, 8_000, 0];
const ALCOVE_SIDE: [i32; 3] = [-12_000, 8_000, -6_000];
const FAR: [i32; 3] = [0, 8_000, 32_000];
const THRESHOLD_UJ: i32 = 40;
const ALCOVE: usize = 2;
const HEARTH: usize = 0;

#[derive(Clone, Copy)]
struct Input {
    cfg: i32,
    // -1 = listen, 0 = idle, 1..=256 = outgoing raw byte plus one
    word: i32,
    origin_mm: [i32; 3],
    resident_commands: [i32; 3],
    legacy_payload: i32,
}

impl Input {
    const IDLE: Self = Self {
        cfg: 0,
        word: 0,
        origin_mm: STUDY,
        resident_commands: [0; 3],
        legacy_payload: 0,
    };
}

#[derive(Debug, PartialEq, Eq)]
struct Listener {
    token: i32,
    received_uj: i32,
    distance_dm: i32,
    open_uj: i32,
    gain_q16: i32,
    transmission_permille: i32,
    sees_speaker: i32,
    // Sample actual downstream state as a separate differential, not a
    // substitute for the observer's energy threshold.
    social_digest: i32,
    visitor_word: i32,
    eligibility: i32,
}

impl Listener {
    fn read(vm: &WrelaInstance, i: usize) -> Self {
        let field = |name| vm.read_field::<i32>(name, i).unwrap();
        Self {
            token: field("obs_peer_tok"),
            received_uj: field("obs_peer_recv_uj"),
            distance_dm: field("peer_dist_dm"),
            open_uj: field("peer_open_uj"),
            gain_q16: field("peer_gain_q16"),
            transmission_permille: field("peer_wall_trans"),
            sees_speaker: field("obs_peer_sees_spk"),
            social_digest: field("mind_social_digest"),
            visitor_word: field("obs_visitor_byte_v1"),
            eligibility: field("mind_eprop_elig"),
        }
    }

    fn audible(&self) -> Option<i32> {
        (self.received_uj >= THRESHOLD_UJ).then_some(self.token)
    }

    fn assert_no_wave(&self) {
        assert_eq!((self.received_uj, self.open_uj, self.gain_q16, self.distance_dm), (0, 0, 0, 0), "{self:?}");
        assert_eq!((self.token, self.visitor_word, self.sees_speaker), (0, 0, 0), "{self:?}");
    }
}

#[derive(Debug)]
struct Turn {
    paid: i32,
    visitor: [i32; 4],
    resident: [[i32; 4]; 3],
    reply: [i32; 3],
    listeners: [Listener; 3],
}

fn step(vm: &mut WrelaInstance, input: Input) -> Turn {
    let [x, y, z] = input.origin_mm;
    let [c0, c1, c2] = input.resident_commands;
    for (name, value) in [
        ("valley_cfg", input.cfg), ("agent_cmd0", c0), ("agent_cmd1", c1),
        ("agent_cmd2", c2), ("shared_payload", input.legacy_payload),
        ("chess_cmd", 0), ("library_cmd", 0), ("visitor_speech_v1", input.word),
        ("visitor_speech_x_mm_v1", x), ("visitor_speech_y_mm_v1", y), ("visitor_speech_z_mm_v1", z),
    ] {
        assert!(vm.push_channel(name, &value.to_le_bytes()).unwrap(), "queue refused {name}");
    }
    vm.step_v2(200_000_000).expect("committed checked world tick");
    let visitor = [
        "human_energy_mj", "human_reserve_mj", "human_heat_mj", "human_acoustic_mj",
    ].map(|name| vm.read_field::<i32>(name, 0).unwrap());
    assert!(visitor.iter().all(|&v| v >= 0), "{visitor:?}");
    assert_eq!(visitor.iter().sum::<i32>(), 20_000);
    let resident = std::array::from_fn(|i| {
        let ledger = ["res_energy_mj", "res_reserve_mj", "res_heat_mj", "res_acoustic_mj"]
            .map(|name| vm.read_field::<i32>(name, i).unwrap());
        assert!(ledger.iter().all(|&v| v >= 0), "{ledger:?}");
        assert_eq!(ledger.iter().sum::<i32>(), 20_000);
        ledger
    });
    let reply = ["visitor_reply_paid_v1", "visitor_heard_byte_v1", "visitor_heard_uj_v1"]
        .map(|name| vm.read_field::<i32>(name, 0).unwrap());
    Turn {
        paid: vm.read_field("visitor_speech_paid_v1", 0).unwrap(),
        visitor,
        resident,
        reply,
        listeners: std::array::from_fn(|i| Listener::read(vm, i)),
    }
}

#[test]
fn northlight_visitor_bytes_require_paid_observable_arrival() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../cartridges/showcase/NorthlightLiving.Wrela");
    let mut worker = OracleClient::discover(None).expect("freshly built wrela-oracle required")
        .spawn_worker().unwrap();
    let src = std::fs::read(&path).unwrap();
    let linked = worker.link_file(&path, &src).unwrap();
    assert!(linked.accepted, "{}", linked.metadata);
    let abi = worker.request(Operation::Inspect, &linked.artifact, "abi").unwrap();
    assert!(abi.accepted, "{}", abi.metadata);
    let wasm = worker.request(Operation::Inspect, &linked.artifact, "wasm").unwrap();
    assert!(wasm.accepted, "{}", wasm.metadata);
    let checked = World::load_checked(&mut worker, &linked.artifact).expect("checked Northlight initial frame");
    // Same freshly produced binary, but a separate checked frame, memory
    // and Wasmtime store for every replay arm. No shared lived history.
    let module = RefCell::new(ModuleCache::default());
    let spawn = || {
        let manifest = CartridgeManifest::parse(&abi.metadata).unwrap();
        let (mut vm, _) = module
            .borrow_mut()
            .instantiate(&wasm.artifact, &wasm.metadata, manifest)
            .unwrap();
        vm.state_mut().copy_from_slice(checked.state());
        vm.input_mut().copy_from_slice(checked.input());
        vm.output_mut().copy_from_slice(checked.output());
        vm
    };
    let one = |input| step(&mut spawn(), input);

    let utterance = Input { word: 173, ..Input::IDLE };
    let open = one(utterance);
    assert_eq!(open.paid, 1);
    assert_eq!(open.visitor, [19_992, 0, 4, 4]);
    assert_eq!(open.listeners[HEARTH].audible(), Some(172));
    assert_eq!(open.listeners[ALCOVE].audible(), Some(172));
    assert_ne!(open.listeners[HEARTH].distance_dm, open.listeners[ALCOVE].distance_dm);
    assert_ne!(open.listeners[HEARTH].received_uj, open.listeners[ALCOVE].received_uj);

    // Vary the payload only. No energy, distance or observer-geometry change.
    let other = one(Input { word: 92, ..utterance });
    assert_eq!(other.visitor, open.visitor);
    let [a, _, _] = &open.listeners;
    let [b, _, _] = &other.listeners;
    assert_eq!(b.audible(), Some(91));
    assert_eq!((b.received_uj, b.open_uj, b.distance_dm, b.sees_speaker),
        (a.received_uj, a.open_uj, a.distance_dm, a.sees_speaker));
    assert_ne!(a.social_digest, b.social_digest);
    assert_eq!((a.visitor_word, b.visitor_word), (173, 92));
    assert_eq!(one(Input { word: 1, ..utterance }).listeners[HEARTH].audible(), Some(0),
        "raw byte zero is not the no-emission sentinel");

    // A tenfold distance increase reduces open energy without changing the
    // debit, and does not become a successful arrival just because it was paid.
    let far = one(Input { origin_mm: FAR, ..utterance });
    assert_eq!(far.paid, 1);
    assert_eq!(far.visitor, open.visitor);
    let far_hearth = &far.listeners[HEARTH];
    assert!(far_hearth.distance_dm >= 10 * a.distance_dm);
    assert!(far_hearth.gain_q16 < a.gain_q16);
    assert!((1..THRESHOLD_UJ).contains(&far_hearth.received_uj), "{far_hearth:?}");
    assert_eq!(far_hearth.audible(), None);
    assert_eq!((far_hearth.token, far_hearth.visitor_word), (0, 0));

    // Stone is audibly transmissive without providing sight. Soundproofing
    // changes only the arrival on the same blocked ray.
    let stone = one(Input { cfg: 1, ..utterance });
    let shut = one(Input { cfg: 3, ..utterance });
    let silent_behind_wall = one(Input { cfg: 3, ..Input::IDLE });
    let sealed_other = one(Input { cfg: 3, word: 92, ..utterance });
    let stone_a = &stone.listeners[ALCOVE];
    let shut_a = &shut.listeners[ALCOVE];
    assert_eq!(stone.visitor, shut.visitor);
    assert_eq!(stone_a.sees_speaker, 0);
    assert_eq!(stone_a.distance_dm, shut_a.distance_dm);
    assert_eq!(stone_a.open_uj, shut_a.open_uj);
    assert_eq!(stone_a.transmission_permille, 800);
    assert_eq!(stone_a.received_uj, stone_a.open_uj * 800 / 1000);
    assert_eq!(stone_a.audible(), Some(172));
    assert_eq!(shut_a.transmission_permille, 0);
    assert_eq!(shut_a.received_uj, 0);
    assert_eq!((shut_a.token, shut_a.visitor_word), (0, 0));
    assert_eq!(shut.listeners[HEARTH].audible(), Some(172));
    assert_eq!(&sealed_other.listeners[ALCOVE], shut_a, "sealed listener depended on hidden byte");
    // Swapping only the visitor pose reverses who is behind the same
    // soundproof partition. Reject a hardcoded "resident 2 is blocked".
    let alcove_side = one(Input { cfg: 3, origin_mm: ALCOVE_SIDE, ..utterance });
    assert_eq!(alcove_side.visitor, shut.visitor);
    assert_eq!(alcove_side.listeners[ALCOVE].audible(), Some(172));
    assert_eq!(alcove_side.listeners[HEARTH].audible(), None);
    assert_eq!(alcove_side.listeners[ALCOVE].sees_speaker, 1);
    assert_eq!(alcove_side.listeners[HEARTH].sees_speaker, 0);
    let silent_a = &silent_behind_wall.listeners[ALCOVE];
    assert_eq!((shut_a.social_digest, shut_a.eligibility), (silent_a.social_digest, silent_a.eligibility));

    // No permission to radiate at one mJ below tariff. Invalid source and
    // legacy shared_payload without a spoken command likewise cannot inject.
    let low = Input { cfg: (7 + 1) << 2, ..utterance };
    let unpaid = one(low);
    let no_intent = one(Input { word: 0, ..low });
    assert_eq!(unpaid.visitor, [7, 19_993, 0, 0]);
    assert_eq!(unpaid.visitor, no_intent.visitor);
    assert_eq!(unpaid.listeners, no_intent.listeners);
    let last_affordable = one(Input { cfg: (8 + 1) << 2, ..utterance });
    assert_eq!(last_affordable.paid, 1);
    assert_eq!(last_affordable.visitor, [0, 19_992, 4, 4]);
    for rejected in [
        unpaid,
        one(Input { word: 257, ..utterance }),
        one(Input { origin_mm: [28_001, 8_000, 0], ..utterance }),
        one(Input { legacy_payload: 172, ..Input::IDLE }),
    ] {
        assert_eq!(rejected.paid, 0);
        assert_eq!(rejected.visitor[3], 0);
        rejected.listeners.iter().for_each(Listener::assert_no_wave);
    }

    // Idle immediately after a paid byte cannot replay the previous arrival.
    let mut vm = spawn();
    assert_eq!(step(&mut vm, utterance).paid, 1);
    let after = step(&mut vm, Input::IDLE);
    assert_eq!(after.paid, 0);
    assert_eq!(after.visitor, open.visitor);
    after.listeners.iter().for_each(Listener::assert_no_wave);

    // Egress's speaker is an explicit actuator fixture, not a simulated
    // mind reply. It isolates transport independently from the sampler.
    let speech = Input { word: -1, resident_commands: [6, 0, 0], legacy_payload: 172, ..Input::IDLE };
    // The resident path cannot amplify a pulse by choosing the source's
    // cell. Move through the same paid inputs as the live visitor. Compare
    // two real listeners at the same location, not a synthetic attenuation.
    for (move_terrace, listener_z, distance, gain, intensity) in [
        (1, -2_000, 0, 65_536, 4_000),
        (0, 2_000, 40, 16_384, 1_000),
    ] {
        let mut vm = spawn();
        let moved = step(&mut vm, Input {
            cfg: 1, resident_commands: [2, move_terrace, 0], ..Input::IDLE
        });
        let sent = step(&mut vm, Input {
            cfg: 1, origin_mm: [4_000, 8_000, listener_z], ..speech
        });
        assert_eq!(sent.resident[HEARTH][3] - moved.resident[HEARTH][3], 4);
        assert_eq!(moved.resident[HEARTH][0] - sent.resident[HEARTH][0], 8);
        let peer = &sent.listeners[1];
        assert_eq!((peer.distance_dm, peer.gain_q16), (distance, gain));
        assert_eq!((peer.open_uj, peer.received_uj), (intensity, intensity));
        assert_eq!(sent.reply, [1, 173, intensity]);
        assert_eq!(peer.audible(), Some(172));
        assert_eq!(vm.read_field::<i32>("obs_peer_byte_v1", 1).unwrap(), 173);
        sent.listeners[HEARTH].assert_no_wave();
        let idle = step(&mut vm, Input { cfg: 1, ..Input::IDLE });
        idle.listeners.iter().for_each(Listener::assert_no_wave);
    }
    let reply = one(speech);
    assert_eq!(reply.reply, [1, 173, open.listeners[HEARTH].received_uj]);
    assert_eq!(reply.visitor, [20_000, 0, 0, 0]);
    assert_eq!(reply.resident[HEARTH], [19_992, 0, 4, 4]);
    assert_eq!(reply.listeners[HEARTH].audible(), None, "speaker heard its own legacy pulse");

    let reply_zero = one(Input { legacy_payload: 0, ..speech });
    assert_eq!(reply_zero.reply, [1, 1, reply.reply[2]]);
    assert_eq!(reply_zero.resident, reply.resident);
    let no_receiver = one(Input { word: 0, ..speech });
    assert_eq!(no_receiver.reply, [0, 0, 0]);
    assert_eq!(no_receiver.resident, reply.resident);

    let far_reply = one(Input { origin_mm: FAR, ..speech });
    assert_eq!(far_reply.reply, [1, 0, far_hearth.received_uj]);
    let stone_reply = one(Input { cfg: 1, resident_commands: [0, 0, 6], ..speech });
    let shut_reply = one(Input { cfg: 3, resident_commands: [0, 0, 6], ..speech });
    assert!(stone_reply.reply[2] >= THRESHOLD_UJ, "{stone_reply:?}");
    assert_eq!(stone_reply.reply[..2], [1, 173]);
    assert_eq!(shut_reply.reply, [1, 0, 0]);
    assert_eq!(stone_reply.resident[ALCOVE], shut_reply.resident[ALCOVE]);
    assert_eq!(shut_reply.resident[ALCOVE], [19_992, 0, 4, 4]);
    for rejected in [
        one(Input { resident_commands: [0; 3], ..speech }),
        one(Input { origin_mm: [28_001, 8_000, 0], ..speech }),
        one(Input { legacy_payload: 256, ..speech }),
        one(Input { cfg: (7 + 1) << 2, ..speech }),
    ] {
        assert_eq!(rejected.reply, [0, 0, 0]);
    }
    let underfunded = one(Input { cfg: (7 + 1) << 2, ..speech });
    assert_eq!(underfunded.resident[HEARTH], [7, 19_993, 0, 0]);

    let mut vm = spawn();
    assert_eq!(step(&mut vm, speech).reply[1], 173);
    assert_eq!(step(&mut vm, Input { resident_commands: [0; 3], ..speech }).reply, [0, 0, 0]);
}
