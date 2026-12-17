// Optional CPU qualification. See docs/SOLAR_TANGENT_SITES.md.
// node scripts/v2_solar_sites.mjs STOCK_PREFIX [CLI]
import assert from "node:assert/strict";
import {execFileSync, spawnSync} from "node:child_process";
import {createHash} from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import {fileURLToPath} from "node:url";
import {instantiateV2, parseV2} from "../crates/wrela-web/web/worker.js";

const [baseline, binary, ...extra] = process.argv.slice(2);
assert(baseline && !extra.length, "usage: node scripts/v2_solar_sites.mjs STOCK_PREFIX [CLI]");
const root = path.dirname(path.dirname(fileURLToPath(import.meta.url)));
const cli = path.resolve(binary ?? process.env.WRELA_CLI ?? path.join(root, "target/debug/wrela"));
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "wrela-solar-sites-"));
const bench = path.join(tmp, "bench_v2");
const read = (tag, ext) => fs.readFileSync(tag + "." + ext);
const manifest = tag => parseV2(read(tag, "manifest.json").toString()).manifest;
const load = (tag, state = read(tag, "state")) =>
  instantiateV2(read(tag, "manifest.json").toString(), read(tag, "wasm"), state);

function build(entry, tag) {
  const out = path.join(tmp, tag);
  execFileSync(cli, ["build", entry, "--target", "v2", "--out", out + ".wasm"]);
  return out;
}

function wrap(name, args) {
  const entry = path.join(bench, name + ".Wrela");
  const line = 'import "phase40_solar_tangent_sites.Wrela" as Trial<' + args + '>;';
  fs.writeFileSync(entry, line + "\nworld " + name + " {}\n");
  return entry;
}

// One checked step includes the first full material advance. Check every
// named law, and require one particular failure for the invalid geometry.
function nativeLaws(entry, prefix, invalid = false) {
  const run = spawnSync(cli, ["run", entry, "--verify", "wasm", "--ticks", "1"],
    {encoding: "utf8", maxBuffer: 2 ** 22});
  if (run.error) throw run.error;
  assert.equal(run.status, invalid ? 1 : 0, run.stderr);
  const report = JSON.parse(run.stdout);
  assert.equal(report.ok, !invalid);
  assert.equal(report.checkedSteps, 1);
  assert.equal(report.lawViolation, invalid);
  const laws = ["communities", "inventory_bounds", "ecology_hydro_bounds", "water_closed",
    "soil_closed", "thermal_closed", "carbon_closed", "oxygen_closed", "nutrient_closed"];
  const names = ["licensed_site_geometry", "qualified_material_horizon", "common_site_frame",
    "entering_pose_owned", ...laws.map(l => "East__" + l), ...laws.map(l => "West__" + l)];
  for (const n of names) {
    const firstFailedStep = invalid && n === "licensed_site_geometry" ? 1 : null;
    assert.deepEqual(report.lawMonitor[prefix + n], {firstFailedStep, samples: 1}, n);
  }
}

function packet(w, key) {
  const bytes = w.readField(key + "_sky", 0);
  const v = new DataView(bytes.buffer, bytes.byteOffset, 32);
  return Array.from({length: 8}, (_, i) => v.getInt32(i * 4, true));
}

// Hash each physical field, not the instance-qualified spelling, the
// observation, the other watershed, or the declaring world's whole state.
function digest(w, abi, site, omitEpoch = false) {
  const prefix = "field." + site + "__";
  const cols = abi.columns.filter(c => c.seg === "state" && c.name.startsWith(prefix));
  assert(cols.some(c => c.name === prefix + "water" && c.card === 4096));
  const bytes = w.state();
  const hash = createHash("sha256");
  for (const c of cols) {
    if (omitEpoch && c.name === prefix + "epoch") continue;
    hash.update(c.name.slice(prefix.length));
    hash.update(bytes.subarray(c.off, c.off + c.bytes));
  }
  return hash.digest("hex");
}

// Test-only clock placement. Never transfer an archive between sources.
// Compare two different descriptions of the same day instead of implementing
// the sun, canopy or evaporation laws a second time in this harness.
function placeClock(abi, bytes, age) {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.length);
  view.setUint32(0, (64 * age) >>> 0, true);
  for (const key of ["field.East__epoch", "field.West__epoch", "hold.0", "hold.1"]) {
    const c = abi.columns.find(col => col.name === key);
    assert(c && c.seg === "state" && c.card === 4096 && c.elemBytes === 4);
    for (let i = 0; i < c.card; i++) view.setUint32(c.off + 4 * i, age, true);
  }
  return bytes;
}

async function lifetime(tag, warm) {
  const abi = manifest(tag);
  const terminal = 2 ** 32 - 1;
  for (const boundary of [2 ** 26, 2 ** 30, 2 ** 31, terminal]) {
    const start = boundary - 1;
    const w = await load(tag, placeClock(abi, warm.slice(), start));
    let cold;
    for (let t = 0; t < 195; ++t) {
      if (t === 64) cold = await load(tag, w.state());
      w.tick();
      if (cold) {
        cold.tick();
        for (const seg of ["state", "input", "output"])
          assert.deepEqual(w[seg](), cold[seg](), "clock suffix failed cold replay");
      }
      const prior = Math.min(terminal, start + Math.ceil(t / 64));
      const raw = w.state();
      assert.equal(new DataView(raw.buffer, raw.byteOffset).getUint32(0, true),
                   (64 * start + t + 1) >>> 0);
      assert.equal(w.readField("horizon_exhausted", 0), Number(prior === terminal));
      for (const side of ["east", "west"]) {
        assert.equal(w.readField(side + "_epoch", 0) >>> 0, prior);
        assert.equal(packet(w, side)[0], prior === terminal ? 0 : 2);
      }
    }
    if (boundary === terminal) {
      const forged = await load(tag, placeClock(abi, w.state(), 0));
      for (let i = 0; i < 130; ++i) {
        forged.tick();
        assert.equal(forged.readField("horizon_exhausted", 0), 1);
        for (const side of ["east", "west"])
          assert.deepEqual(packet(forged, side), [0, -1, 0, 0, 0, 0, 0, 0]);
      }
      continue;
    }

    const shifted = build(wrap("Offset", [2, 0, 96, boundary % 27000]), "offset" + boundary);
    const ref = await load(shifted);
    const origin = await load(tag, placeClock(abi, read(tag, "state"), boundary));
    const refAbi = manifest(shifted);
    for (let tick = 1; tick <= 130; tick++) {
      origin.tick();
      ref.tick();
      if (tick < 2 || (tick - 2) % 64 !== 0) continue;
      for (const site of ["East", "West"]) {
        const side = site.toLowerCase();
        assert.deepEqual(packet(origin, side), packet(ref, "Trial__" + side));
        // Only the two multiples of 2^30 have matching material age as well.
        if (boundary >= 2 ** 30)
          assert.equal(digest(origin, abi, site, true), digest(ref, refAbi, "Trial__" + site, true),
                       "high solar epoch never reached the physical sites");
      }
    }
  }

  const midnight = await load(build(wrap("Midnight", [2, 0, 96, 26998]), "midnight"));
  const noon = await load(tag);
  for (let t = 1; t <= 258; ++t) {
    midnight.tick();
    if (t <= 128) continue;
    noon.tick();
    if (t > 129) for (const side of ["east", "west"])
      assert.deepEqual(packet(midnight, "Trial__" + side), packet(noon, side));
  }
}

async function qualify() {
  fs.mkdirSync(bench);
  const source = path.join(root, "cartridges");
  fs.cpSync(path.join(source, "std"), path.join(tmp, "std"), {recursive: true});
  const base = "phase40_watershed.Wrela";
  const pair = "phase40_solar_tangent_sites.Wrela";
  for (const name of [base, pair])
    fs.copyFileSync(path.join(source, "bench_v2", name), path.join(bench, name));
  const stock = build(path.join(bench, base), "default");
  assert.deepEqual(manifest(stock), manifest(baseline), "stock ABI drift");
  for (const ext of ["wasm", "state", "wgsl"])
    assert(read(stock, ext).equals(read(baseline, ext)), "stock " + ext + " drift");

  const main = path.join(bench, pair);
  const pole = wrap("Pole", [4, 128, 128, 0]);
  nativeLaws(main, "");
  nativeLaws(pole, "Trial__");
  nativeLaws(wrap("Invalid", [6, 128, 128, 0]), "Trial__", true);
  const entries = [main, wrap("Edge", [3, 256, 160, 0]), wrap("Shift", [2, 0, 96, 13500]), pole];
  const tags = entries.map((entry, i) => build(entry, "case" + i));
  const abis = tags.map(manifest);
  const worlds = await Promise.all(tags.map(tag => load(tag)));
  const scopes = ["", "Trial__", "Trial__", "Trial__"];
  let cold;
  for (let t = 1; t <= 130; ++t) {
    const frames = worlds.map((w, i) => {
      const scope = scopes[i];
      const epoch = w.readField(scope + "East__epoch", 0);
      assert.equal(epoch, w.readField(scope + "West__epoch", 0));
      w.tick();
      const sky = ["east", "west"].map(site => {
        const key = scope + site;
        assert.equal(w.readField(key + "_epoch", 0), epoch, "observer missed prior commit");
        const v = packet(w, key);
        if (epoch === 0) assert.deepEqual(v, [0, -1, 0, 0, 0, 0, 0, 0]);
        else if (i === 3 && site === "west") assert.deepEqual(v, [1, 0, 0, 0, 0, 0, 0, 0]);
        else assert.equal(v[0], 2, "full geographic frame required");
        return v;
      });
      return sky;
    });
    if (t === 63) cold = await load(tags[0], worlds[0].state());
    else if (cold) {
      cold.tick();
      for (const seg of ["state", "input", "output"])
        assert.deepEqual(cold[seg](), worlds[0][seg](), "fresh checkpoint drift in " + seg);
    }
    if (t < 2 || (t - 2) % 64 !== 0) continue;
    const [a, b, c] = frames;
    assert(a[0][1] > 0 && c[1][1] > 0, "expected illuminated witnesses");
    assert.equal(a[1][1], 0);
    assert.equal(c[0][1], 0);
    assert.deepEqual(a[0], b[0]);
    assert.deepEqual(b[0], b[1]);
    const state = (i, site) => digest(worlds[i], abis[i], scopes[i] + site);
    assert.notEqual(state(0, "East"), state(0, "West"), "exposure did not reach material fields");
    assert.equal(state(0, "East"), state(1, "East"));
    assert.equal(state(1, "East"), state(1, "West"));
    assert.equal(state(0, "East"), state(2, "West"));
    assert.equal(state(0, "West"), state(2, "East"));
  }
  await lifetime(tags[0], worlds[0].state());
  console.log("Clock boundaries, exact default, material laws, invalid site, pole, edge, reversed day and cold replay passed.");
}

try { await qualify(); }
finally { fs.rmSync(tmp, {recursive: true, force: true}); }
