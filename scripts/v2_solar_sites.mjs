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
function digest(w, abi, site) {
  const prefix = "field." + site + "__";
  const cols = abi.columns.filter(c => c.seg === "state" && c.name.startsWith(prefix));
  assert(cols.some(c => c.name === prefix + "water" && c.card === 4096));
  const bytes = w.state();
  const hash = createHash("sha256");
  for (const c of cols) {
    hash.update(c.name.slice(prefix.length));
    hash.update(bytes.subarray(c.off, c.off + c.bytes));
  }
  return hash.digest("hex");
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
  console.log("Exact default, material laws, invalid site, pole, edge, reversed day and cold replay passed.");
}

try { await qualify(); }
finally { fs.rmSync(tmp, {recursive: true, force: true}); }
