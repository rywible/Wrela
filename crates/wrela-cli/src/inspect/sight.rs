//! Compare the two linked programs in Lean. The client transports
//! complete sources and checks the receipt against the exact input pair.
use super::{Operation, OracleClient, OracleWorker};
use std::{error::Error, path::Path};

#[derive(Default)]
pub(super) struct Options<'a> {
    pub against: Option<&'a Path>,
    pub gaze: Option<[i32; 3]>,
    pub witness: Option<[i32; 3]>,
}

pub(super) fn triple(value: &str) -> Result<[i32; 3], Box<dyn Error>> {
    value
        .split(',')
        .map(str::parse)
        .collect::<Result<Vec<_>, _>>()?
        .try_into()
        .map_err(|_| "expected three comma-separated integers".into())
}

pub(super) struct Comparison<'a> {
    pub against: &'a Path,
    shape: &'a str,
    witness: [i32; 3],
    gaze: [i32; 3],
    camera: [i32; 3],
    size: (u32, u32),
    pub history: Option<(usize, u32)>,
}

impl<'a> Options<'a> {
    pub fn supplied(&self) -> bool {
        self.against.is_some() || self.gaze.is_some() || self.witness.is_some()
    }

    pub fn comparison(
        self,
        history: Option<(usize, u32)>,
        shape: &'a str,
        camera: [i32; 3],
        size: (u32, u32),
    ) -> Result<Comparison<'a>, Box<dyn Error>> {
        if shape.is_empty() || shape.contains(['\r', '\n']) {
            return Err("invalid sight shape".into());
        }
        Ok(Comparison {
            against: self.against.ok_or("sight needs --against OTHER.Wrela")?,
            witness: self
                .witness
                .ok_or("sight needs --witness X,Y,Z where the geometry changed")?,
            gaze: self.gaze.unwrap_or([0, 0, 2]),
            history,
            shape,
            camera,
            size,
        })
    }
}

impl Comparison<'_> {
    pub fn inspect(&self, worker: &mut OracleWorker, src: Vec<u8>) -> Result<bool, Box<dyn Error>> {
        let other = self.against;
        let right = worker.link_file(other, &std::fs::read(other)?)?;
        if !right.accepted || right.artifact.is_empty() {
            return Err(format!(
                "cannot link {} for sight comparison: {}",
                other.display(),
                right.metadata
            )
            .into());
        }
        let r = self.report(worker, src, &right.artifact, None)?;
        println!("{}", serde_json::to_string_pretty(&r)?);
        Ok(r["proved"] == true)
    }

    pub fn report(
        &self,
        worker: &mut OracleWorker,
        mut left: Vec<u8>,
        right: &[u8],
        watch: Option<(&OracleClient, &mut dyn FnMut() -> bool)>,
    ) -> Result<serde_json::Value, Box<dyn Error>> {
        let (width, height) = self.size;
        let (shape, camera) = (self.shape, self.camera);
        let [yaw, pitch, spacing] = self.gaze;
        let [u, v, w] = self.witness;
        let hashes = serde_json::json!([wrela_host::fnv1a_64(&left), wrela_host::fnv1a_64(right)]);
        let cut = left.len();
        let [x, y, z] = camera;
        left.extend_from_slice(right);
        let mut options = format!(
            "{shape}\n{width}\n{height}\nsight\n{cut}\n{x}\n{y}\n{z}\n{yaw}\n{pitch}\n{spacing}\n{u}\n{v}\n{w}"
        );
        if let Some((i, n)) = self.history {
            options.push_str(&format!("\n{i}\n{n}"));
        }
        let reply = match watch {
            Some((client, current))
                if self.history.is_some() || width.saturating_mul(height) > 128 * 128 =>
            {
                worker
                    .compare_current(client, Operation::Scanout, &left, &options, current)?
                    .ok_or("superseded comparison")?
            }
            _ => worker.request(Operation::Scanout, &left, &options)?,
        };
        let r = reply.metadata;
        if !reply.accepted {
            return Err(format!("sight comparison rejected: {r}").into());
        }
        let proved = r["proved"].as_bool().ok_or("missing sight verdict")?;
        let optical = r["opticsProved"]
            .as_bool()
            .ok_or("missing optical verdict")?;
        let paired = r["controllerTheorem"] == "WrelaVerify.Twin.history";
        let owners = r["owners"].as_u64().ok_or("missing owner count")?;
        let hist = &r["history"];
        let stage = &r["firstConflict"]["stage"];
        let history_ok = match self.history {
            None if hist.is_null() => true,
            Some((i, n)) if paired && (i as u64) < owners => {
                let k = hist["matched"].as_u64().ok_or("missing delivery prefix")?;
                if hist["owner"] != i
                    || hist["requested"] != n
                    || k > u64::from(n)
                    || hist["privateTheorem"] != "WrelaVerify.Twin.replay"
                    || hist["prefixTheorem"] != "WrelaVerify.Twin.exact_prefix"
                    || hist["comparisonTheorem"] != "WrelaVerify.Twin.compare_exact"
                    || (optical
                        && k < u64::from(n)
                        && (stage != "delivery" || r["firstConflict"]["tick"] != k + 1))
                {
                    return Err("incomplete or stale delivery prefix".into());
                }
                k == u64::from(n)
            }
            Some(_)
                if hist.is_null()
                    && (!optical || stage == if paired { "owner" } else { "controller" }) =>
            {
                false
            }
            _ => return Err("inconsistent sight replay".into()),
        };
        if r["historyRequest"] != serde_json::json!(self.history)
            || (!paired && !r["controllerTheorem"].is_null())
            || proved != (optical && history_ok)
            || r["sourceHashes"] != hashes
            || r["shape"] != shape
            || r["width"] != width
            || r["height"] != height
            || r["camera"] != serde_json::json!(camera)
            || r["gaze"] != serde_json::json!([yaw, pitch, spacing])
            || r["witness"] != serde_json::json!([u, v, w])
            || r["hardwareExecuted"] != false
            || r["ok"] != proved
            || !reply.artifact.is_empty()
            || (optical
                && (r["theorems"]
                    != serde_json::json!([
                        "WrelaVerify.Sight.distinct",
                        "WrelaVerify.Sight.scanout",
                        "WrelaVerify.Sight.fovea",
                        "WrelaVerify.Sight.observation_step"
                    ])
                    || r["scanoutSupported"] != true))
            || (!optical && !r["theorems"].is_null())
            || (proved && !r["firstConflict"].is_null())
            || (!proved && !r["firstConflict"].is_object())
        {
            return Err("incomplete or stale sight receipt".into());
        }
        Ok(r)
    }
}
