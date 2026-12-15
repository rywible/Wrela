//! The current compilation supplies all operand bytes. They are never
//! borrowed from the pipeline cache or copied from previous world state.
use serde_json::Value;
use wrela_abi::fingerprint;

pub(super) struct Operands {
    pub(super) bytes: Vec<u8>,
    pub(super) descriptor: Value,
}

impl Operands {
    pub(super) fn parse(metadata: &Value, max_size: usize) -> Result<Self, String> {
        let mut descriptor = metadata.clone();
        let data = &metadata["tileOperands"];
        let mut bytes = Vec::new();
        if !data.is_null() {
            // Binding 5 belongs to the entering snapshot or midpoint rings
            // in other plans. Never alias an input and a writable copy.
            if data["binding"] != 5
                || data["theorem"] != "WrelaVerify.TileOperands.decoded"
                || metadata["stepsPerDispatch"] != 2
                || metadata["dispatches"] != 1
                || metadata["midpointBinding"] != 4
                || !metadata["enteringBinding"].is_null()
                || metadata["writesInput"] != false
            {
                return Err("conflicting operand binding".into());
            }
            let words = data["words"].as_array().ok_or("missing operand words")?;
            if words.is_empty()
                || words.len() > max_size / 4
                || data["bytes"].as_u64() != Some((words.len() * 4) as u64)
            {
                return Err("invalid operand byte count".into());
            }
            for word in words {
                let n = word
                    .as_u64()
                    .and_then(|x| u32::try_from(x).ok())
                    .ok_or("invalid operand word")?;
                bytes.extend_from_slice(&n.to_le_bytes());
            }
            if data["hash"].as_u64() != Some(fingerprint(&bytes)) {
                return Err("wrong operand fingerprint".into());
            }
            // A change in decimal width moves spans for the following
            // operations. Spans are part of the full program key, but
            // neither spans nor the separately bound operand bytes are
            // part of pipeline creation. All other fields stay in both.
            if let Some(regions) = descriptor.get_mut("regions").and_then(Value::as_array_mut) {
                for region in regions {
                    let fields = region.as_object_mut().ok_or("missing region descriptor")?;
                    fields.remove("byteStart");
                    fields.remove("byteEnd");
                }
            }
            let params = descriptor["tileOperands"]
                .as_object_mut()
                .ok_or("missing operand map")?;
            params.remove("words");
            params.remove("hash");
        }
        Ok(Self { bytes, descriptor })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn fixture(bytes: [u8; 4]) -> Value {
        json!({"stepsPerDispatch":2,"dispatches":1,"midpointBinding":4,"writesInput":false,
            "tileOperands":{"theorem":"WrelaVerify.TileOperands.decoded","binding":5,"bytes":4,
                "words":[u32::from_le_bytes(bytes)],"hash":fingerprint(&bytes)}})
    }

    #[test]
    fn operand_descriptor_cannot_stand_in_for_the_payload() {
        let x = fixture([1, 2, 3, 4]);
        let y = fixture([1, 2, 3, 5]);
        let a = Operands::parse(&x, 4).unwrap();
        let b = Operands::parse(&y, 4).unwrap();
        assert_eq!(a.bytes, [1, 2, 3, 4]);
        assert_eq!(a.descriptor, b.descriptor);
        assert_ne!(a.bytes, b.bytes);
        let mut moved = x.clone();
        moved["regions"] = json!([{"byteStart":1,"byteEnd":3,"ops":2}]);
        let base = Operands::parse(&moved, 4).unwrap();
        moved["regions"][0]["byteEnd"] = 4.into();
        assert_eq!(
            base.descriptor,
            Operands::parse(&moved, 4).unwrap().descriptor
        );
        moved["regions"][0]["ops"] = 3.into();
        assert_ne!(
            base.descriptor,
            Operands::parse(&moved, 4).unwrap().descriptor
        );
        assert!(Operands::parse(&x, 3).is_err());
        for (name, value) in [
            ("binding", json!(4)),
            ("bytes", json!(8)),
            ("words", json!([0])),
            ("words", json!([-1])),
            ("words", json!([4294967296u64])),
            ("hash", json!(0)),
            ("theorem", Value::Null),
        ] {
            let mut bad = x.clone();
            bad["tileOperands"][name] = value;
            assert!(Operands::parse(&bad, 16).is_err(), "{name}");
        }
        for (name, value) in [
            ("stepsPerDispatch", json!(1)),
            ("dispatches", json!(2)),
            ("writesInput", json!(true)),
            ("enteringBinding", json!(5)),
            ("midpointBinding", json!(5)),
        ] {
            let mut bad = x.clone();
            bad[name] = value;
            assert!(Operands::parse(&bad, 16).is_err(), "{name}");
        }
    }
}
