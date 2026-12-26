//! Which network the plug-in works with: the one in its folder, else the one built in.
//!
//! The one in the folder may have learned from our people's voices, which must not stand in the repository, or
//! be another one to try in the hall.

use dfb_core::Network;
use std::{fs, io, path::Path};

/// Trained on public voices only, see `models/README.md`.
const BUILT_IN: &[u8] = include_bytes!("../../../models/voice.dfnn");
const FILE: &str = "voice.dfnn";

/// The network, and which one it is, for the log.
pub fn network(folder: Option<&Path>) -> (Network, String) {
    let file = folder.map(|f| f.join(FILE));
    let found = file.and_then(|path| match fs::read(&path) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => None,
        Err(e) => Some((Err(e.to_string()), path)),
        Ok(bytes) => Some((load(&bytes), path)),
    });
    if let Some((Ok(net), path)) = found {
        let which = format!("{}, {}", name(&net), path.display());
        return (net, which);
    }
    let net = load(BUILT_IN).expect("the tests have loaded it");
    let mut which = format!("{}, built in", name(&net));
    if let Some((Err(e), path)) = found {
        which += &format!("; {} IS NOT USED: {e}", path.display());
    }
    (net, which)
}

fn load(weights: &[u8]) -> Result<Network, String> {
    let net = Network::load(weights).map_err(|e| e.to_string())?;
    if net.hears_return() {
        Ok(net)
    } else {
        Err("this network does not hear the return".into())
    }
}

/// The training it comes from, the step, and what was made of it since.
fn name(net: &Network) -> String {
    let about = |key: &str| net.about().get(key).map(|v| v.to_string());
    let [run, step, note] = ["run", "step", "note"].map(about);
    let mut name = format!(
        "network {} step {}",
        run.unwrap_or_default(),
        step.unwrap_or_default()
    );
    if let Some(note) = note {
        name += &format!(" ({note})");
    }
    name.replace('"', "")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_network_in_the_folder_goes_before_the_one_built_in() {
        let folder = std::env::temp_dir().join(format!("dfb-weights-{}", std::process::id()));
        fs::create_dir_all(&folder).unwrap();
        let file = folder.join("voice.dfnn");
        let built_in = network(None);
        assert!(built_in.1.starts_with("network "), "{}", built_in.1);
        assert!(built_in.1.ends_with("built in"), "{}", built_in.1);
        // Without the file, and without a folder at all.
        assert_eq!(network(Some(&folder)).1, built_in.1);

        // The same network under another name.
        let run = b"\"run\": \"";
        let at = BUILT_IN.windows(run.len()).position(|w| w == run);
        let at = at.expect("the weights do not say what run they come from") + run.len();
        let mut bytes = BUILT_IN.to_vec();
        bytes[at..at + 3].copy_from_slice(b"our");
        fs::write(&file, &bytes).unwrap();
        let ours = network(Some(&folder));
        assert!(ours.1.contains("network our"), "{}", ours.1);
        assert!(ours.1.ends_with(&file.display().to_string()), "{}", ours.1);

        // A file that is no network must not silence the preacher, and somebody has to learn of it.
        for broken in [&bytes[..1000], b"", b"no network"] {
            fs::write(&file, broken).unwrap();
            let (_, about) = network(Some(&folder));
            assert!(about.starts_with(&built_in.1), "{about}");
            assert!(about.contains("IS NOT USED"), "{about}");
        }
        fs::remove_dir_all(&folder).unwrap();
    }
}
