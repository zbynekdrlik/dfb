//! Which network the plug-in works with: the one in its folder, else the one built in.
//!
//! The one in the folder is another one to try in the hall.

use dfb_core::Network;
use std::{
    fs,
    hash::{DefaultHasher, Hash, Hasher},
    io,
    path::Path,
    sync::{Mutex, PoisonError},
};

/// What it learned from stands in `models/README.md`.
const BUILT_IN: &[u8] = include_bytes!("../../../models/voice.dfnn");
const FILE: &str = "voice.dfnn";

/// The networks that were asked for last, each with the mark of its file: the one in the folder and the one built in. A
/// dozen microphones in one host are a dozen instances, and they read the same weights.
static LAST: Mutex<Vec<(u64, Network)>> = Mutex::new(Vec::new());
const KEPT: usize = 2;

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
    let mut mark = DefaultHasher::new();
    weights.hash(&mut mark);
    let mark = mark.finish();
    // Whatever went wrong in another instance, what is kept is whole.
    let mut last = LAST.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(at) = last.iter().position(|(of, _)| *of == mark) {
        last[at..].rotate_left(1);
        return Ok(last[last.len() - 1].1.clone());
    }
    let net = Network::load(weights).map_err(|e| e.to_string())?;
    if !net.hears_return() {
        return Err("this network does not hear the return".into());
    }
    if last.len() == KEPT {
        last.remove(0);
    }
    last.push((mark, net.clone()));
    Ok(net)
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
        let another = network(Some(&folder)).0;
        assert!(another.shares_weights(&ours.0), "each has its own");
        assert!(!another.shares_weights(&built_in.0));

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
