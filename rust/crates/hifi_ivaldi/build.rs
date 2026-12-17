use std::path::PathBuf;

const BUNDLES: [(&str, &str); 5] = [
    (
        "melos_lufs_kweight",
        "bb8db693c6e8cc6b151749502f1c6ba6c668fb125fcb866889a70a257e27adf9",
    ),
    (
        "melos_polyphase_resample",
        "d8da7f01df712191be42f496fc99eef39d1e37eb6ed44f3a8f44faa5b3eee2b3",
    ),
    (
        "melos_mel_drc",
        "96473c3e047d49454d3cca726faf5cd37caa5148165591e15e2890d0cf734db8",
    ),
    (
        "melos_akima_pitch",
        "4b31060273db8a9e490fe6eae297c7ce1a0af74116888120659d1411c448cca5",
    ),
    (
        "melos_growl_wave_mod",
        "985b9511621380a72be7707de68c32700d2102988c5496c0c13d8ef5604f6e8f",
    ),
];

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    if std::env::var_os("CARGO_FEATURE_KERNELS").is_none() {
        return;
    }

    let bundles_root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("bundles");
    for (name, pin_sha256) in BUNDLES {
        let lock_path = bundles_root.join(name).join("ivaldi.lock.json");
        ivaldi_build::build_lock_bundle(
            &lock_path,
            ivaldi_build::BuildOptions {
                expected_lock_sha256: Some(pin_sha256.to_string()),
                ..Default::default()
            },
        )
        .unwrap_or_else(|e| panic!("hifi_ivaldi failed building locked kernel '{name}': {e}"));
    }
}
