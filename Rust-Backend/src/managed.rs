//! Desktop entry point. Standalone developer commands keep their offline formats.
use super::*;

fn check(root: &Path, path: &Path, weights: bool, shaders: bool) -> Result<()> {
    let suffix = path
        .extension()
        .unwrap_or_default()
        .to_string_lossy()
        .to_ascii_lowercase();
    let folder = match suffix.as_str() {
        "vksr" if weights => "Weights",
        "glsl" | "hlsl" | "a4kvk" | "stellium" if shaders => "shaders",
        #[cfg(windows)]
        "vsrhlsl" if shaders && !weights && path.file_name().is_some_and(|n|
            n.eq_ignore_ascii_case("OpenNGU-AA-Medium-BestMatch-2x-SDR.hlsl.vsrhlsl")) => "shaders",
        _ => bail!("Unsupported managed model: {}", path.display()),
    };
    let resolved = path
        .canonicalize()
        .with_context(|| path.display().to_string())?;
    ensure!(
        resolved.is_file()
            && resolved.starts_with(root.join(folder).canonicalize()?)
            && resolved
                .extension()
                .is_some_and(|s| s.eq_ignore_ascii_case(&suffix)),
        "Expected a managed file under {folder}: {}",
        path.display()
    );
    if suffix == "vksr" && ext(path) == "vksr" {
        use std::io::Read;
        let mut magic = [0; 4];
        std::fs::File::open(path)?.read_exact(&mut magic)?;
        ensure!(
            matches!(&magic, b"VG01" | b"VS01"),
            "Invalid VKSR: {}",
            path.display()
        );
    }
    Ok(())
}

pub(super) fn validate(opt: &Args, root: &Path) -> Result<()> {
    ensure!(
        opt.hdr_model.is_none(),
        "Use --hdr-peak for managed HDR output"
    );
    if let Some(p) = &opt.model {
        if ext(p) == "rvh" {
            for file in rvh::weights(p)? {
                let resolved = file.canonicalize().with_context(|| file.display().to_string())?;
                ensure!(resolved.is_file() && resolved.starts_with(root.join("Weights").canonicalize()?),
                    "Expected managed RVH weights");
            }
        } else {
            check(root, p, true, true)?;
        }
    }
    for p in [&opt.rife, &opt.stsr_region, &opt.stsr_base]
        .into_iter()
        .flatten()
    {
        check(root, p, true, false)?;
    }
    for p in [&opt.stsr_shader, &opt.stsr_hybrid_shader]
        .into_iter()
        .flatten()
    {
        check(root, p, false, true)?;
    }
    #[cfg(windows)]
    if let Some(json) = &opt.sequence {
        for (_, path) in sequence::parse(json)? {
            if let Some(p) = path {
                check(root, &p, true, true)?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn managed_input_excludes_legacy_files_and_unmanaged_weights() -> Result<()> {
        let root = std::env::temp_dir().join(format!("managed-models-{}", std::process::id()));
        let weights = root.join("Weights");
        std::fs::create_dir(&root)?;
        std::fs::create_dir(&weights)?;
        std::fs::create_dir(root.join("shaders"))?;
        let mut args = Args::try_parse_from(["enhance", "--input", "clip.mkv"])?;
        let ok = weights.join("test.vksr");
        let shader = root.join("shaders/test.hlsl");
        std::fs::write(&ok, b"SR01")?;
        std::fs::write(&shader, b"shader")?;
        args.model = Some(ok.clone());
        validate(&args, &root)?;
        args.model = Some(shader.clone());
        validate(&args, &root)?;
        let legacy = root.join("shaders/test.vsrhlsl");
        std::fs::write(&legacy, b"VSRHLSL1")?;
        args.model = Some(legacy);
        assert!(validate(&args, &root).is_err());
        args.model = Some(ok.clone());
        args.rife = Some(shader);
        assert!(validate(&args, &root).is_err());
        args.rife = None;
        for path in [
            "a.pth",
            "a.onnx",
            "a.param",
            "a.bin",
            "a.pkl",
            "a.tvk",
            "../test.vksr",
        ] {
            let path = weights.join(path);
            std::fs::write(&path, b"SR01")?;
            args.model = Some(path);
            assert!(validate(&args, &root).is_err());
        }
        std::fs::write(&ok, b"invalid package")?;
        args.model = Some(ok);
        assert!(validate(&args, &root).is_err());
        #[cfg(windows)]
        {
            args.model = None;
            args.sequence = Some(serde_json::to_string(&[
                (0, None),
                (20, Some(weights.join("a.onnx"))),
            ])?);
            assert!(validate(&args, &root).is_err());
        }
        std::fs::remove_dir_all(root)?;
        Ok(())
    }
}
