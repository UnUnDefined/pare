//! Reject accidental in-place writes, including aliases through links.
use std::{fs, io, path::Path};

pub fn separate<'a>(output: &Path, inputs: impl IntoIterator<Item = &'a Path>) -> io::Result<()> {
    if output.file_name().is_none() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "expected output filename",
        ));
    }
    let dest = match fs::metadata(output) {
        Ok(m) => m,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(e),
    };
    if dest.is_dir() {
        return Err(io::Error::new(
            io::ErrorKind::IsADirectory,
            "output is a directory",
        ));
    }
    for input in inputs {
        #[cfg(unix)]
        let same = {
            use std::os::unix::fs::MetadataExt;
            let src = fs::metadata(input)?;
            (dest.dev(), dest.ino()) == (src.dev(), src.ino())
        };
        #[cfg(not(unix))]
        let same = output.canonicalize()? == input.canonicalize()?;
        if same {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "choose a separate output",
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn input_and_output_must_be_separate() {
        let file = Path::new("Cargo.toml");
        assert!(separate(file, [Path::new("./Cargo.toml")]).is_err());
        assert!(separate(Path::new("/"), [file]).is_err());
        assert!(separate(Path::new("src"), [file]).is_err());
        assert!(separate(Path::new("bin/evis"), [file]).is_ok());
        #[cfg(unix)]
        assert!(separate(Path::new("bin/evis-cc"), [Path::new("bin/evis-c++")]).is_err());
    }
}
