use std::path::{Path, PathBuf};

type Stereo = (Vec<f32>, Vec<f32>, u32);

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let (model, input) = match (args.next(), args.next()) {
        (Some(m), Some(i)) => (PathBuf::from(m), PathBuf::from(i)),
        _ => {
            eprintln!("usage: separate <model.onnx> <song.wav>");
            std::process::exit(2);
        }
    };

    let (mut left, mut right, rate) = read_stereo(&input)?;
    if rate != uvr::SR {
        return Err(format!("this song is at {rate} Hz; resample it to {} first", uvr::SR).into());
    }

    let separator = uvr::Separator::open(&model)?;
    let (vocal_l, vocal_r) = separator.vocal_with(&left, &right, &mut |done, total| {
        eprintln!("segment {done} of {total}");
        true
    })?;

    for (m, v) in left.iter_mut().zip(&vocal_l) {
        *m -= v;
    }
    for (m, v) in right.iter_mut().zip(&vocal_r) {
        *m -= v;
    }

    let stem = input.file_stem().unwrap_or_default().to_string_lossy().into_owned();
    write_stereo(&input.with_file_name(format!("{stem}-vocal.wav")), &vocal_l, &vocal_r)?;
    write_stereo(&input.with_file_name(format!("{stem}-instrumental.wav")), &left, &right)?;
    Ok(())
}

fn read_stereo(path: &Path) -> Result<Stereo, Box<dyn std::error::Error>> {
    let mut reader = hound::WavReader::open(path)?;
    let spec = reader.spec();
    let scale = 1.0 / (1_i64 << (spec.bits_per_sample - 1)) as f32;
    let flat: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader.samples::<f32>().collect::<Result<_, _>>()?,
        hound::SampleFormat::Int => reader
            .samples::<i32>()
            .map(|s| s.map(|v| v as f32 * scale))
            .collect::<Result<_, _>>()?,
    };
    let channels = spec.channels.max(1) as usize;
    let left = flat.iter().step_by(channels).copied().collect();
    let right = if channels > 1 {
        flat[1..].iter().step_by(channels).copied().collect()
    } else {
        flat.iter().step_by(channels).copied().collect()
    };
    Ok((left, right, spec.sample_rate))
}

fn write_stereo(path: &Path, left: &[f32], right: &[f32]) -> Result<(), Box<dyn std::error::Error>> {
    let spec = hound::WavSpec {
        channels: 2,
        sample_rate: uvr::SR,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut w = hound::WavWriter::create(path, spec)?;
    for (l, r) in left.iter().zip(right) {
        for s in [l, r] {
            w.write_sample((s.clamp(-1.0, 1.0) * i16::MAX as f32) as i16)?;
        }
    }
    w.finalize()?;
    eprintln!("wrote {}", path.display());
    Ok(())
}
