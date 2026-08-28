#![cfg(feature = "engine")]

use std::f32::consts::PI;
use std::path::PathBuf;

const SR: f32 = 44_100.0;
const SECONDS: usize = 12;
const EDGE: usize = 8 * uvr::HOP;

fn model() -> Option<PathBuf> {
    let path = PathBuf::from(std::env::var_os("UVR_MODEL")?);
    path.exists().then_some(path)
}

fn fixture(vocal_in_right: f32) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let n = SECONDS * SR as usize;
    let (mut mix, mut backing, mut sung) = (Vec::new(), Vec::new(), Vec::new());
    for i in 0..n {
        let t = i as f32 / SR;
        let chord = 0.21 * (2.0 * PI * 220.0 * t).sin() + 0.21 * (2.0 * PI * 330.0 * t).sin();
        let voice = vocal_in_right * 0.35 * (2.0 * PI * 440.0 * t + 3.0 * (2.0 * PI * 5.5 * t).sin()).sin();
        backing.push(chord);
        sung.push(voice);
        mix.push(chord + voice);
    }
    (mix, backing, sung)
}

fn like(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let (a, b) = (&a[EDGE..n - EDGE], &b[EDGE..n - EDGE]);
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let scale = a.iter().map(|x| x * x).sum::<f32>().sqrt() * b.iter().map(|x| x * x).sum::<f32>().sqrt();
    dot / (scale + 1e-12)
}

fn rms(a: &[f32]) -> f32 {
    (a[EDGE..a.len() - EDGE].iter().map(|s| s * s).sum::<f32>() / (a.len() - 2 * EDGE) as f32).sqrt()
}

#[test]
fn the_vocal_stem_is_the_vocal_and_the_rest_is_left_behind() {
    let Some(model) = model() else { return };
    let (mix, backing, sung) = fixture(1.0);
    let separator = uvr::Separator::open(&model).expect("open the separator");
    let (vocal, _) = separator.vocal(&mix, &mix).expect("separate");

    assert_eq!(vocal.len(), mix.len());
    assert!(vocal.iter().all(|s| s.is_finite()), "the vocal stem holds infinities");
    assert!(
        like(&vocal, &sung) > 0.95,
        "the vocal stem is only {:.3} the sung tone",
        like(&vocal, &sung)
    );
    let kept = rms(&vocal) / rms(&sung);
    assert!(
        (0.8..1.2).contains(&kept),
        "the vocal came back at {kept:.2} of its level"
    );

    let instrumental: Vec<f32> = mix.iter().zip(&vocal).map(|(m, v)| m - v).collect();
    assert!(
        like(&instrumental, &backing) > 0.9,
        "the instrumental is only {:.3} the backing",
        like(&instrumental, &backing)
    );
    let worst = mix
        .iter()
        .zip(vocal.iter().zip(&instrumental))
        .fold(0.0_f32, |m, (mix, (v, i))| m.max((v + i - mix).abs()));
    assert!(worst < 1e-5, "the stems do not add back up: {worst}");
}

#[test]
fn the_channels_are_not_crossed_or_interleaved() {
    let Some(model) = model() else { return };
    let (loud, _, sung_loud) = fixture(1.0);
    let (quiet, _, sung_quiet) = fixture(0.4);
    let separator = uvr::Separator::open(&model).expect("open the separator");
    let (vocal_l, vocal_r) = separator.vocal(&loud, &quiet).expect("separate");

    assert!(
        like(&vocal_l, &sung_loud) > 0.85,
        "the left stem is {:.3} the left vocal, at {:.4} against {:.4}",
        like(&vocal_l, &sung_loud),
        rms(&vocal_l),
        rms(&sung_loud)
    );
    assert!(
        like(&vocal_r, &sung_quiet) > 0.85,
        "the right stem is {:.3} the right vocal, at {:.4} against {:.4}",
        like(&vocal_r, &sung_quiet),
        rms(&vocal_r),
        rms(&sung_quiet)
    );
    let ratio = rms(&vocal_r) / rms(&vocal_l);
    assert!(
        (0.28..0.55).contains(&ratio),
        "the panning came back as {ratio:.2}, not 0.4"
    );
}

#[test]
fn a_song_longer_than_one_segment_keeps_its_length_and_its_seams() {
    let Some(model) = model() else { return };
    let (mix, _, sung) = fixture(1.0);
    let separator = uvr::Separator::open(&model).expect("open the separator");
    assert!(
        mix.len() > separator.segment_len() * 2,
        "the fixture fits in one segment"
    );

    let mut seen = 0;
    let (vocal, _) = separator
        .vocal_with(&mix, &mix, &mut |done, total| {
            assert!(done <= total);
            seen = seen.max(done);
            true
        })
        .expect("separate");
    assert_eq!(vocal.len(), mix.len());
    assert!(seen >= 3, "only {seen} segments were reported");
    assert!(
        like(&vocal, &sung) > 0.95,
        "the joined stem drifted: {:.3}",
        like(&vocal, &sung)
    );
}

#[test]
fn stopping_between_segments_is_reported_rather_than_finishing() {
    let Some(model) = model() else { return };
    let (mix, _, _) = fixture(1.0);
    let err = uvr::Separator::open(&model)
        .expect("open the separator")
        .vocal_with(&mix, &mix, &mut |done, _| done == 0)
        .expect_err("a cancelled run came back as a success");
    assert!(matches!(err, uvr::Error::Cancelled), "{err}");
}

#[test]
fn nonsense_input_is_reported_rather_than_panicking() {
    let Some(model) = model() else { return };
    let separator = uvr::Separator::open(&model).expect("open the separator");
    assert!(separator.vocal(&[0.0; 100], &[0.0; 200]).is_err());
    assert_eq!(separator.vocal(&[], &[]).unwrap(), (Vec::new(), Vec::new()));
    let too_long = vec![0.0_f32; separator.segment_len() + 1];
    assert!(separator.segment(&too_long, &too_long).is_err());
    assert_eq!(separator.vocal(&[0.0; 4096], &[0.0; 4096]).unwrap().0.len(), 4096);
}
