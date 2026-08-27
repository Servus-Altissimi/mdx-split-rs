use std::path::Path;
use std::sync::Mutex;

use ort::session::Session;
use ort::value::Tensor;

use crate::error::{Error, Result};
use crate::onnx;
use crate::stft::Stft;

pub const SR: u32 = 44_100;
pub const N_FFT: usize = 7680;
pub const HOP: usize = 1024;
pub const DIM_F: usize = 3072;

pub const TRAINED_FRAMES: usize = 256;

pub struct Separator {
    session: Mutex<Session>,
    stft: Stft,
    frames: usize,
    segment: usize,
}

impl Separator {
    pub fn open(model: &Path) -> Result<Self> {
        let session = onnx::open(model, "separator")?;
        let frames = declared_frames(&session)?;
        Ok(Self {
            session,
            stft: Stft::new(N_FFT, HOP),
            frames,
            segment: HOP * (frames - 1),
        })
    }

    pub fn sample_rate(&self) -> u32 {
        SR
    }

    pub fn frames(&self) -> usize {
        self.frames
    }

    pub fn segment_len(&self) -> usize {
        self.segment
    }

    pub fn overlap(&self) -> usize {
        self.segment / 4
    }

    pub fn vocal(&self, left: &[f32], right: &[f32]) -> Result<(Vec<f32>, Vec<f32>)> {
        self.vocal_with(left, right, &mut |_, _| true)
    }

    pub fn vocal_with(
        &self,
        left: &[f32],
        right: &[f32],
        progress: &mut dyn FnMut(usize, usize) -> bool,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        if left.len() != right.len() {
            return Err(Error::InvalidInput(format!(
                "channels disagree: {} against {}",
                left.len(),
                right.len()
            )));
        }
        if left.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }
        let cuts = chunks(left.len(), self.segment, self.overlap());
        let mut out_l: Vec<f32> = Vec::with_capacity(left.len());
        let mut out_r: Vec<f32> = Vec::with_capacity(right.len());
        for (i, (start, end)) in cuts.iter().enumerate() {
            if !progress(i, cuts.len()) {
                return Err(Error::Cancelled);
            }
            let (mut piece_l, mut piece_r) = self.segment(&left[*start..*end], &right[*start..*end])?;
            piece_l.truncate(end - start);
            piece_r.truncate(end - start);
            let fade = if i == 0 { 0 } else { self.overlap() };
            join(&mut out_l, &piece_l, fade);
            join(&mut out_r, &piece_r, fade);
        }
        progress(cuts.len(), cuts.len());
        Ok((out_l, out_r))
    }

    pub fn segment(&self, left: &[f32], right: &[f32]) -> Result<(Vec<f32>, Vec<f32>)> {
        if left.len() > self.segment || right.len() > self.segment {
            return Err(Error::InvalidInput(format!(
                "a segment is {} samples, not {}",
                self.segment,
                left.len().max(right.len())
            )));
        }
        let mut l = left.to_vec();
        let mut r = right.to_vec();
        l.resize(self.segment, 0.0);
        r.resize(self.segment, 0.0);

        let bins = self.stft.bins();
        let spec_l = self.stft.forward(&l);
        let spec_r = self.stft.forward(&r);
        drop(l);
        drop(r);

        let plane = DIM_F * self.frames;
        let mut input = vec![0.0_f32; 4 * plane];
        for t in 0..self.frames {
            for f in 0..DIM_F {
                let from = t * bins + f;
                let at = f * self.frames + t;
                input[at] = spec_l[from].re;
                input[plane + at] = spec_r[from].re;
                input[2 * plane + at] = spec_l[from].im;
                input[3 * plane + at] = spec_r[from].im;
            }
        }
        drop(spec_l);
        drop(spec_r);

        let shape = [1_i64, 4, DIM_F as i64, self.frames as i64];
        let (out_shape, out) = onnx::run_f32(&self.session, "separator", "output", || {
            Ok(vec![("input", Tensor::from_array((shape, input))?.into())])
        })?;
        if out.len() != 4 * plane {
            return Err(Error::InvalidModel(format!(
                "the separator returned {:?}, not [1, 4, {DIM_F}, {}]",
                out_shape, self.frames
            )));
        }

        let mut spec_l = vec![realfft::num_complex::Complex32::new(0.0, 0.0); self.frames * bins];
        let mut spec_r = spec_l.clone();
        for t in 0..self.frames {
            for f in 0..DIM_F {
                let to = t * bins + f;
                let at = f * self.frames + t;
                spec_l[to].re = out[at];
                spec_r[to].re = out[plane + at];
                spec_l[to].im = out[2 * plane + at];
                spec_r[to].im = out[3 * plane + at];
            }
        }
        drop(out);

        Ok((
            self.stft.inverse(&spec_l, self.segment)?,
            self.stft.inverse(&spec_r, self.segment)?,
        ))
    }
}

fn declared_frames(session: &Mutex<Session>) -> Result<usize> {
    let guard = session.lock().map_err(|_| Error::Onnx {
        stage: "separator",
        message: "session mutex poisoned".into(),
    })?;
    let input = guard
        .inputs()
        .first()
        .ok_or_else(|| Error::InvalidModel("the separator has no input".into()))?;
    let ort::value::ValueType::Tensor { shape, .. } = input.dtype() else {
        return Err(Error::InvalidModel("the separator's input is not a tensor".into()));
    };
    let dims: Vec<i64> = shape.iter().copied().collect();
    match dims.as_slice() {
        [_, 4, f, t] if *f == DIM_F as i64 && *t > 1 => Ok(*t as usize),
        _ => Err(Error::InvalidModel(format!(
            "the separator takes {dims:?}, not [batch, 4, {DIM_F}, frames]"
        ))),
    }
}

fn chunks(len: usize, chunk: usize, overlap: usize) -> Vec<(usize, usize)> {
    if len == 0 {
        return Vec::new();
    }
    if chunk == 0 || len <= chunk {
        return vec![(0, len)];
    }
    let step = chunk.saturating_sub(overlap).max(1);
    let mut cuts = Vec::new();
    let mut start = 0;
    while start < len {
        let end = (start + chunk).min(len);
        cuts.push((start, end));
        if end == len {
            break;
        }
        start += step;
    }
    cuts
}

fn join(out: &mut Vec<f32>, piece: &[f32], fade: usize) {
    if out.is_empty() || fade == 0 {
        out.extend_from_slice(piece);
        return;
    }
    let fade = fade.min(out.len()).min(piece.len());
    let base = out.len() - fade;
    for i in 0..fade {
        let t = (i + 1) as f32 / (fade + 1) as f32;
        out[base + i] = out[base + i] * (1.0 - t) + piece[i] * t;
    }
    out.extend_from_slice(&piece[fade..]);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn segment_for(frames: usize) -> usize {
        HOP * (frames - 1)
    }

    #[test]
    fn a_segment_is_exactly_the_frames_the_graph_takes() {
        for frames in [TRAINED_FRAMES, 192, 128, 64, 32] {
            let segment = segment_for(frames);
            assert_eq!(
                Stft::new(N_FFT, HOP).frames(segment),
                frames,
                "{frames} frames wants {segment} samples"
            );
        }
        assert_eq!(segment_for(TRAINED_FRAMES), 261_120);
        assert_eq!(segment_for(64), 64_512);
    }

    #[test]
    fn cuts_cover_the_whole_signal_and_overlap_by_a_quarter() {
        for frames in [TRAINED_FRAMES, 64] {
            let segment = segment_for(frames);
            let overlap = segment / 4;
            let cuts = chunks(segment * 3, segment, overlap);
            assert_eq!(cuts[0].0, 0);
            assert_eq!(cuts.last().unwrap().1, segment * 3);
            for pair in cuts.windows(2) {
                assert!(pair[1].0 < pair[0].1, "a gap between {pair:?}");
                assert_eq!(pair[0].1 - pair[1].0, overlap);
            }
        }
    }

    #[test]
    fn a_short_signal_is_one_cut() {
        let segment = segment_for(TRAINED_FRAMES);
        assert_eq!(chunks(1000, segment, segment / 4), vec![(0, 1000)]);
        assert!(chunks(0, segment, segment / 4).is_empty());
    }

    #[test]
    fn joining_preserves_the_length_the_cuts_covered() {
        let segment = segment_for(64);
        let (overlap, total) = (segment / 4, segment * 3 + 1234);
        let cuts = chunks(total, segment, overlap);
        let mut out = Vec::new();
        for (i, (start, end)) in cuts.iter().enumerate() {
            let piece = vec![1.0_f32; end - start];
            join(&mut out, &piece, if i == 0 { 0 } else { overlap });
        }
        assert_eq!(out.len(), total);
        let worst = out.iter().fold(0.0_f32, |m, s| m.max((s - 1.0).abs()));
        assert!(worst < 1e-5, "the seam changed the level by {worst}");
    }
}
