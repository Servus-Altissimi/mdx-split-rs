use std::sync::Arc;

use realfft::num_complex::Complex32;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};

use crate::error::{Error, Result};

pub struct Stft {
    n_fft: usize,
    hop: usize,
    window: Vec<f32>,
    forward: Arc<dyn RealToComplex<f32>>,
    inverse: Arc<dyn ComplexToReal<f32>>,
}

impl Stft {
    pub fn new(n_fft: usize, hop: usize) -> Self {
        let mut planner = RealFftPlanner::<f32>::new();
        Self {
            n_fft,
            hop,
            window: hann_periodic(n_fft),
            forward: planner.plan_fft_forward(n_fft),
            inverse: planner.plan_fft_inverse(n_fft),
        }
    }

    pub fn bins(&self) -> usize {
        self.n_fft / 2 + 1
    }

    pub fn frames(&self, len: usize) -> usize {
        1 + len / self.hop
    }

    pub fn forward(&self, samples: &[f32]) -> Vec<Complex32> {
        let frames = self.frames(samples.len());
        let bins = self.bins();
        let padded = reflect_pad(samples, self.n_fft / 2);

        let mut buf = self.forward.make_input_vec();
        let mut spec = self.forward.make_output_vec();
        let mut out = vec![Complex32::new(0.0, 0.0); frames * bins];
        for t in 0..frames {
            let start = t * self.hop;
            for (j, b) in buf.iter_mut().enumerate() {
                *b = padded.get(start + j).copied().unwrap_or(0.0) * self.window[j];
            }
            if self.forward.process(&mut buf, &mut spec).is_err() {
                continue;
            }
            out[t * bins..(t + 1) * bins].copy_from_slice(&spec);
        }
        out
    }

    pub fn inverse(&self, spec: &[Complex32], len: usize) -> Result<Vec<f32>> {
        let bins = self.bins();
        let frames = self.frames(len);
        if spec.len() < frames * bins {
            return Err(Error::InvalidInput(format!(
                "spectrum holds {} values, {} frames of {bins} bins need {}",
                spec.len(),
                frames,
                frames * bins
            )));
        }
        let pad = self.n_fft / 2;
        let total = len + self.n_fft;
        let mut acc = vec![0.0_f32; total];
        let mut weight = vec![0.0_f32; total];

        let mut buf = self.inverse.make_input_vec();
        let mut wave = self.inverse.make_output_vec();
        let scale = 1.0 / self.n_fft as f32;
        for t in 0..frames {
            buf.copy_from_slice(&spec[t * bins..(t + 1) * bins]);
            buf[0].im = 0.0;
            buf[bins - 1].im = 0.0;
            if self.inverse.process(&mut buf, &mut wave).is_err() {
                continue;
            }
            let start = t * self.hop;
            for j in 0..self.n_fft {
                let Some(slot) = acc.get_mut(start + j) else {
                    break;
                };
                *slot += wave[j] * scale * self.window[j];
                weight[start + j] += self.window[j] * self.window[j];
            }
        }

        let mut out = acc;
        for (s, w) in out.iter_mut().zip(&weight) {
            if *w > 1e-8 {
                *s /= w;
            }
        }
        out.drain(..pad.min(out.len()));
        out.truncate(len);
        out.resize(len, 0.0);
        Ok(out)
    }
}

fn hann_periodic(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| 0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / n as f32).cos())
        .collect()
}

fn reflect_pad(samples: &[f32], pad: usize) -> Vec<f32> {
    let len = samples.len();
    let mut out = Vec::with_capacity(len + 2 * pad);
    if len <= pad {
        out.resize(pad, 0.0);
        out.extend_from_slice(samples);
        out.resize(len + 2 * pad, 0.0);
        return out;
    }
    out.extend((0..pad).map(|j| samples[pad - j]));
    out.extend_from_slice(samples);
    out.extend((0..pad).map(|j| samples[len - 2 - j]));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise(n: usize) -> Vec<f32> {
        let mut state = 0x2545_F491_4F6C_DD1D_u64;
        (0..n)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state >> 40) as f32 / 8_388_608.0 - 1.0
            })
            .collect()
    }

    #[test]
    fn the_shapes_are_the_ones_torch_produces() {
        let stft = Stft::new(6144, 1024);
        assert_eq!(stft.bins(), 3073);
        assert_eq!(stft.frames(255 * 1024), 256);
        assert_eq!(stft.forward(&noise(255 * 1024)).len(), 256 * 3073);
    }

    #[test]
    fn a_round_trip_returns_what_it_was_given() {
        let stft = Stft::new(6144, 1024);
        let x = noise(4 * 44_100);
        let back = stft.inverse(&stft.forward(&x), x.len()).unwrap();
        assert_eq!(back.len(), x.len());
        let edge = 6144;
        let worst = x[edge..x.len() - edge]
            .iter()
            .zip(&back[edge..back.len() - edge])
            .fold(0.0_f32, |m, (a, b)| m.max((a - b).abs()));
        assert!(worst < 1e-4, "round trip is off by {worst}");
    }

    #[test]
    fn a_short_window_round_trips_too() {
        let stft = Stft::new(64, 16);
        let x = noise(2048);
        let back = stft.inverse(&stft.forward(&x), x.len()).unwrap();
        let worst = x[64..x.len() - 64]
            .iter()
            .zip(&back[64..back.len() - 64])
            .fold(0.0_f32, |m, (a, b)| m.max((a - b).abs()));
        assert!(worst < 1e-4, "round trip is off by {worst}");
    }

    #[test]
    fn reflection_mirrors_rather_than_repeating_the_edge() {
        let padded = reflect_pad(&[1.0, 2.0, 3.0, 4.0, 5.0], 2);
        assert_eq!(padded, vec![3.0, 2.0, 1.0, 2.0, 3.0, 4.0, 5.0, 4.0, 3.0]);
    }

    #[test]
    fn a_signal_shorter_than_the_padding_is_not_a_panic() {
        let padded = reflect_pad(&[1.0, 2.0], 4);
        assert_eq!(padded.len(), 10);
        let stft = Stft::new(64, 16);
        assert_eq!(stft.inverse(&stft.forward(&[1.0, 2.0]), 2).unwrap().len(), 2);
    }

    #[test]
    fn a_spectrum_too_short_is_reported_rather_than_panicking() {
        let stft = Stft::new(64, 16);
        assert!(stft.inverse(&[], 1024).is_err());
    }

    #[test]
    fn silence_in_is_silence_out_rather_than_a_division_by_zero() {
        let stft = Stft::new(64, 16);
        let back = stft.inverse(&stft.forward(&vec![0.0; 512]), 512).unwrap();
        assert!(back.iter().all(|s| s.abs() < 1e-6), "silence came back loud");
    }
}
