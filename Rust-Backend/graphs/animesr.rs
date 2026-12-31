//! AnimeSR V2 单步递归。由帧服务器决定前后帧和镜头边界。
use super::{cached_graph, compile, cpu_requested, init_runtime, onnx, reflect};
use anyhow::{Context, Result, ensure};
use ort::{
    session::Session,
    value::{DynValue, Tensor},
};
use prost::Message;
use std::path::Path;

pub struct AnimeSr {
    session: Session,
    width: usize,
    height: usize,
    feedback: Option<(DynValue, DynValue)>,
}

impl AnimeSr {
    pub fn open(model: &Path, width: usize, height: usize) -> Result<Self> {
        ensure!(width > 0 && height > 0, "Invalid AnimeSR dimensions");
        let path = cached_graph(model, "animesr")?;
        let graph = onnx::Model::decode(std::fs::read(&path)?.as_slice())?.graph;
        graph.validate(16)?;
        ensure!(
            graph.inputs.len() == 3 && graph.outputs.len() == 2,
            "Invalid AnimeSR cache"
        );
        let (w, h) = (
            width.next_multiple_of(4) as i64,
            height.next_multiple_of(4) as i64,
        );
        let symbols = [
            ("H".into(), h),
            ("W".into(), w),
            ("H4".into(), h * 4),
            ("W4".into(), w * 4),
        ];
        init_runtime()?;
        let session = compile(&path, &symbols, cpu_requested()?)?;
        Ok(Self {
            session,
            width,
            height,
            feedback: None,
        })
    }

    pub fn reset(&mut self) {
        self.feedback = None;
    }

    pub fn run(&mut self, prev: &[f32], cur: &[f32], next: &[f32]) -> Result<Vec<f32>> {
        let (w, h) = (self.width, self.height);
        let (pw, ph) = (w.next_multiple_of(4), h.next_multiple_of(4));
        let mut rgb = Vec::with_capacity(9 * pw * ph);
        for frame in [prev, cur, next] {
            ensure!(frame.len() == w * h * 3, "Invalid AnimeSR frame");
            for plane in frame.chunks_exact(w * h) {
                for y in 0..ph {
                    let row = reflect(y, h) * w;
                    rgb.extend_from_slice(&plane[row..row + w]);
                    for x in w..pw {
                        rgb.push(plane[row + reflect(x, w)]);
                    }
                }
            }
        }
        let input = Tensor::from_array(([1, 9, ph, pw], rgb))?;
        if self.feedback.is_none() {
            let hr = Tensor::<f32>::from_array(([1, 3, ph * 4, pw * 4], vec![0.; 48 * pw * ph]))?;
            let hidden = Tensor::<f32>::from_array(([1, 64, ph, pw], vec![0.; 64 * pw * ph]))?;
            self.feedback = Some((hr.into_dyn(), hidden.into_dyn()));
        }
        let (previous, state) = self.feedback.as_ref().unwrap();
        let mut outputs = self.session.run(ort::inputs![input, previous, state])?;
        let hr = outputs.remove("hr").context("Missing AnimeSR image")?;
        let hidden = outputs
            .remove("next_state")
            .context("Missing AnimeSR state")?;
        let (shape, data) = hr.try_extract_tensor::<f32>()?;
        let (hidden_shape, _) = hidden.try_extract_tensor::<f32>()?;
        ensure!(
            shape[..] == [1, 3, (ph * 4) as i64, (pw * 4) as i64]
                && hidden_shape[..] == [1, 64, ph as i64, pw as i64],
            "Unexpected AnimeSR shape"
        );
        let mut result = Vec::with_capacity(48 * w * h);
        for plane in data.chunks_exact(16 * pw * ph) {
            for row in plane.chunks_exact(4 * pw).take(4 * h) {
                result.extend_from_slice(&row[..4 * w]);
            }
        }
        ensure!(
            result.iter().all(|v| v.is_finite()),
            "Non-finite AnimeSR result"
        );
        // 保留完整输出和隐藏状态供下一次调用，只有交付的帧裁边。
        self.feedback = Some((hr, hidden));
        Ok(result)
    }
}
