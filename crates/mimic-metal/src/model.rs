use crate::{
    Weights,
    executable::Symbols,
    graph::{Graph, Value},
};
use anyhow::{Context, Result, ensure};
use mimic_gencoord::graph::{Ops, relative_goal_rotation};

pub(crate) struct Model<'a> {
    pub(crate) graph: &'a Graph,
    pub(crate) weights: &'a Weights,
    pub(crate) inputs: Symbols,
}

impl Model<'_> {
    pub(crate) fn weight(&mut self, name: &str, dims: &[usize]) -> Result<Value> {
        if let Some(value) = self.inputs.get(name) {
            return Ok(value.clone());
        }
        let tensor = self
            .weights
            .get(name)
            .with_context(|| format!("missing network weight {name}"))?;
        ensure!(
            tensor.dtype() == candle_core::DType::F32 && tensor.dims() == dims,
            "invalid weight {name}, expected {dims:?}"
        );
        let value = self.graph.input(dims);
        self.inputs.insert(name.to_owned(), value.clone());
        Ok(value)
    }

    fn normalize(&mut self, prefix: &str, width: usize, input: &Value) -> Result<Value> {
        let mean = self.weight(&format!("{prefix}._mean"), &[1, width])?;
        let var = self.weight(&format!("{prefix}._var"), &[1, width])?;
        let g = self.graph;
        g.div(&g.sub(input, &mean)?, &g.affine(&g.sqrt(&var)?, 1., 0.01)?)
    }

    fn network(&mut self, name: &str, widths: &[usize], input: &Value) -> Result<Value> {
        let g = self.graph;
        let mut x = input.clone();
        for (i, dims) in widths.windows(2).enumerate() {
            let index = 3 * i;
            let [from, to] = [dims[0], dims[1]];
            let w = self.weight(&format!("{name}.{index}.weight"), &[to, from])?;
            let b = self.weight(&format!("{name}.{index}.bias"), &[to])?;
            x = g.add(&g.matmul(&x, &g.transpose(&w, 0, 1)?)?, &b)?;
            if i + 2 < widths.len() {
                let gamma = self.weight(&format!("{name}.{}.weight", index + 1), &[to])?;
                let beta = self.weight(&format!("{name}.{}.bias", index + 1), &[to])?;
                let centered = g.sub(&x, &g.mean(&x, 1))?;
                let variance = g.mean(&g.mul(&centered, &centered)?, 1);
                let norm = g.sqrt(&g.affine(&variance, 1., 1e-5)?)?;
                let scaled = g.mul(&g.div(&centered, &norm)?, &gamma)?;
                x = g.gelu(&g.add(&scaled, &beta)?)?;
            }
        }
        Ok(x)
    }

    pub(crate) fn action(
        &mut self,
        aux: &Value,
        history: &Value,
        window: &Value,
        batch: usize,
    ) -> Result<Value> {
        let g = self.graph;
        let joints = g.cat(&[g.part(window, 7, 29)?, g.part(window, 42, 29)?])?;
        let rotation = relative_goal_rotation(g, batch, aux, &g.part(window, 0, 7)?)?;
        let goal = g.cat(&[g.reshape(&joints, &[batch, 580])?, rotation])?;
        let goal = self.normalize("actor.goal_normalizers.motion", 640, &goal)?;
        let code = self.network(
            "actor.encoders.motion",
            &[640, 2048, 1024, 512, 256, 32],
            &goal,
        )?;
        let history = self.normalize("actor.obs_normalizer", 93, history)?;
        let decoder = g.cat(&[g.tanh(&code), g.reshape(&history, &[batch, 930])?])?;
        self.network("actor.decoder", &[962, 2048, 1024, 512, 256, 29], &decoder)
    }

    pub(crate) fn prediction(
        &mut self,
        rep: &Value,
        action: &Value,
        context: &Value,
    ) -> Result<Value> {
        let g = self.graph;
        let scale = self.weight("dynamics.action_scale", &[1, 29])?;
        let offset = self.weight("dynamics.action_offset", &[1, 29])?;
        let target = g.add(&g.mul(action, &scale)?, &offset)?;
        let state = self.normalize("dynamics.state_normalizer", 68, rep)?;
        let target = self.normalize("dynamics.action_normalizer", 29, &target)?;
        self.network(
            "dynamics.mlp",
            &[130, 2048, 2048, 2048, 35],
            &g.cat(&[state, target, context.clone()])?,
        )
    }
}
