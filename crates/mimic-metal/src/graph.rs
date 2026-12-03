use anyhow::{Context, Result, ensure};
use mimic_gencoord::graph::Ops;
use objc2::rc::Retained;
use objc2_foundation::{NSArray, NSData, NSNumber};
use objc2_metal_performance_shaders::MPSDataType;
use objc2_metal_performance_shaders_graph::{MPSGraph, MPSGraphOptions, MPSGraphTensor};

pub(crate) type Value = Retained<MPSGraphTensor>;

pub(crate) fn shape(dims: &[usize]) -> Retained<NSArray<NSNumber>> {
    NSArray::from_retained_slice(
        &dims
            .iter()
            .copied()
            .map(NSNumber::new_usize)
            .collect::<Vec<_>>(),
    )
}

pub(crate) fn dimensions(value: &Value) -> Result<Vec<usize>> {
    // SAFETY: Every exported graph value has a fixed numeric shape.
    let dims = unsafe { value.shape() }.context("MPSGraph returned a dynamic shape")?;
    Ok(dims.iter().map(|dim| dim.unsignedIntegerValue()).collect())
}

pub(crate) struct Graph(pub(crate) Retained<MPSGraph>);

impl Graph {
    pub(crate) fn new() -> Self {
        // SAFETY: Synchronous results keep shared output buffers valid at the Candle boundary.
        unsafe {
            let graph = MPSGraph::new();
            graph.setOptions(MPSGraphOptions::SynchronizeResults);
            Self(graph)
        }
    }

    pub(crate) fn gradients(
        &self,
        loss: &Value,
        wrt: crate::executable::Symbols,
    ) -> Result<crate::executable::Symbols> {
        let requested = NSArray::from_retained_slice(&wrt.values().cloned().collect::<Vec<_>>());
        // SAFETY: The requested variables and scalar loss belong to this graph.
        let grads = unsafe {
            self.0
                .gradientForPrimaryTensor_withTensors_name(loss, &requested, None)
        };
        wrt.into_iter()
            .map(|(name, value)| {
                let grad = grads
                    .objectForKey(&value)
                    .with_context(|| format!("missing gradient for {name}"))?;
                Ok((name, grad))
            })
            .collect()
    }

    pub(crate) fn frame(&self, tensor: &Value, i: usize, dims: &[usize]) -> Result<Value> {
        self.reshape(&self.slice(tensor, 0, i, 1)?, dims)
    }

    pub(crate) fn input(&self, dims: &[usize]) -> Value {
        // SAFETY: Segment inputs have fixed, validated float32 dimensions.
        unsafe {
            self.0.placeholderWithShape_dataType_name(
                Some(&shape(dims)),
                MPSDataType::Float32,
                None,
            )
        }
    }

    fn scalar(&self, value: f64) -> Value {
        // SAFETY: A one-element float32 constant broadcasts over all segment dimensions.
        unsafe {
            self.0
                .constantWithScalar_shape_dataType(value, &shape(&[1]), MPSDataType::Float32)
        }
    }

    pub(crate) fn slice(&self, x: &Value, axis: usize, start: usize, len: usize) -> Result<Value> {
        // SAFETY: The expression's fixed shapes determine the slice bounds.
        Ok(unsafe {
            self.0.sliceTensor_dimension_start_length_name(
                x,
                axis,
                start.try_into()?,
                len.try_into()?,
                None,
            )
        })
    }

    pub(crate) fn join(&self, xs: &[Value], axis: isize) -> Value {
        // SAFETY: All inputs belong to this graph and agree on the other axes.
        unsafe {
            self.0
                .concatTensors_dimension_name(&NSArray::from_retained_slice(xs), axis, None)
        }
    }

    pub(crate) fn mean(&self, x: &Value, axis: usize) -> Value {
        // SAFETY: MPSGraph retains the reduced dimension with length one.
        unsafe { self.0.meanOfTensor_axes_name(x, &shape(&[axis]), None) }
    }

    pub(crate) fn gelu(&self, x: &Value) -> Result<Value> {
        let scaled = self.affine(x, std::f64::consts::FRAC_1_SQRT_2, 0.)?;
        // SAFETY: The argument and result are float32 graph values.
        let erf = unsafe { self.0.erfWithTensor_name(&scaled, None) };
        self.mul(&self.affine(x, 0.5, 0.)?, &self.affine(&erf, 1., 1.)?)
    }

    pub(crate) fn tanh(&self, x: &Value) -> Value {
        // SAFETY: The input belongs to this graph.
        unsafe { self.0.tanhWithTensor_name(x, None) }
    }

    pub(crate) fn dot(&self, a: &Value, b: &Value) -> Result<Value> {
        let product = self.mul(a, b)?;
        // SAFETY: A reduction over all axes produces a scalar with singleton dimensions.
        let reduced = unsafe {
            self.0
                .reductionSumWithTensor_axes_name(&product, None, None)
        };
        self.reshape(&reduced, &[1])
    }
}

macro_rules! binary {
    ($method:ident, $selector:ident) => {
        fn $method(&self, a: &Value, b: &Value) -> Result<Value> {
            // SAFETY: Both operands belong to the same statically shaped graph.
            Ok(unsafe { self.0.$selector(a, b, None) })
        }
    };
}

macro_rules! unary {
    ($method:ident, $selector:ident) => {
        fn $method(&self, x: &Value) -> Result<Value> {
            // SAFETY: The operand is a float32 tensor in this graph.
            Ok(unsafe { self.0.$selector(x, None) })
        }
    };
}

impl Ops for Graph {
    type Value = Value;
    type Error = anyhow::Error;

    binary!(add, additionWithPrimaryTensor_secondaryTensor_name);
    binary!(sub, subtractionWithPrimaryTensor_secondaryTensor_name);
    binary!(mul, multiplicationWithPrimaryTensor_secondaryTensor_name);
    binary!(div, divisionWithPrimaryTensor_secondaryTensor_name);
    binary!(
        matmul,
        matrixMultiplicationWithPrimaryTensor_secondaryTensor_name
    );
    unary!(sqrt, squareRootWithTensor_name);
    unary!(sin, sinWithTensor_name);
    unary!(cos, cosWithTensor_name);

    fn part(&self, x: &Value, start: usize, len: usize) -> Result<Value> {
        let rank = dimensions(x)?.len();
        self.slice(
            x,
            rank.checked_sub(1).context("cannot slice a scalar")?,
            start,
            len,
        )
    }

    fn cat(&self, xs: &[Value]) -> Result<Value> {
        ensure!(!xs.is_empty(), "cannot concatenate an empty tensor list");
        let axis = dimensions(&xs[0])?
            .len()
            .checked_sub(1)
            .context("cannot concatenate scalar tensors")?;
        Ok(self.join(xs, isize::try_from(axis)?))
    }

    fn affine(&self, x: &Value, scale: f64, bias: f64) -> Result<Value> {
        let scaled = if scale == 1. {
            x.clone()
        } else {
            self.mul(x, &self.scalar(scale))?
        };
        if bias == 0. {
            Ok(scaled)
        } else {
            self.add(&scaled, &self.scalar(bias))
        }
    }

    fn scalar_over(&self, numerator: f64, x: &Value) -> Result<Value> {
        self.div(&self.scalar(numerator), x)
    }

    fn sum(&self, x: &Value) -> Result<Value> {
        let axis = dimensions(x)?
            .len()
            .checked_sub(1)
            .context("cannot reduce a scalar")?;
        // SAFETY: The last-axis reduction in MPSGraph keeps the singleton dimension.
        Ok(unsafe {
            self.0
                .reductionSumWithTensor_axis_name(x, isize::try_from(axis)?, None)
        })
    }

    fn down(&self, _like: &Value) -> Result<Value> {
        let bytes = [0f32, 0., -1.].map(f32::to_ne_bytes).concat();
        // SAFETY: The data holds exactly three native-endian float32 values.
        Ok(unsafe {
            self.0.constantWithData_shape_dataType(
                &NSData::with_bytes(&bytes),
                &shape(&[3]),
                MPSDataType::Float32,
            )
        })
    }

    fn reshape(&self, x: &Value, dims: &[usize]) -> Result<Value> {
        // SAFETY: Equation construction preserves the element count.
        Ok(unsafe { self.0.reshapeTensor_withShape_name(x, &shape(dims), None) })
    }

    fn transpose(&self, x: &Value, a: usize, b: usize) -> Result<Value> {
        // SAFETY: Both axes are defined by the fixed model layout.
        Ok(unsafe {
            self.0
                .transposeTensor_dimension_withDimension_name(x, a, b, None)
        })
    }
}
