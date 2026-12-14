use std::borrow::Cow;

use numpy::ndarray::IxDyn;
use numpy::{PyUntypedArray, PyUntypedArrayMethods};
use pyo3::exceptions::PyKeyError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyFloat, PyInt, PyMapping};

use pybamm_core::ParamRegistry;

use crate::arrays::{self, RealVector, as_array, describe};
use crate::errors::InvalidInputError;

/// A call's packed inputs: the caller's own array, or the values packed from its mapping.
#[derive(Debug)]
pub enum PackedInputs<'py> {
    Array(RealVector<'py>),
    Packed(Vec<f64>),
}

impl PackedInputs<'_> {
    /// The packed values, copied only out of an array whose layout forces it.
    pub fn values(&self) -> Cow<'_, [f64]> {
        match self {
            Self::Array(array) => array.values(),
            Self::Packed(values) => Cow::Borrowed(values),
        }
    }
}

/// What a compiled function takes and returns, used to check and pack each call's arguments.
#[derive(Debug, Clone)]
pub struct FunctionMetadata {
    /// The graph's input registry when compiled: names, registration indices and packed slots.
    pub(crate) params: ParamRegistry,
    pub(crate) n_states: usize,
    pub(crate) uses_y_dot: bool,
    pub(crate) output_len: usize,
    pub(crate) name: Option<String>,
}

impl FunctionMetadata {
    pub(crate) fn display_name(&self) -> &str {
        self.name.as_deref().unwrap_or("<anonymous>")
    }

    /// Length of a parameter-direction vector: one entry per registration index, unregistered
    /// gaps included, so not the packed width.
    pub(crate) const fn vp_len(&self) -> usize {
        self.params.index_extent()
    }

    /// Length of the packed `p`: the registry's packed width.
    pub(crate) const fn input_width(&self) -> usize {
        self.params.packed_width().get()
    }

    /// Write input `name`'s values into its packed `slot`, from a real number or any array-like
    /// of exactly `slot.len()` real values.
    fn write_input(&self, value: &Bound<'_, PyAny>, name: &str, slot: &mut [f64]) -> PyResult<()> {
        let py = value.py();
        let refuse = || {
            InvalidInputError::new_err(format!(
                "{}: input '{name}' must be a real number or an array of real numbers, got {}",
                self.display_name(),
                describe(value)
            ))
        };
        let got = if value.is_instance_of::<PyFloat>() || value.is_instance_of::<PyInt>() {
            if let [only] = slot {
                *only = value.extract::<f64>()?;
            }
            1
        } else {
            // Anything else goes through NumPy unconverted: a float conversion would drop a
            // complex value's imaginary part, and NumPy deprecates it for a one-element array.
            let array = match value.cast::<PyUntypedArray>() {
                Ok(array) => array.clone(),
                Err(_) => as_array(value).map_err(|err| {
                    if arrays::is_unreadable(&err, py) {
                        refuse()
                    } else {
                        err
                    }
                })?,
            };
            if !arrays::is_real(&array) {
                return Err(refuse());
            }
            self.write_array(&array, name, slot)?
        };
        if got != slot.len() {
            return Err(InvalidInputError::new_err(if slot.len() == 1 {
                format!(
                    "{}: input '{name}' must be a real scalar or length-1 array, got {got} values",
                    self.display_name()
                )
            } else {
                format!(
                    "{}: input '{name}' must have {} value(s), got {got}",
                    self.display_name(),
                    slot.len()
                )
            }));
        }
        Ok(())
    }

    /// Copy a real `array` into `slot` in C order when the counts agree; returns its count.
    fn write_array(
        &self,
        array: &Bound<'_, PyUntypedArray>,
        name: &str,
        slot: &mut [f64],
    ) -> PyResult<usize> {
        let count = array.len();
        if count == slot.len() {
            let values = arrays::converted::<f64, IxDyn>(array)
                .and_then(|values| arrays::readonly(&values))
                .map_err(|err| self.naming(&format!("input '{name}'"), err, array.py()))?;
            for (dst, src) in slot.iter_mut().zip(values.as_array().iter()) {
                *dst = *src;
            }
        }
        Ok(count)
    }

    /// Pack a {name: value} mapping into the stacked layout, rejecting missing
    /// or unknown names and wrong widths.
    pub(crate) fn pack(&self, inputs: &Bound<'_, PyMapping>) -> PyResult<Vec<f64>> {
        let py = inputs.py();
        // A dict is read without `__missing__`, so a defaultdict cannot invent a missing input.
        let dict = inputs.cast::<PyDict>().ok();
        let mut packed = vec![0.0; self.input_width()];
        for (_, name, slot) in self.params.registered() {
            let value = match dict {
                Some(dict) => dict.get_item(name)?,
                None => match inputs.get_item(name) {
                    Ok(value) => Some(value),
                    Err(err) if err.is_instance_of::<PyKeyError>(py) => None,
                    Err(err) => return Err(err),
                },
            };
            let value = value.ok_or_else(|| {
                InvalidInputError::new_err(format!(
                    "{}: missing input '{name}'; expected inputs {:?}",
                    self.display_name(),
                    self.params.names()
                ))
            })?;
            let (offset, width) = (slot.offset.index(), slot.width.index());
            self.write_input(&value, name, &mut packed[offset..offset + width])?;
        }
        if inputs.len()? != self.params.n_registered() {
            for key in inputs.keys()?.iter() {
                let known = key
                    .extract::<String>()
                    .is_ok_and(|key| self.params.index_of(&key).is_some());
                if !known {
                    return Err(InvalidInputError::new_err(format!(
                        "{}: unknown input '{key}'; expected inputs {:?}",
                        self.display_name(),
                        self.params.names()
                    )));
                }
            }
        }
        Ok(packed)
    }

    /// `p` as packed inputs: a 1-D array of real values, or a {name: value} mapping to pack.
    pub(crate) fn extract_p<'py>(&self, p: &Bound<'py, PyAny>) -> PyResult<PackedInputs<'py>> {
        let py = p.py();
        // A dict and a float64 array are known by their types alone, so they come before
        // other mappings, whose check falls back to `isinstance`.
        if let Ok(inputs) = p.cast_exact::<PyDict>() {
            return self.pack(inputs.as_mapping()).map(PackedInputs::Packed);
        }
        let array = if let Some(array) = RealVector::viewed(p) {
            array.map_err(|err| self.naming("p", err, py))?
        } else if let Ok(inputs) = p.cast::<PyMapping>() {
            return self.pack(inputs).map(PackedInputs::Packed);
        } else {
            p.extract::<RealVector<'py>>()
                .map_err(|err| self.refused_p(p, err))?
        };
        self.check_p(array.len())?;
        Ok(PackedInputs::Array(array))
    }

    /// The refusal of a `p` that is neither kind of input, caused by the vector's refusal
    /// `err`; any other error passes through.
    fn refused_p(&self, p: &Bound<'_, PyAny>, err: PyErr) -> PyErr {
        let py = p.py();
        if !err.is_instance_of::<InvalidInputError>(py) {
            return err;
        }
        let refused = InvalidInputError::new_err(format!(
            "{}: p must be a 1-D array of real numbers or a {{name: value}} mapping, got {}",
            self.display_name(),
            describe(p)
        ));
        // The cause says how NumPy read `p`, which its type alone does not.
        refused.set_cause(py, Some(err));
        refused
    }

    /// `err` naming `what`, the argument of this function it refuses; any other error passes
    /// through.
    fn naming(&self, what: &str, err: PyErr, py: Python<'_>) -> PyErr {
        if !err.is_instance_of::<InvalidInputError>(py) {
            return err;
        }
        InvalidInputError::new_err(format!(
            "{}: {what}: {}",
            self.display_name(),
            err.value(py)
        ))
    }

    /// Reject a `what` buffer whose length is not `expected`.
    pub(crate) fn check_len(&self, what: &str, got: usize, expected: usize) -> PyResult<()> {
        if got != expected {
            return Err(InvalidInputError::new_err(format!(
                "{}: expected {what} of length {expected}, got {got}",
                self.display_name()
            )));
        }
        Ok(())
    }

    pub(crate) fn check_p(&self, len: usize) -> PyResult<()> {
        if len != self.input_width() {
            return Err(InvalidInputError::new_err(format!(
                "{}: expected {} input values ({} parameters), got {}",
                self.display_name(),
                self.input_width(),
                self.params.n_registered(),
                len
            )));
        }
        Ok(())
    }

    /// Reject a parameter-direction vector that is not [`vp_len`](Self::vp_len) long.
    pub(crate) fn check_vp(&self, len: usize) -> PyResult<()> {
        let vp_len = self.vp_len();
        if len != vp_len {
            return Err(InvalidInputError::new_err(format!(
                "{}: expected vp of length {vp_len} (one direction per input index), got {len}",
                self.display_name()
            )));
        }
        Ok(())
    }

    /// Validate the trajectory `what`, of shape `(n_rows, n_cols)`, against `n_states` and
    /// `len(ts)`.
    pub(crate) fn check_trajectory(
        &self,
        what: &str,
        n_rows: usize,
        n_cols: usize,
        n_ts: usize,
    ) -> PyResult<()> {
        if n_rows != self.n_states {
            return Err(InvalidInputError::new_err(format!(
                "{}: {what}.shape[0] must equal n_states ({}), got {n_rows}",
                self.display_name(),
                self.n_states
            )));
        }
        if n_ts != n_cols {
            return Err(InvalidInputError::new_err(format!(
                "{}: len(ts) ({n_ts}) must equal {what}.shape[1] ({n_cols})",
                self.display_name()
            )));
        }
        Ok(())
    }

    /// Reject knot times too few, not finite, or not strictly increasing, to
    /// Hermite-interpolate within.
    pub(crate) fn check_knots(&self, ts: &[f64]) -> PyResult<()> {
        if ts.len() < 2 {
            return Err(InvalidInputError::new_err(format!(
                "{}: need >= 2 knots for Hermite interpolation, got {}",
                self.display_name(),
                ts.len()
            )));
        }
        if !ts.iter().all(|t| t.is_finite()) || !ts.windows(2).all(|pair| pair[0] < pair[1]) {
            return Err(InvalidInputError::new_err(format!(
                "{}: knot times must be finite and strictly increasing",
                self.display_name()
            )));
        }
        Ok(())
    }

    /// Reject `y_dot`-using expressions where `y_dot` is empty, which would panic.
    pub(crate) fn reject_y_dot(&self, op: &str) -> PyResult<()> {
        if self.uses_y_dot {
            return Err(InvalidInputError::new_err(format!(
                "{}: {} is not defined for expressions that use y_dot",
                self.display_name(),
                op
            )));
        }
        Ok(())
    }
}
