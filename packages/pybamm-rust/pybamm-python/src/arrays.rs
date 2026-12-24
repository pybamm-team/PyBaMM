//! One extractor per kind of array argument, so every binding accepts the same inputs.
//!
//! A float64 array is read in place unless its layout forces a copy; other real or integer
//! array-likes are converted once. Refusals are [`InvalidInputError`]s, which `PyO3` notes
//! with the argument's name; an error raised while `NumPy` reads an object passes through.
//!
//! A slice into a caller's buffer stays live while a call runs detached from Python, and
//! `numpy`'s borrow flags guard it only against Rust code. A Python thread writing to that
//! array meanwhile is a data race, as with any `NumPy` function.

use std::borrow::Cow;
use std::ops::Deref;
use std::sync::{Mutex, PoisonError};

use numpy::ndarray::{Array2, ArrayView1, Dimension, Ix1, Ix2, ShapeBuilder};
use numpy::{
    Element, PyArray, PyArray1, PyArray2, PyArrayDescrMethods, PyArrayMethods, PyReadonlyArray,
    PyReadwriteArray1, PyUntypedArray, PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyOverflowError, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::{Borrowed, intern};

use crate::errors::InvalidInputError;

/// A 1-D argument of real values, read as float64.
#[derive(Debug)]
pub struct RealVector<'py>(ReadArray<'py, f64, Ix1>);

impl<'py> RealVector<'py> {
    /// The values in order: borrowed when contiguous, else copied once.
    pub fn values(&self) -> Cow<'_, [f64]> {
        self.0
            .as_slice()
            .map_or_else(|_| Cow::Owned(self.0.as_array().to_vec()), Cow::Borrowed)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// `obj` read in place, or `None` unless it is a float64 vector whose layout allows that.
    pub fn viewed(obj: &Bound<'py, PyAny>) -> Option<PyResult<Self>> {
        let array = obj.cast::<PyArray1<f64>>().ok()?;
        viewable(array).then(|| readonly(array).map(Self))
    }
}

impl<'py> FromPyObject<'_, 'py> for RealVector<'py> {
    type Error = PyErr;

    fn extract(obj: Borrowed<'_, 'py, PyAny>) -> PyResult<Self> {
        real_array(obj).map(Self)
    }
}

/// A 2-D argument of real values, read as float64.
#[derive(Debug)]
pub struct RealMatrix<'py>(ReadArray<'py, f64, Ix2>);

impl RealMatrix<'_> {
    /// `(rows, columns)`.
    pub fn shape(&self) -> (usize, usize) {
        let dims = self.0.dims();
        (dims[0], dims[1])
    }

    /// The rows end to end: borrowed when C-contiguous, else gathered once.
    pub fn rows(&self) -> Cow<'_, [f64]> {
        let view = self.0.as_array();
        view.to_slice().map_or_else(
            || Cow::Owned(gather(view.rows(), view.len())),
            Cow::Borrowed,
        )
    }

    /// The columns end to end: borrowed when F-contiguous, else gathered once.
    pub fn columns(&self) -> Cow<'_, [f64]> {
        let view = self.0.as_array();
        view.reversed_axes().to_slice().map_or_else(
            || Cow::Owned(gather(view.columns(), view.len())),
            Cow::Borrowed,
        )
    }
}

/// `lanes` end to end, one lane at a time, which beats a 2-D iterator's per-element stepping.
fn gather<'a>(lanes: impl IntoIterator<Item = ArrayView1<'a, f64>>, len: usize) -> Vec<f64> {
    let mut values = Vec::with_capacity(len);
    for lane in lanes {
        values.extend(lane);
    }
    values
}

impl<'py> FromPyObject<'_, 'py> for RealMatrix<'py> {
    type Error = PyErr;

    fn extract(obj: Borrowed<'_, 'py, PyAny>) -> PyResult<Self> {
        real_array(obj).map(Self)
    }
}

/// A 1-D argument of non-negative integers, read as `usize`.
#[derive(Debug, Clone, Default)]
pub struct IndexVector(pub Vec<usize>);

impl FromPyObject<'_, '_> for IndexVector {
    type Error = PyErr;

    fn extract(obj: Borrowed<'_, '_, PyAny>) -> PyResult<Self> {
        const EXPECTED: &str = "a 1-D array of integers";
        let array = untyped(obj, EXPECTED)?;
        let kind = array.dtype().kind();
        // `numpy.asarray([])` is float64, so an empty array of any dtype is an empty index list.
        if array.ndim() != 1 || !(array.is_empty() || matches!(kind, b'i' | b'u')) {
            if array.ndim() == 1 && !obj.is_instance_of::<PyUntypedArray>() {
                // NumPy can promote mixed signed and unsigned indices to float64.
                match obj.extract::<Vec<usize>>() {
                    Ok(indices) => return Ok(Self(indices)),
                    Err(err)
                        if !is_unreadable(&err, obj.py())
                            && !err.is_instance_of::<PyOverflowError>(obj.py()) =>
                    {
                        return Err(err);
                    },
                    Err(_) => {},
                }
            }
            return Err(refusal(EXPECTED, &obj, &array));
        }
        // Unsigned values go through uint64, as int64 would wrap the largest to negatives.
        let indices = if kind == b'u' {
            non_negative(&readonly(&converted::<u64, Ix1>(&array)?)?.as_array())
        } else {
            non_negative(&readonly(&converted::<i64, Ix1>(&array)?)?.as_array())
        };
        indices.map(Self)
    }
}

/// A 1-D float64 argument a call writes its result into.
#[derive(Debug)]
pub struct RealOutput<'py> {
    array: PyReadwriteArray1<'py, f64>,
    _memory: BufferBorrow,
}

impl RealOutput<'_> {
    /// The buffer to fill.
    pub fn values(&mut self) -> PyResult<&mut [f64]> {
        // Extraction checked the layout, so this refusal is not the caller's doing.
        self.array
            .as_slice_mut()
            .map_err(|err| PyRuntimeError::new_err(err.to_string()))
    }
}

impl<'py> FromPyObject<'_, 'py> for RealOutput<'py> {
    type Error = PyErr;

    fn extract(obj: Borrowed<'_, 'py, PyAny>) -> PyResult<Self> {
        let Ok(array) = obj.cast::<PyArray1<f64>>() else {
            return Err(InvalidInputError::new_err(format!(
                "expected a 1-D float64 array to write into, got {}",
                describe(&obj)
            )));
        };
        if !(array.is_contiguous() && array.is_aligned()) {
            return Err(InvalidInputError::new_err(
                "an array to write into must be contiguous and aligned",
            ));
        }
        let output = array.try_readwrite().map_err(|err| {
            InvalidInputError::new_err(format!(
                "an array to write into must be writeable and share no memory with another \
                 argument or call ({err})"
            ))
        })?;
        Ok(Self {
            array: output,
            _memory: BufferBorrow::acquire(&*array, size_of::<f64>(), true)?,
        })
    }
}

/// `obj` borrowed for reading as a float64 array of `D`'s dimensionality, converted to one
/// first unless it already is.
fn real_array<'py, D: Dimension>(
    obj: Borrowed<'_, 'py, PyAny>,
) -> PyResult<ReadArray<'py, f64, D>> {
    if let Ok(array) = obj.cast::<PyArray<f64, D>>()
        && viewable(&array)
    {
        return readonly(&array);
    }
    let expected = match D::NDIM {
        Some(1) => "a 1-D array of real numbers",
        Some(2) => "a 2-D array of real numbers",
        _ => "an array of real numbers",
    };
    let array = untyped(obj, expected)?;
    if D::NDIM.is_some_and(|ndim| ndim != array.ndim()) || !is_real(&array) {
        return Err(refusal(expected, &obj, &array));
    }
    readonly(&converted::<f64, D>(&array)?)
}

/// Whether `array` holds real numbers: booleans, integers or floats of any width.
pub fn is_real(array: &Bound<'_, PyUntypedArray>) -> bool {
    matches!(array.dtype().kind(), b'b' | b'i' | b'u' | b'f')
}

/// Whether a view can read `array` in place: aligned, with strides a whole number of elements.
///
/// A view counts strides in elements, so a packed record's field would read as garbage.
fn viewable<T: Element, D: Dimension>(array: &Bound<'_, PyArray<T, D>>) -> bool {
    let size = size_of::<T>().cast_signed();
    array.is_aligned() && array.strides().iter().all(|stride| stride % size == 0)
}

/// Read access tracked by `NumPy` array identity and by address range.
#[derive(Debug)]
pub struct ReadArray<'py, T: Element, D: Dimension> {
    array: PyReadonlyArray<'py, T, D>,
    _memory: BufferBorrow,
}

impl<'py, T: Element, D: Dimension> Deref for ReadArray<'py, T, D> {
    type Target = PyReadonlyArray<'py, T, D>;

    fn deref(&self) -> &Self::Target {
        &self.array
    }
}

/// `array` borrowed for reading, refused while another argument or call writes to it.
pub fn readonly<'py, T: Element, D: Dimension>(
    array: &Bound<'py, PyArray<T, D>>,
) -> PyResult<ReadArray<'py, T, D>> {
    let input = array.try_readonly().map_err(|err| {
        InvalidInputError::new_err(format!(
            "the array is being written to by another argument or call ({err})"
        ))
    })?;
    Ok(ReadArray {
        array: input,
        _memory: BufferBorrow::acquire(array, size_of::<T>(), false)?,
    })
}

/// `obj` as an array, through `numpy.asarray` unless it is one already.
fn untyped<'py>(
    obj: Borrowed<'_, 'py, PyAny>,
    expected: &str,
) -> PyResult<Bound<'py, PyUntypedArray>> {
    if let Ok(array) = obj.cast::<PyUntypedArray>() {
        return Ok(array.to_owned());
    }
    as_array(&obj).map_err(|err| {
        if !is_unreadable(&err, obj.py()) {
            return err;
        }
        let refused =
            InvalidInputError::new_err(format!("expected {expected}, got {}", describe(&obj)));
        refused.set_cause(obj.py(), Some(err));
        refused
    })
}

/// Whether `err` is `NumPy` finding no array in an object, rather than an interrupt or a
/// failure of the object's own conversion, which are not the argument's to answer for.
pub fn is_unreadable(err: &PyErr, py: Python<'_>) -> bool {
    err.is_instance_of::<PyValueError>(py) || err.is_instance_of::<PyTypeError>(py)
}

/// `array` as a `T` array a view can read: itself if it is one, else a copy.
pub fn converted<'py, T: Element, D: Dimension>(
    array: &Bound<'py, PyUntypedArray>,
) -> PyResult<Bound<'py, PyArray<T, D>>> {
    if let Ok(typed) = array.cast::<PyArray<T, D>>()
        && viewable(typed)
    {
        return Ok(typed.clone());
    }
    let _memory = BufferBorrow::acquire(array, array.dtype().itemsize(), false)?;
    let py = array.py();
    let copy = array.call_method1(intern!(py, "astype"), (numpy::dtype::<T>(py),))?;
    Ok(copy.cast_into()?)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct BufferRange {
    start: usize,
    end: usize,
    itemsize: usize,
    stride: usize,
    writable: bool,
}

impl BufferRange {
    const fn conflicts_with(self, other: Self) -> bool {
        let (writer, reader) = if self.writable {
            (self, other)
        } else {
            (other, self)
        };
        if !writer.writable || writer.start >= reader.end || reader.start >= writer.end {
            return false;
        }
        if reader.stride <= reader.itemsize || writer.start <= reader.start {
            return true;
        }
        // A contiguous writer can fit between elements of a one-dimensional reader.
        let offset = (writer.start - reader.start) % reader.stride;
        offset < reader.itemsize || writer.end - writer.start > reader.stride - offset
    }
}

// Independent buffer exports can have different NumPy bases but share the same addresses.
static BORROWED_BUFFERS: Mutex<Vec<BufferRange>> = Mutex::new(Vec::new());

#[derive(Debug)]
struct BufferBorrow(Option<BufferRange>);

impl BufferBorrow {
    fn acquire<'py>(
        array: &impl PyUntypedArrayMethods<'py>,
        itemsize: usize,
        writable: bool,
    ) -> PyResult<Self> {
        let shape = array.shape();
        if shape.contains(&0) || itemsize == 0 {
            return Ok(Self(None));
        }

        let strides = array.strides();
        let mut before = 0_usize;
        let mut after = 0_usize;
        for (&length, &stride) in shape.iter().zip(strides) {
            let span = (length - 1).saturating_mul(stride.unsigned_abs());
            if stride < 0 {
                before = before.saturating_add(span);
            } else {
                after = after.saturating_add(span);
            }
        }
        // SAFETY: The bound NumPy array owns a live PyArrayObject. Only its data address is read.
        #[allow(unsafe_code)]
        let address = unsafe { (*array.as_array_ptr()).fields.data.addr() };
        let range = BufferRange {
            start: address.saturating_sub(before),
            end: address.saturating_add(after).saturating_add(itemsize),
            itemsize,
            stride: match strides {
                [stride] if !writable => stride.unsigned_abs(),
                _ => itemsize,
            },
            writable,
        };
        let mut borrowed = BORROWED_BUFFERS
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if borrowed.iter().any(|&other| range.conflicts_with(other)) {
            drop(borrowed);
            return Err(InvalidInputError::new_err(if writable {
                "an array to write into must share no memory with another argument or call \
                 (already borrowed)"
            } else {
                "the array is being written to by another argument or call (already borrowed)"
            }));
        }
        borrowed.push(range);
        drop(borrowed);
        Ok(Self(Some(range)))
    }
}

impl Drop for BufferBorrow {
    fn drop(&mut self) {
        if let Some(range) = self.0 {
            let mut borrowed = BORROWED_BUFFERS
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            if let Some(index) = borrowed.iter().position(|entry| *entry == range) {
                borrowed.swap_remove(index);
            }
        }
    }
}

/// `values` as indices, refusing a negative one or one past `usize`.
fn non_negative<T>(values: &ArrayView1<'_, T>) -> PyResult<Vec<usize>>
where
    T: Copy + std::fmt::Display + TryInto<usize>,
{
    values
        .iter()
        .map(|&value| {
            value.try_into().map_err(|_| {
                InvalidInputError::new_err(format!(
                    "index entries must be non-negative integers that fit in an index, got \
                     {value}"
                ))
            })
        })
        .collect()
}

/// The error for `obj`, which `NumPy` reads as `array`, not being `expected`.
fn refusal(expected: &str, obj: &Bound<'_, PyAny>, array: &Bound<'_, PyUntypedArray>) -> PyErr {
    let read_as = describe(array);
    let got = if obj.is(array) {
        read_as
    } else {
        format!("{}, which NumPy reads as {read_as}", describe(obj))
    };
    InvalidInputError::new_err(format!("expected {expected}, got {got}"))
}

/// What `value` is, for error messages: an array's dimensions and dtype, otherwise its type.
pub fn describe(value: &Bound<'_, PyAny>) -> String {
    if let Ok(array) = value.cast::<PyUntypedArray>() {
        return format!("a {}-D array of dtype {}", array.ndim(), array.dtype());
    }
    value
        .get_type()
        .name()
        .map_or_else(|_| "an unnamed type".to_owned(), |name| name.to_string())
}

/// `numpy.asarray(value)`, with no dtype forced on it.
pub fn as_array<'py>(value: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyUntypedArray>> {
    static ASARRAY: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
    let py = value.py();
    let asarray = ASARRAY.get_or_try_init(py, || {
        py.import("numpy")?.getattr("asarray").map(Bound::unbind)
    })?;
    Ok(asarray.bind(py).call1((value,))?.cast_into()?)
}

/// `values` as a new 1-D array, which takes ownership of them.
#[cfg(all(feature = "diffsol", feature = "module"))]
pub fn vector(py: Python<'_>, values: Vec<f64>) -> Py<PyArray1<f64>> {
    PyArray1::from_vec(py, values).unbind()
}

/// Column-major `values` as an `(n_rows, n_cols)` F-contiguous array, which takes ownership
/// of them.
pub fn column_major(
    py: Python<'_>,
    values: Vec<f64>,
    (n_rows, n_cols): (usize, usize),
) -> PyResult<Bound<'_, PyArray2<f64>>> {
    let array = Array2::from_shape_vec((n_rows, n_cols).f(), values).map_err(|err| {
        PyRuntimeError::new_err(format!("a ({n_rows}, {n_cols}) result is misshapen: {err}"))
    })?;
    Ok(PyArray2::from_owned_array(py, array))
}

/// `values` in the narrowest unsigned array that holds them, so a pickle stays as small as
/// the list it replaces.
pub fn compact_indices<'py>(py: Python<'py>, values: &[usize]) -> PyResult<Bound<'py, PyAny>> {
    narrowed::<u16>(py, values)
        .or_else(|| narrowed::<u32>(py, values))
        .or_else(|| narrowed::<u64>(py, values))
        .ok_or_else(|| PyRuntimeError::new_err("an index exceeds the uint64 range"))
}

/// `values` as a `T` array, or `None` if one does not fit.
fn narrowed<'py, T: Element + TryFrom<usize>>(
    py: Python<'py>,
    values: &[usize],
) -> Option<Bound<'py, PyAny>> {
    let narrow = values
        .iter()
        .map(|&value| T::try_from(value).ok())
        .collect::<Option<Vec<T>>>()?;
    Some(PyArray1::from_vec(py, narrow).into_any())
}

/// `values` as a new int64 index array, the dtype `SciPy` and IDAKLU take without converting.
pub fn indices<'py>(py: Python<'py>, values: &[usize]) -> PyResult<Bound<'py, PyArray1<i64>>> {
    let values = values
        .iter()
        .map(|&value| i64::try_from(value))
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| PyRuntimeError::new_err("an index exceeds the int64 range"))?;
    Ok(PyArray1::from_vec(py, values))
}

#[cfg(test)]
mod tests {
    use numpy::ndarray::{Array2, ShapeBuilder};

    #[test]
    fn transposed_views_read_columns_in_order() {
        // The same ordering `RealMatrix::columns` relies on, without a Python array.
        let c_order = Array2::from_shape_vec((2, 3), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
            .expect("shape matches");
        let columns: Vec<f64> = c_order.view().reversed_axes().iter().copied().collect();
        assert_eq!(columns, [1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
        assert!(c_order.view().reversed_axes().to_slice().is_none());

        let f_order = Array2::from_shape_vec((2, 3).f(), columns.clone()).expect("shape matches");
        assert_eq!(
            f_order.view().reversed_axes().to_slice(),
            Some(columns.as_slice())
        );
        assert!(f_order.view().to_slice().is_none());
    }
}
