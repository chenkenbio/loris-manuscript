"""
Incremental buffered HDF5 writing for model evaluation.

``IncrementalHdf5Writer`` was migrated verbatim from the predecessor project's
``_io`` module; it has no third-party coupling beyond
``os``/``logging``/``h5py``/``numpy``. Two latent-bug fixes vs. the original:
(1) ``os.urandom(size=6)`` -> ``os.urandom(6)`` in ``_init_h5``; and (2)
``_none_keys`` is now initialized for the eager (``key_shapes``-provided) path,
not only the lazy path -- the original crashed in ``append()`` otherwise.
"""

import os
import logging
from collections.abc import Mapping
from typing import Any, Optional

import h5py
import numpy as np

logger = logging.getLogger(__name__)


class IncrementalHdf5Writer:
    """
    Incremental buffered writing of batched arrays to an HDF5 file.

    Parameters
    ----------
    filename : str
        Output HDF5 file path.
    n_samples : int, optional
        Total number of samples expected. ``None`` for resizable mode.
    key_shapes : Mapping[str, tuple[int, ...]], optional
        Mapping from dataset key to per-sample shape (excluding batch dimension).
        If ``None``, keys and shapes are inferred from the first ``append()`` call.
    buffer_size : int
        Number of samples to buffer before flushing to disk.
    dtypes : str or Mapping[str, str], optional
        Storage dtype for all keys, or per-key dtype mapping.
        If ``None``, inferred from the first batch.
    attrs : Mapping[str, Any], optional
        Extra HDF5 root attributes to store.

    Examples
    --------
    >>> # Explicit schema
    >>> writer = IncrementalHdf5Writer(
    ...     filename="results.h5",
    ...     n_samples=10000,
    ...     key_shapes={"predictions": (4, 1000), "targets": (4, 1000)},
    ...     buffer_size=256,
    ... )
    >>> for batch in evaluation_loop:
    ...     writer.append({"predictions": batch["pred"], "targets": batch["target"]})
    >>> writer.close()

    >>> # Fully lazy: keys, shapes, and dtypes inferred from first append
    >>> with IncrementalHdf5Writer(filename="results.h5") as writer:
    ...     for batch in evaluation_loop:
    ...         writer.append({"predictions": batch["pred"], "targets": batch["target"]})
    """

    def __init__(
        self,
        filename: str,
        n_samples: Optional[int] = None,
        key_shapes: Optional[Mapping[str, tuple[int, ...]]] = None,
        buffer_size: int = 256,
        dtypes: Optional[str | Mapping[str, Any]] = None,
        attrs: Optional[Mapping[str, Any]] = None,
    ):
        self._filename = filename
        self.n_samples = int(n_samples) if n_samples is not None else None
        self.buffer_size = int(buffer_size)

        if self.n_samples is not None and self.n_samples <= 0:
            raise ValueError(f"`n_samples` must be > 0 or None, got {self.n_samples}.")
        if self.buffer_size <= 0:
            raise ValueError(f"`buffer_size` must be > 0, got {self.buffer_size}.")

        self.attrs = dict(attrs) if attrs is not None else {}

        # Keys whose value is None (populated during lazy schema inference).
        # Initialized here for BOTH paths so append() can reference it even when
        # the schema is provided eagerly (the original only set it on the lazy
        # path, which crashed the eager path in append()).
        self._none_keys: set = set()

        # Track whether schema (keys + shapes) is known
        self._schema_inferred = key_shapes is not None

        if key_shapes is not None:
            # Eager path: schema known upfront (original behavior)
            self.key_shapes: dict[str, tuple[int, ...]] = {
                str(k): tuple(v) for k, v in key_shapes.items()
            }
            if not self.key_shapes:
                raise ValueError("`key_shapes` must contain at least one key.")
            self._keys = list(self.key_shapes.keys())
            self._buffers: dict[str, list[np.ndarray]] = {k: [] for k in self.key_shapes}
            self._setup_dtypes(dtypes)
        else:
            # Lazy path: defer everything until first append()
            self.key_shapes = {}
            self._keys: list[str] = []
            self._buffers = {}
            self._deferred_dtypes = dtypes
            self.dtypes: dict[str, Optional[np.dtype]] = {}
            self._dtypes_inferred = False

        self._buffer_count = 0
        self._write_idx = 0
        self._closed = False
        self._h5: Optional[h5py.File] = None

        # Initialize HDF5 file only if both schema and dtypes are known
        if self._schema_inferred and self._dtypes_inferred:
            self._init_h5()

    def _setup_dtypes(self, dtypes: Optional[str | Mapping[str, Any]]) -> None:
        """
        Configure per-key dtypes from user input.

        Must be called after ``self.key_shapes`` is populated.

        Parameters
        ----------
        dtypes : str, Mapping, or None
            ``None`` means infer from first batch; a string applies to all
            keys; a mapping gives per-key dtypes.
        """
        if dtypes is None:
            self.dtypes = {k: None for k in self.key_shapes}
            self._dtypes_inferred = False
        elif isinstance(dtypes, str):
            self.dtypes = {k: np.dtype(dtypes) for k in self.key_shapes}
            self._dtypes_inferred = True
        else:
            self.dtypes = {str(k): np.dtype(v) for k, v in dtypes.items()}
            missing = sorted(set(self.key_shapes) - set(self.dtypes))
            extra = sorted(set(self.dtypes) - set(self.key_shapes))
            if missing or extra:
                raise ValueError(
                    "`dtypes` keys must match `key_shapes` keys. "
                    f"Missing={missing}, extra={extra}."
                )
            self._dtypes_inferred = True

    def _infer_schema(self, data: Mapping[str, np.ndarray]) -> None:
        """
        Infer ``key_shapes`` from the first batch of data.

        Called once when ``key_shapes`` was not provided at init time.
        Strips the batch (first) dimension from each array to determine
        the per-sample shape.

        Parameters
        ----------
        data : Mapping[str, np.ndarray]
            The first batch passed to ``append()``.
        """
        if not data:
            raise ValueError(
                "Cannot infer schema from empty data. "
                "Provide `key_shapes` at init or pass non-empty data to `append()`."
            )

        key_shapes: dict[str, tuple[int, ...]] = {}
        for k, v in data.items():
            if v is None:
                self._none_keys.add(k)
                continue
                raise ValueError(
                    f"Cannot infer shape for key '{k}': value is None. "
                    "Provide `key_shapes` explicitly when using None values."
                )
            arr = np.asarray(v)
            if arr.ndim == 0:
                raise ValueError(
                    f"Cannot infer per-sample shape for key '{k}': "
                    "array is 0-dimensional. "
                    "Provide `key_shapes` explicitly for scalar datasets."
                )
            key_shapes[str(k)] = arr.shape[1:]

        self.key_shapes = key_shapes
        self._keys = list(self.key_shapes.keys())
        self._buffers = {k: [] for k in self.key_shapes}
        self._schema_inferred = True

        # Now that keys are known, resolve deferred dtypes
        self._setup_dtypes(self._deferred_dtypes)

        # If dtypes were fully resolved (e.g. dtypes="float32"), init HDF5 now
        if self._dtypes_inferred:
            self._init_h5()

    def _init_h5(self):
        """Initialize HDF5 file with datasets."""
        try:
            self._h5 = h5py.File(self._filename, "w")
        except BlockingIOError:
            tmp_filename = self._filename + os.urandom(6).hex()
            self._h5 = h5py.File(tmp_filename, "w")

        try:
            for key, per_sample_shape in self.key_shapes.items():
                chunk_shape = (self.buffer_size,) + per_sample_shape
                if self.n_samples is None:
                    # Resizable dataset: start with shape 0, allow unlimited growth
                    self._h5.create_dataset(
                        key,
                        shape=(0,) + per_sample_shape,
                        maxshape=(None,) + per_sample_shape,
                        dtype=self.dtypes[key],
                        chunks=chunk_shape,
                        compression="lzf",
                    )
                else:
                    # Fixed-size dataset
                    full_shape = (self.n_samples,) + per_sample_shape
                    chunk_shape = (min(self.buffer_size, self.n_samples),) + per_sample_shape
                    self._h5.create_dataset(
                        key,
                        shape=full_shape,
                        dtype=self.dtypes[key],
                        chunks=chunk_shape,
                        compression="lzf",
                    )

            # Store metadata
            self._h5.attrs["n_samples"] = self.n_samples if self.n_samples is not None else -1
            self._h5.attrs["keys"] = sorted(self.key_shapes)
            for key, per_sample_shape in self.key_shapes.items():
                self._h5.attrs[f"{key}.shape"] = per_sample_shape
                self._h5.attrs[f"{key}.dtype"] = str(self.dtypes[key])
            for k, v in self.attrs.items():
                self._h5.attrs[str(k)] = v
        except Exception:
            self._h5.close()
            self._closed = True
            raise

    @property
    def filename(self) -> str:
        """Return the output filename."""
        return self._filename

    @property
    def n_written(self) -> int:
        """Return the number of samples written to disk."""
        return self._write_idx

    @property
    def keys(self) -> list[str]:
        """Return the dataset keys. Empty list if schema has not been inferred yet."""
        return self._keys

    @property
    def n_buffered(self) -> int:
        """Return the number of samples currently in buffer."""
        return self._buffer_count

    def append(self, data: Mapping[str, np.ndarray]) -> None:
        """
        Append a new batch for all keys.

        Parameters
        ----------
        data : Mapping[str, np.ndarray]
            Mapping from key to array of shape (batch_size, *key_shapes[key]).
        """
        if self._closed:
            raise RuntimeError("Cannot append to closed IncrementalHdf5Writer.")

        # Lazy schema inference on first append
        if not self._schema_inferred:
            self._infer_schema(data)

        missing = sorted(set(self.key_shapes) - set(data))
        extra = sorted(set(data) - set(self.key_shapes) - self._none_keys)
        if missing or extra:
            raise ValueError(
                f"`data` keys must match initialized keys. Missing={missing}, extra={extra}."
            )

        # Infer dtypes from first batch if not specified
        if not self._dtypes_inferred:
            for k in self.key_shapes:
                if data[k] is None:
                    continue
                arr = np.asarray(data[k])
                dtype = arr.dtype
                # Convert Unicode strings to fixed-length byte strings for HDF5
                if dtype.kind == "U":
                    # Use itemsize // 4 because Unicode uses 4 bytes per char
                    max_len = dtype.itemsize // 4
                    dtype = np.dtype(f"S{max_len}")
                self.dtypes[k] = dtype
            self._dtypes_inferred = True
            self._init_h5()

        arrays = {}
        for k in self.key_shapes:
            if data[k] is None:
                assert k in self._none_keys, f"Key '{k}' was not expected to be None."
                continue
            else:
                assert k not in self._none_keys, f"Key '{k}' was expected to be None but got data."
            arr = np.asarray(data[k])
            target_dtype = self.dtypes[k]
            # Auto-convert Unicode strings to bytes for fixed-length string dtypes
            if target_dtype.kind == "S" and arr.dtype.kind == "U":
                arr = arr.astype(target_dtype)
            # Auto-convert to target dtype if different
            elif arr.dtype != target_dtype:
                arr = arr.astype(target_dtype)
            arrays[k] = arr

        batch_size = int(next(iter(arrays.values())).shape[0])
        if batch_size == 0:
            return

        for key, arr in arrays.items():
            expected_shape = (batch_size,) + self.key_shapes[key]
            if arr.shape != expected_shape:
                raise ValueError(
                    f"`{key}` must have shape {expected_shape}, got {arr.shape}."
                )

        # Check overflow only when n_samples is specified
        if self.n_samples is not None:
            n_remaining = self.n_samples - (self._write_idx + self._buffer_count)
            if n_remaining <= 0:
                logger.warning(
                    f"Reached n_samples={self.n_samples}; discarding incoming batch of "
                    f"{batch_size} sample(s)."
                )
                return

            if batch_size > n_remaining:
                logger.warning(
                    f"Appending {batch_size} sample(s) would exceed n_samples={self.n_samples}; "
                    f"only keeping the first {n_remaining} sample(s)."
                )
                arrays = {k: v[:n_remaining] for k, v in arrays.items()}
                batch_size = n_remaining

        # Add to buffer
        for key, arr in arrays.items():
            self._buffers[key].append(arr)
        self._buffer_count += batch_size

        # Flush if buffer is full
        if self._buffer_count >= self.buffer_size:
            self._flush()

    def _flush(self):
        """Flush buffer to HDF5 file."""
        if self._buffer_count == 0 or self._h5 is None:
            return

        buffered = {k: np.concatenate(v, axis=0) for k, v in self._buffers.items()}

        # Write to HDF5
        n_batch = int(next(iter(buffered.values())).shape[0])

        if self.n_samples is None:
            # Resizable mode: extend datasets and write all data
            end_idx = self._write_idx + n_batch
            for key, arr in buffered.items():
                self._h5[key].resize(end_idx, axis=0)
                self._h5[key][self._write_idx:end_idx] = arr
            self._write_idx = end_idx
        else:
            # Fixed-size mode: respect n_samples limit
            end_idx = min(self._write_idx + n_batch, self.n_samples)
            n_to_write = end_idx - self._write_idx

            if n_to_write > 0:
                for key, arr in buffered.items():
                    self._h5[key][self._write_idx:end_idx] = arr[:n_to_write]
                self._write_idx = end_idx

            if n_to_write < n_batch:
                logger.warning(
                    f"Exceeded n_samples={self.n_samples}, "
                    f"discarding {n_batch - n_to_write} samples."
                )

        # Clear buffer
        for v in self._buffers.values():
            v.clear()
        self._buffer_count = 0

    def close(self):
        """Flush remaining buffer and close HDF5 file."""
        if self._closed:
            return

        self._closed = True

        # Handle case where no data was ever appended (schema/dtypes not resolved)
        if self._h5 is None:
            logger.warning(
                f"No data was written to {self._filename}. "
                "File was not created because schema/dtypes were not resolved "
                "(no data was appended)."
            )
            return

        self._flush()

        self._h5.attrs["n_written"] = self._write_idx
        # Update n_samples to actual count if it was None
        if self.n_samples is None:
            self._h5.attrs["n_samples"] = self._write_idx

        self._h5.close()
        logger.info(f"Saved {self._write_idx} samples to {self._filename}")

    def __enter__(self) -> "IncrementalHdf5Writer":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False

    def __repr__(self) -> str:
        if self._closed:
            status = "closed"
        elif self._schema_inferred:
            status = "open"
        else:
            status = "pending"
        n_samples_str = str(self.n_samples) if self.n_samples is not None else "?"
        return (
            f"IncrementalHdf5Writer(filename={self._filename!r}, "
            f"n_written={self._write_idx}/{n_samples_str}, "
            f"buffered={self._buffer_count}, status={status})"
        )

    def __getitem__(self, key):
        if self._h5 is None:
            raise ValueError("HDF5 file is not open.")
        return self._h5[key]
