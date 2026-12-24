from __future__ import annotations

import logging
import os
from collections.abc import Callable
from typing import TYPE_CHECKING, Any


def get_log_level_func(value: int) -> Callable[..., None]:
    """
    Return a logger method that logs at level ``value``.

    Parameters
    ----------
    value : int
        The logging level.

    Returns
    -------
    Callable
        A function taking a logger, a message and the other arguments of
        :meth:`logging.Logger.info`.
    """

    def func(
        self: logging.Logger,
        message: object,
        *args: object,
        **kwargs: Any,
    ) -> None:
        # logging's keyword options are forwarded untyped to its private _log
        if self.isEnabledFor(value):
            # Skip this wrapper's frame so records point at the caller
            kwargs["stacklevel"] = kwargs.get("stacklevel", 1) + 1
            self._log(value, message, args, **kwargs)

    return func


# Additional levels inspired by verboselogs
new_levels: dict[str, int] = {"SPAM": 5, "VERBOSE": 15, "NOTICE": 25, "SUCCESS": 35}


def _add_levels() -> None:
    """Give every :class:`logging.Logger` a method for each of ``new_levels``."""
    for level, value in new_levels.items():
        logging.addLevelName(value, level)
        setattr(logging.Logger, level.lower(), get_log_level_func(value))


_add_levels()

if TYPE_CHECKING:

    class PyBaMMLogger(logging.Logger):
        """A logger with the methods that ``_add_levels`` gives every logger."""

        spam = logging.Logger.info
        verbose = logging.Logger.info
        notice = logging.Logger.info
        success = logging.Logger.info

    # The type checker cannot see _add_levels, so getLogger is declared here
    _get_logger: Callable[[str], PyBaMMLogger]
else:

    def _get_logger(name: str) -> logging.Logger:
        # Looked up per call, as before, so a patched logging.getLogger applies
        return logging.getLogger(name)


FORMAT = (
    "%(asctime)s.%(msecs)03d - [%(levelname)s] %(module)s.%(funcName)s(%(lineno)d): "
    "%(message)s"
)
LOG_FORMATTER = logging.Formatter(datefmt="%Y-%m-%d %H:%M:%S", fmt=FORMAT)


def set_logging_level(level: int | str) -> None:
    """
    Set the logging level for PyBaMM

    Parameters
    ----------

    level: str or int
        The logging level to set. Should be one of 'DEBUG', 'INFO', 'WARNING',
        'ERROR', 'CRITICAL'

    """
    logger.setLevel(level)


def _get_new_logger(
    name: str, filename: str | os.PathLike[str] | None = None
) -> PyBaMMLogger:
    new_logger = _get_logger(name)
    handler: logging.Handler
    if filename is None:
        handler = logging.StreamHandler()
    else:
        handler = logging.FileHandler(filename)
    handler.setFormatter(LOG_FORMATTER)
    new_logger.addHandler(handler)
    return new_logger


# Only the function for getting a new logger with filename not None is exposed
def get_new_logger(name: str, filename: str | os.PathLike[str]) -> PyBaMMLogger:
    """
    Get the logger called ``name``, with a handler that writes to ``filename``.

    Parameters
    ----------
    name : str
        The name of the logger.
    filename : str or os.PathLike
        The file to write the log to.

    Returns
    -------
    logging.Logger
        The logger, with PyBaMM's extra levels such as ``verbose``.

    Raises
    ------
    ValueError
        If ``filename`` is None.
    """
    if filename is None:
        raise ValueError("filename must be specified")
    return _get_new_logger(name, filename)


# Create a custom logger
logger: PyBaMMLogger = _get_new_logger(__name__)
set_logging_level("WARNING")
