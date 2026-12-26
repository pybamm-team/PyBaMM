.. _install-from-source:

Install from source (GNU Linux and macOS)
=========================================


.. contents::

This page describes the build and installation of PyBaMM from the source code, available on GitHub. Note that this is **not the recommended approach for most users** and should be reserved to people wanting to participate in the development of PyBaMM, or people who really need to use bleeding-edge feature(s) not yet available in the latest released version. If you do not fall in the two previous categories, you would be better off installing PyBaMM using pip or conda.

Lastly, familiarity with the Python ecosystem is recommended (pip or uv, virtualenvs).
Here is a gentle introduction/refresher: `Python Virtual Environments: A Primer <https://realpython.com/python-virtual-environments-a-primer/>`_.


Prerequisites
---------------

The following instructions are valid for both GNU/Linux distributions and MacOS.
If you are running Windows, consider using the `Windows Subsystem for Linux (WSL) <https://learn.microsoft.com/en-us/windows/wsl/install-win10>`_.

To obtain the PyBaMM source code, clone the GitHub repository

.. code:: bash

	  git clone --recurse-submodules https://github.com/pybamm-team/PyBaMM.git

or download the source archive on the repository's homepage. The
``--recurse-submodules`` flag fetches the SUNDIALS and SuiteSparse sources used
to build the in-repo IDAKLU solver (``pybammsolvers``); if you already cloned
without it, run ``git submodule update --init``.

To install PyBaMM, you will need:

- Python 3 (PyBaMM supports versions 3.11 — 3.15)
- The Python headers file for your current Python version.
- A BLAS library (for instance `openblas <https://www.openblas.net/>`_).
- A C compiler (ex: ``gcc``).
- A Fortran compiler (ex: ``gfortran``).
- A Rust toolchain (``cargo`` 1.89 or newer), for the Rust compute core — install via `rustup <https://rustup.rs>`__.
- ``graphviz`` (optional), if you wish to build the documentation locally.
- ``pandoc`` (optional) to convert the example Jupyter notebooks when building the documentation.

.. note::

   PyBaMM's wheels on PyPI bundle a prebuilt Rust extension, so ``pip install pybamm``
   needs no Rust toolchain. Building from source or from the source distribution
   compiles it, which requires ``cargo`` 1.89 or newer, the minimum Rust version the
   crates declare. To force a prebuilt wheel, use
   ``pip install --only-binary pybamm pybamm``.

You can install the above with

.. tab-set::

   .. tab-item:: Ubuntu/Debian
      :sync: linux

      .. code:: bash

         sudo apt install python3.X python3.X-dev libopenblas-dev gcc gfortran graphviz cmake make pandoc
         curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh

      Where ``X`` is the version sub-number. Rust comes from rustup because the
      distribution's ``cargo`` package may be older than 1.89.

   .. tab-item:: MacOS
      :sync: macos

      .. code:: bash

         brew install python openblas gcc gfortran graphviz libomp cmake pandoc rust

.. note::

    If you are using some other linux distribution you can install the equivalent packages for ``python3, cmake, gcc, gfortran, openblas, pandoc``, and Rust through `rustup <https://rustup.rs>`__.

    On Windows, you can install ``graphviz`` using the `Chocolatey <https://chocolatey.org/>`_ package manager, or follow the instructions on the `graphviz website <https://graphviz.org/download/>`_.

Finally, we recommend using `Nox <https://nox.thea.codes/en/stable/>`_ for running tests.
You can install it with

.. tab-set::

   .. tab-item:: uv
      :sync: uv

      .. code:: bash

         uv tool install nox

   .. tab-item:: pip
      :sync: pip

      .. code:: bash

         python3.X -m pip install --user nox

Note that running ``nox`` will create new virtual environments for you to use, so you do not need to create one yourself.

Depending on your operating system, you may or may not have ``pip`` installed along Python.
If ``pip`` is not found, you probably want to install the ``python3-pip`` package.


.. _pybamm-install:

Installing PyBaMM
-----------------

You should now have everything ready to build and install PyBaMM successfully.

.. note::

   ``uv sync`` and ``nox`` build the in-repo IDAKLU solver (``pybammsolvers``)
   from source. The first such build compiles the vendored SUNDIALS and
   SuiteSparse into ``packages/pybammsolvers/.idaklu`` automatically — this
   takes a few minutes the first time, then is cached. You only need the
   submodules present (fetched by ``--recurse-submodules`` above, or
   ``git submodule update --init``) and ``make``, ``cmake``, and a C/Fortran
   compiler installed.

   To use a system SUNDIALS/SuiteSparse instead of the vendored build, set
   ``SUNDIALS_ROOT`` and ``SuiteSparse_ROOT``. The manual ``pip`` install below
   and the released ``pip install pybamm`` both pull a prebuilt
   ``pybammsolvers`` wheel from PyPI, so they skip this build entirely.

   Every install from this checkout, the manual ``pip`` install included, also
   compiles PyBaMM's Rust extension, so it needs ``cargo`` 1.89 or newer.

Using ``uv`` (recommended)
~~~~~~~~~~~~~~~~~~~~~~~~~~

`uv <https://docs.astral.sh/uv/>`_ is a fast Python package manager that supports lockfile-based installs.
PyBaMM includes a ``uv.lock`` file to ensure reproducible environments.

.. code:: bash

	# in the PyBaMM/ directory
	uv sync --extra all --group dev --group docs

This creates a virtual environment ``.venv/`` inside the ``PyBaMM/`` directory with
PyBaMM installed in editable mode, all optional dependencies, and development tools.

You can now activate the environment with

.. tab-set::

   .. tab-item:: GNU/Linux and MacOS (bash)
      :sync: unix

      .. code:: bash

         source .venv/bin/activate

   .. tab-item:: Windows
      :sync: windows

      .. code:: bat

         .venv\Scripts\activate.bat

and run the tests to check your installation.

Using ``Nox``
~~~~~~~~~~~~~

.. code:: bash

	# in the PyBaMM/ directory
	nox -s dev

.. note::
	It is recommended to use ``--verbose`` or ``-v`` to see outputs of all commands run.

This creates a virtual environment ``venv/`` inside the ``PyBaMM/`` directory.
It comes ready with PyBaMM and some useful development tools like `pre-commit <https://pre-commit.com/>`_ and `ruff <https://beta.ruff.rs/docs/>`_.

You can now activate the environment with

.. tab-set::

   .. tab-item:: GNU/Linux and MacOS (bash)
      :sync: unix

      .. code:: bash

         source venv/bin/activate

   .. tab-item:: Windows
      :sync: windows

      .. code:: bat

         venv\Scripts\activate.bat

and run the tests to check your installation.

Manual install (pip)
~~~~~~~~~~~~~~~~~~~~

The ``pybamm`` package lives at ``packages/pybamm`` within the repository. From
the ``PyBaMM/`` directory, you can install it using

.. code:: bash

	  pip install ./packages/pybamm

If you intend to contribute to the development of PyBaMM, it is convenient to
install in "editable mode", along with all the optional dependencies and useful
tools for development and documentation. The ``dev`` and ``docs`` dependency
groups live in the package's ``pyproject.toml``, so reference them by path:

.. code:: bash

	  pip install -e ./packages/pybamm[all] --group packages/pybamm/pyproject.toml:dev --group packages/pybamm/pyproject.toml:docs

If you are using ``zsh`` or ``tcsh``, you would need to quote the extras to avoid pattern matching:

.. code:: bash

	  pip install -e './packages/pybamm[all]' --group packages/pybamm/pyproject.toml:dev --group packages/pybamm/pyproject.toml:docs

Before you start contributing to PyBaMM, please read the `contributing
guidelines <https://github.com/pybamm-team/PyBaMM/blob/main/CONTRIBUTING.md>`__.

Running the tests
-----------------

Using Nox (recommended)
~~~~~~~~~~~~~~~~~~~~~~~

You can use ``Nox`` to run the unit tests and example notebooks in isolated virtual environments.

The default command

.. code:: bash

	nox

will run pre-commit, install ``Linux`` and ``macOS`` dependencies, and run the unit tests.
This can take several minutes.

To just run the unit tests, use

.. code:: bash

	nox -s unit

Similarly, to run the integration tests, use

.. code:: bash

	nox -s integration

Finally, to run the unit and the integration suites sequentially, use

.. code:: bash

	nox -s tests

Using pytest
~~~~~~~~~~~~~~~~~~~~~~

You can run unit tests for PyBaMM using

.. code:: bash

	  # in the PyBaMM/ directory
	  pytest -m unit


The above uses pytest (in your current
Python environment) to run the unit tests. This can take a few minutes.

You can also use pytest to run the doctests:

.. code:: bash

	  pytest --doctest-plus src

Refer to the `testing <https://docs.pybamm.org/en/stable/source/user_guide/contributing.html#testing>`_ docs to find out more ways to test PyBaMM using pytest.

How to build the PyBaMM documentation
-------------------------------------

The documentation is built using

.. code:: bash

	  nox -s docs

This will build the documentation and serve it locally (thanks to `sphinx-autobuild <https://github.com/GaretJax/sphinx-autobuild>`_) for preview.
The preview will be updated automatically following changes.

Doctests, examples, and coverage
--------------------------------

``Nox`` can also be used to run doctests, run examples, and generate a coverage report using:

- ``nox -s examples``: Run the Jupyter notebooks in ``docs/source/examples/notebooks/``.
- ``nox -s examples -- <path-to-notebook-1.ipynb> <path-to_notebook-2.ipynb>``: Run specific Jupyter notebooks.
- ``nox -s examples-smoke``: Run three getting-started notebooks as a quick check of simulations, parameters and experiments.
- ``nox -s scripts``: Run the example scripts in ``examples/scripts/``.
- ``nox -s doctests``: Run doctests.
- ``nox -s coverage``: Measure current test coverage and generate a coverage report.
- ``nox -s quick``: Run integration tests, unit tests, and doctests sequentially.

Extra tips while using ``Nox``
------------------------------

Here are some additional useful commands you can run with ``Nox``:

- ``--verbose or -v``: Enables verbose mode, providing more detailed output during the execution of Nox sessions.
- ``--list or -l``: Lists all available Nox sessions and their descriptions.
- ``--stop-on-first-error``: Stops the execution of Nox sessions immediately after the first error or failure occurs.
- ``--envdir <path>``: Specifies the directory where Nox creates and manages the virtual environments used by the sessions. In this case, the directory is set to ``<path>``.
- ``--install-only``: Skips the test execution and only performs the installation step defined in the Nox sessions.
- ``--nocolor``: Disables the color output in the console during the execution of Nox sessions.
- ``--report output.json``: Generates a JSON report of the Nox session execution and saves it to the specified file, in this case, "output.json".
- ``nox -s docs --non-interactive``: Builds the documentation without serving it locally (using ``sphinx-build`` instead of ``sphinx-autobuild``).

Troubleshooting
---------------

**Problem:** I have made edits to source files in PyBaMM, but these are
not being used when I run my Python script.

**Solution:** Make sure you have installed PyBaMM in editable mode.
If using ``uv``, run ``uv sync --extra all --group dev`` (editable by default). If using ``pip``,
use the ``-e`` flag: ``pip install -e ./packages/pybamm``. This sets the installed location
of the source files to your current directory.
