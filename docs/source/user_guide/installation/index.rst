Installation
============

PyBaMM runs on Linux, macOS and Windows, with Python 3.11 to 3.15. Most people need one
line, run in a :ref:`virtual environment <user-install-label>`:

.. tab-set::

   .. tab-item:: uv
      :sync: uv

      .. code:: bash

         uv pip install "pybamm[plot,cite]"

   .. tab-item:: pip
      :sync: pip

      .. code:: bash

         pip install "pybamm[plot,cite]"

   .. tab-item:: conda
      :sync: conda

      .. code:: bash

         conda install -c conda-forge pybamm

The ``plot`` and ``cite`` extras add plotting and formatted citations;
:ref:`optional dependencies <install.optional_dependencies>` lists every extra. To try
PyBaMM without installing it, run the :doc:`tutorials </source/user_guide/index>` in
Google Colab.

.. _user-install-label:

Virtual environment
-------------------

Install PyBaMM in a virtual environment, so it leaves your system's Python alone. To create
one in the current directory:

.. tab-set::

   .. tab-item:: uv
      :sync: uv

      .. code:: bash

         uv venv

      If no suitable Python is installed, ``uv`` downloads one.

   .. tab-item:: pip
      :sync: pip

      .. code:: bash

         python -m venv .venv

      This needs Python 3.11 or later. Install it from
      `python.org <https://www.python.org/downloads/>`__ if you don't have it; on Windows,
      tick "Add python.exe to PATH" in the installer.

Then activate it:

.. tab-set::

   .. tab-item:: GNU/Linux and macOS
      :sync: unix

      .. code:: bash

         source .venv/bin/activate

   .. tab-item:: Windows
      :sync: windows

      .. code:: bat

         .venv\Scripts\activate

Run ``deactivate`` to leave it.

Install PyBaMM
--------------

PyBaMM publishes platform-specific wheels for macOS (arm64, x86_64), Linux
(``manylinux`` x86_64 and aarch64), and Windows (AMD64). One wheel per platform
covers Python 3.11 to 3.15, because the bundled Rust compute core is built
against CPython's stable ABI. On any other platform ``pip`` falls back to the
source distribution, which compiles that core and therefore needs a Rust
toolchain — see :doc:`install-from-source`.

.. tab-set::

   .. tab-item:: uv
      :sync: uv

      PyBaMM can be installed via `uv <https://docs.astral.sh/uv/>`__ from `PyPI <https://pypi.org/project/pybamm>`__.

      .. code:: bash

         uv pip install pybamm

   .. tab-item:: pip
      :sync: pip

      PyBaMM can be installed via pip from `PyPI <https://pypi.org/project/pybamm>`__.

      .. code:: bash

         pip install pybamm

   .. tab-item:: conda
      :sync: conda

      PyBaMM is available as a ``conda`` package through the conda-forge channel.

      .. warning::

            PyBaMM versions between 24.11.2 and 25.6 (not including these boundary versions) are not available on conda-forge.

      The ``pybamm-base`` package installs PyBaMM with its :ref:`required dependencies <install-required-dependencies>` only:

      .. code:: bash

         conda install -c conda-forge pybamm-base

      The ``pybamm`` package includes common :ref:`optional dependencies <install.optional_dependencies>`:

      .. code:: bash

         conda install -c conda-forge pybamm

      To optionally install jax, see :ref:`optional-jaxsolver`.

PyBaMM's :ref:`required dependencies <install-required-dependencies>`
(such as ``numpy``, ``scipy`` and ``pybammsolvers``) will be installed automatically when you
install ``pybamm`` using ``pip`` or ``pybamm-base`` using ``conda``.

.. _optional-jaxsolver:

JAX solver
----------

Install the ``jax`` extra to use the JAX solver.

.. tab-set::

   .. tab-item:: uv
      :sync: uv

      .. code:: bash

         uv pip install "pybamm[jax]"

   .. tab-item:: pip
      :sync: pip

      .. code:: bash

         pip install "pybamm[jax]"

   .. tab-item:: conda
      :sync: conda

      .. code:: bash

         conda install -c conda-forge "jax>=0.7.0,<0.12.0"

.. _install-model-zoo:

Model zoo
---------

Community- and partner-contributed models are distributed separately, as the
``pybamm-model-zoo`` package, which installs ``pybamm`` too. See the
:ref:`model zoo <model_zoo>` for the models it provides.

.. tab-set::

   .. tab-item:: uv
      :sync: uv

      .. code:: bash

         uv pip install pybamm-model-zoo

   .. tab-item:: pip
      :sync: pip

      .. code:: bash

         pip install pybamm-model-zoo

The model zoo is not available on conda-forge; in a conda environment, install it
with ``pip``.

Uninstall PyBaMM
----------------

PyBaMM can be uninstalled by running

.. tab-set::

   .. tab-item:: uv
      :sync: uv

      .. code:: bash

         uv pip uninstall pybamm

   .. tab-item:: pip
      :sync: pip

      .. code:: bash

         pip uninstall pybamm

   .. tab-item:: conda
      :sync: conda

      .. code:: bash

         conda remove pybamm

in your virtual environment.

Dependencies
------------

These tables are generated from PyBaMM's package metadata.

.. _install-required-dependencies:

Required dependencies
~~~~~~~~~~~~~~~~~~~~~

These install with PyBaMM.

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Package
     - Versions
{% for package in required_packages %}
   * - `{{ package.name }} <https://pypi.org/project/{{ package.name }}/>`__
     - {% if package.versions %}``{{ package.versions }}``{% else %}Any{% endif %}
{% endfor %}

.. _install.optional_dependencies:

Optional dependencies
~~~~~~~~~~~~~~~~~~~~~

Each extra installs the packages for one feature, for example
``pip install "pybamm[plot,cite]"``. Calling a function whose optional dependency is
missing raises an ``ImportError``.

.. list-table::
   :header-rows: 1
   :widths: 18 42 40

   * - Extra
     - Adds
     - Packages
{% for extra in extras %}
   * - ``{{ extra.name }}``
     - {{ extra.about }}
     - {% if extra.name == "all" %}The packages of those extras{% else %}{% for package in extra.packages %}`{{ package.name }} <https://pypi.org/project/{{ package.name }}/>`__{% if package.versions %} ``{{ package.versions }}``{% endif %}{% if package.condition %} (where ``{{ package.condition }}``){% endif %}{{ ", " if not loop.last }}{% endfor %}{% endif %}
{% endfor %}

The tools for developing PyBaMM and building these docs are dependency groups, installed
from a clone of the repository: see :doc:`install-from-source`.

Installing from source
----------------------

To install a development version, or to change PyBaMM itself:

.. toctree::
   :maxdepth: 1

   windows-wsl
   install-from-source
   install-from-docker
