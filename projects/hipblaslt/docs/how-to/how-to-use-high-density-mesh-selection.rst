.. meta::
   :description: How to use High-Density Mesh (HDM) solution selection with hipBLASLt
   :keywords: hipBLASLt, ROCm, library, API, GEMM, high-density mesh, HDM, kernel selection, tuning

.. _high-density-mesh-selection:

*****************************************************************
Using High-Density Mesh (HDM) solution selection with hipBLASLt
*****************************************************************

hipBLASLt can select GEMM kernels from a High-Density Mesh (HDM) library, which
is a dense, precomputed lookup table that maps problem sizes (M, N, batch count,
K) to the best-performing kernel found by exhaustive benchmarking.

Unlike prediction-based selections, which use a model to estimate the best
kernel, HDM selection returns the actual benchmark winner for a close problem size
in the table.

.. note::

   HDM kernel selection is also faster than prediction-based selection and generally
   results in superior performance for the GEMM types it covers.

Enabling HDM selection
======================

HDM selection is enabled by default. hipBLASLt checks whether an HDM library
exists for the current GEMM type. If one exists, HDM is tried only after the
Equality and Range libraries, and ahead of the other selection libraries. If HDM
gives no kernel, selection falls through to the next available library (for
example, Origami prediction or the free-size fallback). When more than one
algorithm is requested, HDM supplies at most one kernel, after any Equality or
Range kernels, and the next library fills the rest of the list.

To disable HDM selection, set the ``TENSILE_USE_MESHBASED`` environment variable
to ``0``. New kernel searches then behave as if no HDM library existed:

.. code-block:: bash

   export TENSILE_USE_MESHBASED=0

This does not invalidate saved tuning results. A kernel that tuning already
recorded, including an HDM kernel, is still replayed by its solution index.

Restricting where HDM is active
===============================

By default an HDM library answers every problem of its GEMM type, using the
nearest mesh point, and falls back to the next library only when no mesh kernel
is valid for the problem. The optional ``MeshRegions`` key in the HDM logic file
(``LibraryType: MeshBased``) limits the sizes the mesh answers:

.. code-block:: yaml

   LibraryType: MeshBased
   MeshRegions:
     - {M: [1, 4096], N: [1, 4096], K: [1, 8192], Batch: [1, 1]}
     - {M: [8192, -1], N: [1, 256]}

Each entry is a box with inclusive ``[min, max]`` bounds for any of ``M``,
``N``, ``K``, and ``Batch``. A dimension that is left out, or a bound of ``-1``,
is unbounded. A problem inside any box uses the mesh; a problem outside every box
skips it and falls through to the next library. Leave the key out to make the
mesh active everywhere.

.. note::

   ``MeshRegions`` and the one-kernel limit apply only to heuristic kernel
   selection. Queries that return every algorithm for a GEMM type, such as
   exhaustive tuning, include the HDM kernels for any problem size, the same way
   they include kernels from the Equality and Range libraries. Exhaustive tuning
   can therefore record an HDM kernel as the fastest for a size outside every
   region. Set ``TENSILE_USE_MESHBASED=0`` to leave HDM kernels out of these
   queries as well.

Verifying HDM selection is active
=================================

To confirm that HDM selection is being used, set the ``TENSILE_DB`` debug
variable to ``0x8006``. This prints the selected kernel name and its matching
tag for each GEMM call:

.. code-block:: bash

   export TENSILE_DB=0x8006

When HDM selection is active, the output includes ``[MatchingTag: ContractionSolution::MatchingTag::MeshBased]``:

.. code-block:: text

   Running kernel: <kernel_name> [MatchingTag: ContractionSolution::MatchingTag::MeshBased]
