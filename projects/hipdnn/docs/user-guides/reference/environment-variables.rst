.. meta::
  :description: Learn about the environment variables used by hipDNN for logging, plugins, tests, and more.
  :keywords: hipDNN, ROCm, environment, API, variables

.. _variables:

****************************
hipDNN environment variables
****************************

Learn about the environment variables used by hipDNN for logging, plugins, tests, and more.

Logging configuration
=====================

hipDNN provides three environment variables to control logging behavior:

- ``HIPDNN_LOG_LEVEL``
- ``HIPDNN_LOG_FILE``
- ``HIPDNN_LOG_GRAPH_DIR``

``HIPDNN_LOG_LEVEL``
--------------------

Sets the minimum severity for which logs will be emitted. Levels are inclusive: choosing a level enables messages at that level and all higher severities.

- ``off``: Disables all logging (default)
- ``info``: General informational messages
- ``warn``: Potential issues that do not interrupt execution
- ``error``: Recoverable errors that may affect results or performance
- ``fatal``: Unrecoverable errors; the operation will not continue

Here's an example:

.. code:: bash

  export HIPDNN_LOG_LEVEL=info

``HIPDNN_LOG_FILE``
-------------------

Specifies the file path where logs will be appended. If this variable isn't set, logs are written to ``stderr``.

Here's an example:

.. code:: bash

  export HIPDNN_LOG_FILE=/path/to/hipdnn.log

.. tip::

  When using the MIOpen legacy plugin, you can use MIOpen-specific environment variables to control the underlying library's logging behavior.

``HIPDNN_LOG_GRAPH_DIR``
------------------------

Specifies a directory where the backend writes the operation graphs it receives. A relative path is resolved against the current working directory. hipDNN creates the directory if it does not exist. If this variable isn't set, no graphs are written.

.. code:: bash

  export HIPDNN_LOG_GRAPH_DIR=/path/to/graphs


.. _plugin-loading-variables:

Plugin loading
==============

The following environment variables control which folders hipDNN scans for plugins to load, and which engines it registers.

``HIPDNN_PLUGIN_DIR``
---------------------

By default, hipDNN loads plugins from ``./hipdnn_plugins/engines/``.
This path is relative to the hipDNN backend shared library location in the ROCm install folder, typically ``/opt/rocm/lib/`` on Linux.

Default structure example (Linux):

.. code::

  /opt/rocm/lib/
  └── hipdnn_plugins/
      └── engines/
          ├── miopen_plugin.so
          └── other_plugin.so

When ``HIPDNN_PLUGIN_DIR`` is set, hipDNN *only* loads plugins from the specified directory and supplementary custom paths, ignoring the default location.
This allows complete control over which plugins are loaded.

.. code:: bash

  # Load plugins from a custom directory
  export HIPDNN_PLUGIN_DIR=/path/to/test/plugins

Path resolution
~~~~~~~~~~~~~~~

The ``HIPDNN_PLUGIN_DIR`` paths can be:

- **Relative paths**: Resolved from the backend shared library location (typically ``/opt/rocm/lib`` on Linux, or ``C:\TheRock\bin`` on Windows if ROCm is installed to ``C:\TheROck``).

  - For example, if ``HIPDNN_PLUGIN_DIR`` is set to ``./test_plugins``, then hipDNN tries to load all plugins from ``/opt/rocm/lib/./test_plugins``.

- **Absolute paths**: Used as specified.

For both relative paths and absolute paths:

- If the path specifies a folder, hipDNN tries to load all ``.so`` files (Linux) or ``.DLL`` files (Windows) from that folder as plugins.
- If the path specifies a filename ending in ``.so`` (Linux) or ``.DLL`` (Windows), then only that plugin will be loaded.
- If the path specifies a filename without an extension, hipDNN prefixes the filename with ``lib`` and adds the ``.so`` suffix (Linux), or adds the ``.DLL`` suffix (Windows) and only loads that file.

See :ref:`plugin-loading` for API functions that provide additional control over which folders plugins are loaded from.

``HIPDNN_HEURISTIC_PLUGIN_DIR``
-------------------------------

Selects where hipDNN loads heuristic plugins from. The default is ``./hipdnn_plugins/heuristics/``, relative to the backend shared library location. Path resolution follows the same rules as ``HIPDNN_PLUGIN_DIR``.

``HIPDNN_CACHE_PLUGIN_DIR``
---------------------------

``;``-separated directory or shared-library paths searched for external cache-store plugins (``HIPDNN_PLUGIN_TYPE_CACHE``). Defaults to ``hipdnn_plugins/cache/`` beside the backend library (or sibling ``../lib/hipdnn_plugins/cache`` on Linux). Ignored in a secure execution environment.

``HIPDNN_DISABLE_ENGINES``
--------------------------

A comma-separated list of engines to skip when plugins register engines through the kernel ingestor. Each entry can be an engine name, a 64-bit engine ID (formatted as decimal or ``0x`` hex), or the engine descriptor UUID. Engine names and decimal IDs are matched exactly. Hex IDs and UUIDs are matched case-insensitively. Entries that match nothing are ignored. Prefer the engine name or the 64-bit ID: a descriptor UUID can change between releases (a FlyDSL engine's UUID changes whenever its kernel metadata fields do), and an entry naming an old UUID then matches nothing. This variable has effect only in builds with ``HIPDNN_ENABLE_KERNEL_INGESTOR=ON``.

.. _engine-selection-variables:

Engine selection and caching
============================

These variables control heuristics, benchmarking, and the on-disk cache.

``HIPDNN_HEUR_POLICY_ORDER``
----------------------------

A comma-separated list of heuristic policies, by name (for example ``SelectionHeuristic::Config``) or by integer policy ID. When set, it takes priority over the policy order set on the heuristic descriptor and over the list the descriptor's heuristic mode selects.

``HIPDNN_HEUR_CONFIG_PATH``
---------------------------

Path to a JSON engine override configuration file. The ``Config`` heuristic policy uses its rules to select engines. If the variable is unset, or the file cannot be opened or parsed, no override rules apply.

``HIPDNN_HEUR_FALLBACK_ENGINE_ORDER``
-------------------------------------

A comma-separated list of engine names or IDs, as printed by ``hipdnn_list_engines``. When set, the built-in static ordering policy considers only the engines named here, in the order written. Every other engine is dropped from the candidate list. Entries that are not candidates are ignored. If multiple entries identify the same engine, only the first entry is used. If no listed engine is a candidate, the policy declines and the next policy runs.

``HIPDNN_FORCE_BENCHMARKING``
-----------------------------

Overrides the ``global.benchmarking`` knob for the whole process. ``1``, ``true``, ``on``, ``yes``, ``enable``, and ``enabled`` turn benchmarking on. Recognized false values turn it off. Unrecognized values log a warning and are ignored.

Benchmarking is not supported inside HIP stream capture. See :ref:`capture-hipgraph`.

``HIPDNN_CACHE_DIR``
--------------------

Sets the root directory of the hipDNN on-disk cache (unified code-object cache, kernel-ingestor winner cache, and autotune ranking cache). The default is ``~/.cache/hipdnn/`` on Linux and ``%USERPROFILE%\.hipdnn\cache\`` on Windows. A leading ``~`` (and ``%USERPROFILE%`` on Windows) expands to the user's home directory; unexpandable home prefixes disable on-disk caching with a warning rather than creating a literal ``~`` directory. Each cache creates its subdirectories on first write. When the unified cache detects that the root sits on a shared/network filesystem, it relocates its writable ``L1`` store to a private node-local directory unless ``HIPDNN_CACHE_SHARED_L1=1`` is set. Ignored (along with the default ``~`` root) in a secure execution environment.

``HIPDNN_DISABLE_CACHE``
------------------------

Set to ``1``, ``true``, ``on``, ``yes``, ``enable``, or ``enabled`` to disable persistent ``L1`` caching across hipDNN (taking precedence over ``HIPDNN_CACHE_DIR``, ``HIPDNN_CACHE_STORE_URL``, and programmatic ``hipdnnBackendSetCacheConfig_ext()``). Honored even in a secure execution environment. In-process ``L0`` memoization stays active.

``HIPDNN_CACHE_STORE_URL``
--------------------------

Selects the unified cache's persistent ``L1`` backing store by URL (``file://<path>`` or ``<scheme>://...`` served by a loaded cache-store plugin), overriding ``HIPDNN_CACHE_DIR`` and ``hipdnnBackendSetCacheConfig_ext()``. Percent-encode reserved RFC 3986 delimiters (``/`` as ``%2F``, ``?`` as ``%3F``, ``#`` as ``%23``, ``@`` as ``%40``) in ``user:password@`` credentials. Userinfo and secret query parameters are redacted in logs and in ``hipdnnBackendGetCacheConfig_ext()``. Ignored in a secure execution environment.

``HIPDNN_CACHE_SHARED_L1``
--------------------------

Set to a true value (same values as ``HIPDNN_DISABLE_CACHE``) to keep the unified cache's ``file`` store on ``HIPDNN_CACHE_DIR`` even when filesystem detection classifies that root as shared/network storage, disabling automatic relocation and runtime pruning on that shared tree.

For multi-node jobs, set ``HIPDNN_CACHE_DIR`` to a private directory on local disk before launch.
Bind-mount the same directory into trusted containers on each node. A container-private ``/tmp``
prevents reuse across containers, and a RAM-backed directory counts against the job's memory budget.
If the root is on NFS, only the unified cache relocates to ``${TMPDIR:-/tmp}/hipdnn-<uid>``.
If that location is also shared or unsafe, the unified cache uses process memory only.
Relocation does not make the NFS directory a read-only cache source.

Even detecting the filesystem can block on an unavailable hard-mounted NFS share.
Forcing shared ``L1`` adds per-rank metadata traffic and requires external cleanup.
Atomic writes do not prevent simultaneous cold ranks from compiling the same kernel.
To reduce redundant compilation, warm the local cache on each node before starting the other ranks.

Unified-cache size limits
-------------------------

Every unified-cache memory and disk limit can be set from the environment, and each value is read on every cache lookup. Sizes are bytes and accept ``K``/``KiB``, ``M``/``MiB``, ``G``/``GiB``, ``T``/``TiB`` suffixes. Zero (except for the ``L0`` caps), negative, or malformed values are ignored and the default applies.

* ``HIPDNN_CACHE_MAX_SIZE`` and ``HIPDNN_CACHE_MAX_ENTRIES``: the persistent ``L1`` byte cap (default ``10GiB`` on any filesystem) and entry cap (default ``1000000``). They override ``hipdnnBackendSetCacheConfig_ext()``. On a RAM-backed filesystem such as ``tmpfs``, cached entries occupy memory charged to the job; lower ``HIPDNN_CACHE_MAX_SIZE`` there if memory is tight.
* ``HIPDNN_CACHE_MAX_PINNED_SIZE`` and ``HIPDNN_CACHE_MAX_PINNED_ENTRIES``: the part of the ``L1`` caps kept for pinned entries (default 25% of each cap, at most ``128MiB``; never more than the cap).
* ``HIPDNN_CACHE_L0_MAX_SIZE`` and ``HIPDNN_CACHE_L0_MAX_ENTRIES``: the in-process ``L0`` caps (default ``1GiB`` and ``1000000`` per process). ``0`` keeps nothing in ``L0``.
* ``HIPDNN_CACHE_MAX_CODE_ENTRY_SIZE`` and ``HIPDNN_CACHE_MAX_RECORD_ENTRY_SIZE``: the largest code object (default ``16MiB``) and record (default ``1MiB``) cached. The built-in file store refuses entry files over ``64MiB``.
* ``HIPDNN_CACHE_MIN_FREE_PERCENT``: ``L1`` stops writing while less than this percent of its filesystem is free (default ``10``, accepts ``0`` to ``99``). ``0`` turns the check off.

``HIPDNN_CACHE_NAMESPACES``
---------------------------

``;``-separated ``pattern=mode`` rules controlling per-namespace unified-cache tier participation (``off``, ``memory``, ``local``, or ``full``; ``*`` matches one ``/`` component and later matching rules win).

``HIPDNN_CACHE_SALT``
---------------------

Mixes an arbitrary string into every unified-cache key in this process to isolate entries logically without changing cache directories. Ignored in a secure execution environment.

``HIPDNN_CACHE_VERIFY`` and ``HIPDNN_CACHE_TRACE``
--------------------------------------------------

Diagnostic switches (same true values as ``HIPDNN_DISABLE_CACHE``): ``HIPDNN_CACHE_VERIFY=1`` still runs the producer on a cache hit and logs a warning if freshly produced bytes differ from the cached entry; ``HIPDNN_CACHE_TRACE=1`` logs unified-cache hit/miss/write events at ``INFO`` level.

``HIPDNN_DISABLE_EXACT_ENGINE_CACHE``
-------------------------------------

Set to a true value (same values as ``HIPDNN_DISABLE_CACHE``) to disable the exact-match autotune engine cache.

.. _backend-library-variables:

Backend library discovery
=========================

A consumer that links ``hipdnn_frontend_dynamic`` resolves the hipDNN backend shared library at first use rather than through a link-time dependency.
hipDNN computes the path itself, in this order:

#. ``hipdnn_frontend::setBackendLibraryPath_ext()`` if the calling module has called it, otherwise ``HIPDNN_BACKEND_LIBRARY_PATH``.
#. The directory of the calling module (executable or shared library).
#. That directory's sibling ``../lib`` and ``../lib64``.
#. The directory the HIP runtime was loaded from.
#. The bare library name, left to the system loader.

Locations 2 and 3 require the calling module's own directory.
When the loader reports no origin for it, or one that cannot be trusted -- a relative name, which would be interpreted against whatever working directory the process happens to have -- both are skipped and resolution continues with the remaining locations.

.. warning::

  On Windows, whichever location supplied the directory the backend is loaded from -- the setter, ``HIPDNN_BACKEND_LIBRARY_PATH``, the calling module's directory, its sibling ``../lib`` or ``../lib64``, or the HIP runtime's directory -- is searched for the backend's own first-level dependents ahead of ``System32``, so it must not be writable by lower-privileged principals.
  The altered order does not apply transitively to those dependents' own dependencies, and KnownDLLs still resolve from the system directory.

``HIPDNN_BACKEND_LIBRARY_PATH``
-------------------------------

The directory holding the backend shared library. The filename is always hipDNN's own -- ``libhipdnn_backend.so`` on Linux, ``hipdnn_backend.dll`` on Windows -- so this variable selects a location, never a particular file.

.. code:: bash

  export HIPDNN_BACKEND_LIBRARY_PATH=/opt/rocm/lib

The value must be a non-empty absolute directory; any other value is reported on ``stderr`` and ignored.
If the backend is absent or fails to load, resolution continues to the next location.

A consumer that links ``hipdnn_frontend_dynamic`` can call ``hipdnn_frontend::setBackendLibraryPath_ext()``, declared in ``<hipdnn_frontend/BackendLibraryPath.hpp>`` and reachable through ``<hipdnn_frontend.hpp>`` in a runtime-load build.
It applies to one calling module (executable or shared library) rather than the whole process, and takes precedence over this variable for that module.
The setter's directory is validated by the same rule -- non-empty and absolute, anything else reported on ``stderr`` and ignored -- and a stored value suppresses this variable, which is read only when the calling module stored none.
A module that stored an empty or relative directory therefore gets neither its own override nor the variable's.

Both are read once, at the calling module's first backend call.

.. note::

  That first call caches the outcome, failure included, and closes the setter before it starts searching.
  After a failed load, ``setBackendLibraryPath_ext()`` returns ``false`` and stores nothing, so trying a different directory requires a new process.

.. _engine-selection-variables:

Engine selection
================

``HIPDNN_HEUR_RANKING_METRIC``
------------------------------

Selects the ranking metric the prediction-based engine selection policies
(``HeuristicMode::A`` and ``HeuristicMode::B``) order engines by, and that the chosen
engine then picks its kernel by:

- ``tflops``: calibrated throughput in TFLOPS; higher is better (default)
- ``time``: predicted execution time in milliseconds; lower is better

When set, it overrides the metric an application requested with
``Graph::set_ranking_metric()`` (``HIPDNN_ATTR_ENGINEHEUR_RANKING_METRIC_EXT``); when
unset or empty, that request applies, and ``tflops`` when there is none. It is read
each time an engine heuristic descriptor is finalized, and applies only to heuristic
selection: a prediction or engine configuration that names its own metric is
unaffected. A value that is not a registered metric is logged as an error and ignored,
as if the variable were unset. An engine with
no model for the selected metric is ranked after the engines that have one.

.. code:: bash

  export HIPDNN_HEUR_RANKING_METRIC=time

.. _descriptor-root-variables:

Kernel ingestor descriptors
===========================

Providers built with ``HIPDNN_ENABLE_KERNEL_INGESTOR``, such as hip-kernel-provider, build engines from descriptor trees: JSON descriptors and the model artifacts they name.
A process reads these variables once, the first time the provider discovers its descriptors.
The provider loads its own tree first and then any additional roots, in the order listed below.
Within one root, two files that define the same descriptor id with different contents are both ignored.
An additional root cannot replace what an earlier root defined: a file redefining an id already loaded is ignored with an error, and the earlier definition stands.

``HIPDNN_DESCRIPTOR_DIR``
-------------------------

Replaces the provider's own descriptor tree. This is the only variable that can remove shipped descriptors.

- Unset: the provider uses the ``arch_content/hip-kernel-provider`` directory beside the loaded provider library, or the configure-time install location when that directory does not exist.
- ``<path>``: the provider loads this directory instead of its own tree.

A value that is not an existing directory is ignored with a warning, and the default tree is used.

``HIPDNN_DESCRIPTOR_RUNTIME_DIR``
---------------------------------

An additional descriptor root, loaded after the provider's tree (or ``HIPDNN_DESCRIPTOR_DIR``).
It adds descriptors beside the shipped ones and never replaces them.
A value that is not an existing directory is ignored with a warning.

``HIPDNN_DESCRIPTOR_PATH``
--------------------------

A list of additional descriptor roots, loaded in order after ``HIPDNN_DESCRIPTOR_RUNTIME_DIR``.
Entries are separated by ``:`` on Linux and ``;`` on Windows, and empty entries are skipped.
Like ``HIPDNN_DESCRIPTOR_RUNTIME_DIR``, it is additive.
Entries are not checked for existence: an entry that does not exist on this machine contributes nothing, without a warning.

.. code:: bash

  export HIPDNN_DESCRIPTOR_RUNTIME_DIR=/opt/site/hipdnn-descriptors
  export HIPDNN_DESCRIPTOR_PATH=/opt/vendor-a/descriptors:/opt/vendor-b/descriptors

On Linux, all three variables are ignored in a secure execution environment, because a descriptor can name a shared library for the provider to load (see :ref:`secure-execution-variables`).

.. _secure-execution-variables:

Secure execution
================

On Linux, in a secure execution environment -- a set-user-ID or set-group-ID process, or one that gained capabilities across ``execve`` -- hipDNN ignores every environment variable that steers what code or GPU cache state it loads: ``HIPDNN_BACKEND_LIBRARY_PATH``, ``HIPDNN_PLUGIN_DIR``, ``HIPDNN_HEURISTIC_PLUGIN_DIR``, ``HIPDNN_CACHE_PLUGIN_DIR``, ``HIPDNN_CACHE_DIR`` (along with the default ``~``-expanded per-user cache root), ``HIPDNN_CACHE_STORE_URL``, ``HIPDNN_CACHE_SALT``, and the kernel ingestor descriptor roots ``HIPDNN_DESCRIPTOR_DIR``, ``HIPDNN_DESCRIPTOR_RUNTIME_DIR``, and ``HIPDNN_DESCRIPTOR_PATH`` (a descriptor can name a shared library for the provider to load).
Backend resolution skips module-relative and HIP-runtime locations, but still honors an explicit ``setBackendLibraryPath_ext()`` override before the system loader's hardened search.
Variables that do not select code, such as ``HIPDNN_DISABLE_CACHE`` and the logging variables above, are unaffected.
Windows has no equivalent execution mode, so these variables are always honored there.
