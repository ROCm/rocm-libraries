# hipDNN

> [!CAUTION]
> **hipDNN is in the early stages of development. There is currently limited functionality available to execute graphs. See [Operation Support](./docs/OperationSupport.md) for reference.**

> [!NOTE]
> The published hipDNN documentation is available [here](https://rocm.docs.amd.com/projects/hipdnn/en/latest/index.html) in an organized, easy-to-read format, with search and a table of contents. The documentation source files reside in the `docs` folder of this repository. As with all ROCm projects, the documentation is open source. For more information on contributing to the documentation, see [Contribute to ROCm documentation](https://rocm.docs.amd.com/en/latest/contribute/contributing.html).

## Overview

hipDNN is a graph-based deep learning library for AMD GPUs that leverages a flexible plugin architecture to provide optimized implementations and utilities for various routines.

---

## Table of Contents

- [Getting Started](#getting-started)
- [Documentation](#documentation)
  - [User Guides](#user-guides)
  - [Developer Guides](#developer-guides)
  - [Testing](#testing)
- [Project Structure](#project-structure)
- [API Documentation](#api-documentation)
- [Contributing](#contributing)
- [Security](#security)
- [Acknowledgements](#acknowledgements)
- [License](#license)

---

## Getting Started

The fastest way to get started with hipDNN is to follow the [quick start steps in the build guide](./docs/Building.md#quick-start-guide).

---

## Documentation

### User Guides
- **[Building](./docs/Building.md)** - Prerequisites, build configurations, and platform-specific instructions
- **[Add hipDNN to your project](https://rocm.docs.amd.com/projects/hipdnn/en/latest/install/add-project.html)** - Using an installed hipDNN in your CMake project (published documentation)
- **[How-To](./docs/HowTo.md)** - Using hipDNN components and extending the framework
- **[Environment Configuration](./docs/Environment.md)** - Runtime configuration and logging setup
- **[Operation Support](./docs/OperationSupport.md)** - Currently supported operations and their status
- **[cuDNN Compatibility Layer](./docs/cudnn-shim.md)** - Compile cuDNN frontend v9 graph API and v0.x builder source against hipDNN
- **[Samples](./samples/README.md)** - Frontend usage examples
- **[API Reference](#api-documentation)** - Doxygen-generated API documentation

### Developer Guides
- **[Design Overview](./docs/Design.md)** - Architecture and design descriptions and diagrams
- **[Extending hipDNN](./docs/HowTo.md#extending-hipdnn)** - How to extend hipDNN functionality
- **[Plugin Development](./docs/PluginDevelopment.md)** - Creating and using custom plugins for hipDNN
- **[Roadmap](./docs/Roadmap.md)** - Feature priorities and development plans
- **[RFCs](./docs/rfcs/README.md)** - Design documents and their implementation status

### Testing
- **[Testing](./docs/TESTING.md)** - Build and run tests, CI gates, pre-push checklist
- **[Testing Strategy](./docs/testing/TESTING_STRATEGY.md)** - Methodology, integration strategy, and testing policies
- **[Known Testing Gaps](./docs/testing/KNOWN_TESTING_GAPS.md)** - What a green run does not prove
- **[Release Testing](./docs/testing/RELEASE_TESTING.md)** - Release verification procedure
- **[Release Run Template](./docs/testing/RELEASE_RUN_TEMPLATE.md)** - Record for a release verification run

---

## Project Structure

hipDNN is organized into several key components. For detailed architecture descriptions, see the [Design Overview](./docs/Design.md).

| Component | Description |
|-----------|-------------|
| **[Backend](./backend/)** | Core shared library providing C API for operation graphs and managing plugins |
| **[Data SDK](./data_sdk/)** | Header-only library with shared types, tensor utilities, logging, and the engine name registry |
| **[Flatbuffers SDK](./flatbuffers_sdk/)** | Header-only library with FlatBuffers schemas, generated headers, graph wrappers, and optional JSON helpers |
| **[Frontend](./frontend/)** | Header-only C++ API wrapper around the backend |
| **[Plugin SDK](./plugin_sdk/)** | Header-only library for plugin development |
| **[Test SDK](./test_sdk/)** | Test utilities, including the CPU reference graph executor |
| **[Python](../../bindings/python/hipdnn-frontend/)** | Python bindings for the frontend |
| **[Samples](./samples/)** | Example implementations demonstrating hipDNN usage |
| **[Tests](./tests/)** | Tests for the public API (incl. frontend integration tests) |
| **[Tools](./tools/)** | Experimental utilities (e.g., descriptor and ingestor code generators, shape conversion, engine listing, PyTorch integration) — subject to change |

> [!NOTE]
> Official hipDNN plugins can be found in the [dnn-providers](../../dnn-providers/) folder (e.g., [MIOpen Plugin](../../dnn-providers/miopen-provider/), [hipBLASLt Plugin](../../dnn-providers/hipblaslt-provider/), [HIP Kernel Provider](../../dnn-providers/hip-kernel-provider/)).

### Docker Support
See [Docker README](./dockerfiles/README.md) for containerized development environments.

---

## API Documentation

hipDNN includes Doxygen-generated API documentation for the public C++ frontend.

### Building the Documentation

1. Install Doxygen:
   ```bash
   # Ubuntu/Debian
   sudo apt-get install doxygen
   ```
   For Windows, download the installer from [doxygen.nl/download](https://www.doxygen.nl/download.html).

2. Generate the documentation:
   ```bash
   cd <project-root>
   doxygen Doxyfile
   ```

3. Open the generated documentation:
   ```bash
   # Linux
   xdg-open build/docs/html/index.html

   # Windows
   start build\docs\html\index.html
   ```

The documentation covers the frontend API including:
- Graph construction and execution
- Tensor and operation attributes
- Engine configuration and knobs
- Error handling

---

## Contributing

For information about contributing to the hipDNN project, please see the [Contributing Guide](./CONTRIBUTING.md).

---

## Security

Please follow [SECURITY.md](./SECURITY.md) for reporting vulnerabilities.

---

## Acknowledgements

hipDNN's hip-kernel-provider builds on the work of the AITER, AOTriton and FlyDSL teams; see its [ACKNOWLEDGEMENTS.md](../../dnn-providers/hip-kernel-provider/ACKNOWLEDGEMENTS.md). hipDNN's SDPA conformance suite (`tools/sdpa_conformance/aotriton/`) is AOTriton's SDPA test suite.

---

## License

This project is licensed under the terms described in [LICENSE](./LICENSE).
