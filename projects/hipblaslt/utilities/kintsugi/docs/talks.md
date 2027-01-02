# Talks and presentations

Two short videos and the slides from a talk show how the Kintsugi MCP server runs a zero-shot
build of hipBLASLt libraries. The three files are stored with Git LFS in the `media` directory
beside this page. In a clone without Git LFS, each file is a small text pointer until you run
`git lfs pull`.

## Demo video

The [demo video](media/kintsugi-mcp-demo.mp4) (MP4, 10.4 MB) is a terminal recording of one
zero-shot build. In a single sentence, the client requests a gfx1201 Origami library for each
data type that the server supports. The server parses the request and builds the libraries on a
node without a GPU. The recording is 1 min 8 s long and has no sound.

The [MCP server](mcp-server.md) page describes the server and the client script used in the
demo. To run a similar build, use the commands in the [build runbook](zero-shot/runbook.md).

## Search animation

The [search animation](media/kintsugi-search-narrated.mp4) (MP4, 11.6 MB) replays a recorded run
of the search code for the gfx1201 half-precision library with neither input transposed. A
voice-over explains each step. The left panel shows the legal kernels by wave tile, wave group,
and depth, while the right panel shows the problem sizes by M and N. The video lasts 2 min 40 s.

The steps in the animation are described in full in [Kernel space](zero-shot/kernel-space.md),
[Shape sampling](zero-shot/shape-sampling.md), [Scoring](zero-shot/scoring.md), and
[Selection](zero-shot/selection.md).

## Talk slides

The [slides](media/kintsugi-talk.pdf) (23-page PDF, 4.5 MB) show how the MCP server takes a
one-sentence request and builds the hipBLASLt GEMM libraries for the specified architecture
without using a GPU. The talk follows one build of the gfx1201 libraries in six parts (prompt,
graph, rank, select, build, and compare). The backup slides explain how the search works, which
controls keep the build off the GPU, and which problem types the build covers.

The talk and the [gfx1201 case study](zero-shot/case-study-gfx1201.md) cover the same
experiment.

## Terminology

The [zero-shot overview](zero-shot/overview.md#terms) defines the terms in the right column of
the table below.

| Videos and slides | Docs |
| --- | --- |
| seed | starting kernel |
| frontier | shortlist |
| regret | throughput loss |
| target | limit |
| held-out sizes | unseen sizes |
| hole | failing size that the worst-case search finds |
| hole loop | round loop |
| matrix-instruction kernel, vector kernel | MI kernel, MAC kernel |

The round loop runs the worst-case search and adds the failing sizes to the training sizes.

## Logo

The [`media/logo`](media/logo) directory contains the logo as SVG files and as PNG files of
several sizes, the favicon, and the app icons. The files have a transparent background and are
stored as plain files, so a clone without Git LFS contains them. Use a logo file with `-dark` in
its name on a dark background and a logo file without it on a light background. The favicon and
the app icons have one version for both backgrounds.

## Related pages

- [Index of all pages in the Kintsugi docs](index.md)
- [MCP server used in the demo](mcp-server.md)
- [Overview of zero-shot builds and terminology](zero-shot/overview.md)
- [Kernel search and selection in the animation](zero-shot/selection.md)
- [Case study of the gfx1201 libraries from the talk](zero-shot/case-study-gfx1201.md)
