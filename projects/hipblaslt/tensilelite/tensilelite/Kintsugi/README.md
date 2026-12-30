# Kintsugi planner

`tensilelite.Kintsugi` is the planner package of
[Kintsugi](../../../utilities/kintsugi/README.md), an MCP server that lets an agent plan, build,
and evaluate hipBLASLt kernel libraries. The planner loads a logic file as TensileLite does
during library creation, proposes edits to the kernels that the library currently selects, and
replays each edit through the solution generator to learn whether TensileLite accepts it. It
runs on the CPU, writes its results as JSON, and never builds, launches, or times a kernel.

The [planner overview](../../../utilities/kintsugi/docs/planner/overview.md) has a quick start
and explains what each verdict means. The rest of the
[Kintsugi documentation](../../../utilities/kintsugi/docs/index.md) is in the same wiki.
