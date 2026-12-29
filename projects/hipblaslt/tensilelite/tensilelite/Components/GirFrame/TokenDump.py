# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The memory-token stream of one kernel, as line records.

Every LDS instruction, with or without a token, and every other instruction that carries one, in
program order and with the names of the modules enclosing it. A change that only moves where
tokens are written must leave this stream unchanged, so it is compared before and after. For a
kernel whose LDS buffers the GIR frame recorder notes, the stream comes from those records.
"""

import os

from ...Common.GlobalParameters import globalParameters

DUMP_MARKER = "gir-memtoken-dump"
DUMP_SUFFIX = ".tokens"


def _ldsInstructionClasses():
    from rocisa.instruction import (LocalReadInstruction, LocalWriteInstruction,
                                    TensorLoadToLds, TensorStoreFromLds)
    return (LocalReadInstruction, LocalWriteInstruction, TensorLoadToLds, TensorStoreFromLds)


def _tokensOf(inst):
    token = inst.getMemToken()
    return None if token is None else tuple(int(t) for t in token.tokens)


def tokenRecords(body, buffersOf=_tokensOf):
    """`[(module path, class name, is LDS, tokens or None)]` for `body`, in program order.
    `buffersOf` gives the tokens of an instruction, those on it by default."""
    from rocisa.code import Module
    from ...ir import sched_is_instruction, sched_rocisa_view
    lds = _ldsInstructionClasses()
    records = []

    def walk(module, path):
        for item in module.items():
            if isinstance(item, Module):
                walk(item, path + (str(item.name) or "-",))
            elif sched_is_instruction(item):
                tokens = buffersOf(item)
                view = sched_rocisa_view(item)
                isLds = isinstance(view, lds)
                if tokens is None and not isLds:
                    continue
                records.append((path, type(view).__name__, isLds, tokens))

    walk(body, ())
    return records


def renderTokenDump(records, kernelName=""):
    """`records` as `gir-memtoken-dump` text. A value never holds a space."""
    lines = ["%s kernel=%s" % (DUMP_MARKER, kernelName or "-")]
    for index, (path, cls, isLds, tokens) in enumerate(records):
        module = "/".join(name.replace(" ", "_") for name in path) or "-"
        if tokens is None:
            text = "-"
        else:
            text = ",".join(str(t) for t in tokens) or "empty"
        lines.append("item idx=%d module=%s type=%s lds=%d tokens=%s"
                     % (index, module, cls, int(isLds), text))
    untokened = sum(1 for _path, _cls, isLds, tokens in records if isLds and tokens is None)
    lines.append("stat items=%d untokened_lds=%d" % (len(records), untokened))
    return "\n".join(lines) + "\n"


def parseTokenDump(text):
    """The records of a `renderTokenDump` text, with each module path as the joined name it was
    written as."""
    records = []
    for line in text.splitlines():
        if not line.startswith("item "):
            continue
        fields = dict(field.split("=", 1) for field in line.split()[1:])
        tokens = fields["tokens"]
        records.append((fields["module"], fields["type"], fields["lds"] == "1",
                        None if tokens == "-" else () if tokens == "empty"
                        else tuple(int(t) for t in tokens.split(","))))
    return records


def tokenDumpPath(kernel, splitGSU):
    """Where this kernel's token dump goes, or None when `StinkyTofuMemTokenDumpDir` is unset."""
    directory = str(globalParameters.get("StinkyTofuMemTokenDumpDir") or "")
    if not directory:
        return None
    from ...SolutionStructs.Naming import getKernelFileBase
    os.makedirs(directory, exist_ok=True)
    return os.path.join(directory, getKernelFileBase(splitGSU, kernel) + DUMP_SUFFIX)


def writeTokenDump(path, body, buffersOf=_tokensOf):
    """Write the token stream of `body` (`tokenRecords`) to `path`, replacing any earlier dump of
    this kernel."""
    kernelName = os.path.basename(path)[:-len(DUMP_SUFFIX)]
    with open(path, "w", encoding="utf-8") as dump:
        dump.write(renderTokenDump(tokenRecords(body, buffersOf), kernelName))
