# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Trace the global reads of one wave of a generated kernel, on the CPU.

``Kernel`` reads the assembly text exactly as TensileLite writes it. ``trace_wave`` interprets
the integer state of one wave (SGPRs, SCC, VCC, EXEC, VGPRs per lane) from the kernel's entry
until the summation ends, and returns every global read with the 64-bit address of each lane.

Operand data is opaque. A register that holds it, or that nothing has written, is ``UNKNOWN``. The
interpreter raises ``TraceError`` when it runs an instruction it has no model for and when an
UNKNOWN reaches a branch, EXEC or the address of a global read.

The trace depends on three names. It ends at a label KernelWriter names
(``Kernel.END_PREFIX``), the preload entry is another label (``Kernel.PRELOAD_ENTRY``), and
the operand of a read is taken from the name of its address register. A kernel that names
them otherwise is refused, or its reads name no operand, which the oracle reports.
``Trace.stray_carries`` and ``Trace.masks_under_partial_exec`` describe the form of the
generated code. No address depends on them.

Timing has no model. A scalar load delivers at once and a wait does nothing, so the trace does
not show a missing wait. The whole text is parsed, and the text behind the end label is
searched for a way back to a read. Apart from that an instruction is checked when it runs.
The address of an LDS read is not checked, nor how far the preload label lies behind the
kernel's entry. Whether the assembler can encode an operand is checked only where a handler
names a field width, which is the offset of a load and the constant of s_cmpk. A lane mask
with one UNKNOWN lane is UNKNOWN as a whole.

Instruction semantics are the AMD ISA's for gfx9 under the LLVM assembler's names. The
reference is gem5's model of that ISA (github.com/gem5/gem5, src/arch/amdgpu/vega/insts),
which quotes a description for each instruction and gives its execute() body. The state at
launch is LLVM's "Initial Kernel Execution State" (llvm.org/docs/AMDGPUUsage.html).
"""

import math
import operator
import re
import struct
from collections import Counter, namedtuple
from dataclasses import dataclass, field
from fractions import Fraction

import yaml

M32 = (1 << 32) - 1
M64 = (1 << 64) - 1
LANES = 64


class _Unknown:
    """The value of operand data and of a register never written, which the interpreter does not have."""

    __slots__ = ()

    def __repr__(self):
        return "UNKNOWN"


UNKNOWN = _Unknown()


class TraceError(Exception):
    """The text or the state of a wave has no model."""


class UndefinedSymbol(TraceError):
    def __init__(self, symbol):
        super().__init__("symbol %s is not defined here" % symbol)
        self.symbol = symbol


# ---- The text ----------------------------------------------------------------------------------

_COMMENT = re.compile(r"/\*.*?\*/|//[^\n]*", re.S)
_TOKEN = re.compile(r"\s*(0[xX][0-9a-fA-F]+|\d+|[A-Za-z_.$][\w.$]*|[-+*()])")
_LABEL = re.compile(r"^([A-Za-z_.$][\w.$]*):$")
_LABEL_AHEAD = re.compile(r"^[A-Za-z_.$][\w.$]*:")
_REGISTER = re.compile(r"^(s|v|acc)(?:(\d+)|\[(.*)\])$")
_WORD = re.compile(r"^(off|(vm|lgkm)cnt\(\d+\))$")   # "off" (no SGPR base) and the counters s_waitcnt waits for
_NAMED_REGISTERS = ("vcc", "exec", "m0", "vcc_lo", "vcc_hi", "exec_lo", "exec_hi")
# Directives that place or describe code and do not change what a wave computes.
_IGNORED_DIRECTIVES = {".text", ".globl", ".p2align", ".align", ".type", ".section", ".protected", ".amdgcn_target"}
# Fields of the kernel descriptor (.amdhsa_<field>). The first set is the launch state
# ``trace_wave`` sets up or requires. The second sizes memory and registers, which changes
# nothing a wave computes. Any other field is refused.
_LAUNCH_STATE = {"user_sgpr_kernarg_segment_ptr", "user_sgpr_kernarg_preload_length",
                 "user_sgpr_kernarg_preload_offset", "user_sgpr_count", "system_sgpr_workgroup_id_x",
                 "system_sgpr_workgroup_id_y", "system_sgpr_workgroup_id_z", "system_vgpr_workitem_id",
                 "float_denorm_mode_32", "float_denorm_mode_16_64"}
_NO_LAUNCH_STATE = {"group_segment_fixed_size", "private_segment_fixed_size", "next_free_vgpr", "next_free_sgpr",
                    "accum_offset"}


def evaluate(expression, symbols, used=None):
    """An assembler expression of integers, symbols, + - * and parentheses, as an int."""
    tokens, position = [], 0
    while expression[position:].strip():
        match = _TOKEN.match(expression, position)
        if not match:
            raise TraceError("cannot read the expression %r" % expression)
        tokens.append(match.group(1))
        position = match.end()

    def atom():
        if not tokens:
            raise TraceError("cannot read the expression %r" % expression)
        token = tokens.pop(0)
        if token == "-":
            return -atom()
        if token == "+":
            return atom()
        if token == "(":
            value = total()
            if not tokens or tokens.pop(0) != ")":
                raise TraceError("cannot read the expression %r" % expression)
            return value
        if token[0].isdigit():
            return int(token, 16) if token[:2].lower() == "0x" else int(token)
        if token in (")", "*"):
            raise TraceError("cannot read the expression %r" % expression)
        if used is not None:
            used.append(token)
        if token not in symbols:
            raise UndefinedSymbol(token)
        return symbols[token]

    def product():
        value = atom()
        while tokens and tokens[0] == "*":
            tokens.pop(0)
            value *= atom()
        return value

    def total():
        value = product()
        while tokens and tokens[0] in ("+", "-"):
            value = value + product() if tokens.pop(0) == "+" else value - product()
        return value

    value = total()
    if tokens:
        raise TraceError("cannot read the expression %r" % expression)
    return value


def _split_operands(text):
    """The operands of an instruction, split at the commas outside brackets. An operand may be empty."""
    parts, depth, start = [], 0, 0
    for position, character in enumerate(text):
        if character in "[(":
            depth += 1
        elif character in "])":
            depth -= 1
        elif character == "," and depth == 0:
            parts.append(text[start:position])
            start = position + 1
    parts.append(text[start:])
    return [part.strip() for part in parts] if text.strip() else []


def _parse_operand(text, symbols, labels, used):
    match = _REGISTER.match(text)
    if match:
        kind, number, inside = match.groups()
        if number is not None:
            return (kind, int(number), 1)
        first, _, last = inside.partition(":")
        first = evaluate(first, symbols, used)
        last = evaluate(last, symbols, used) if last else first
        if first < 0 or last < first:
            raise TraceError("%s is not a register range" % text)
        return (kind, first, last - first + 1)
    if text in _NAMED_REGISTERS:
        return (text,)
    if text in labels:
        return ("label", text)
    if re.match(r"^[-+]?\d+\.\d*$", text):
        return ("float", text)
    if _WORD.match(text):
        return ("word", text)
    return ("imm", evaluate(text, symbols, used))


@dataclass
class Instruction:
    line: int                                      # line of the text, from 1
    text: str                                      # as written, without its comment
    mnemonic: str
    operands: list = field(default_factory=list)   # ("s"|"v"|"acc", first, count), ("imm", value), ("label", name), ...
    names: list = field(default_factory=list)      # the symbols each operand's expression names
    modifiers: list = field(default_factory=list)  # trailing words such as "offset:0"
    error: str = ""                                # why an operand could not be resolved, raised when it runs


Argument = namedtuple("Argument", "name offset size value_kind value_type")


class Kernel:
    """The text of one kernel, parsed into its instructions with operands resolved, its labels and its interface.

    A ``.set`` symbol has the value of the last ``.set`` above the line that uses it, as for the
    assembler. A symbol set to an undefined one (TensileLite's ``UNDEF``) is undefined again.
    ``undefined`` lists every register operand that names a symbol the text does not define at
    that line, as (line, symbol, instruction). The assembler refuses such an operand.

    The text holds no macro, because rocisa expands them before the text is written. ``.macro``
    and the conditional directives are refused like any other directive without a model.
    """

    END_PREFIX = "label_Summation_End"            # KernelWriter's label behind the last loop over the summation
    PRELOAD_ENTRY = "label_Preload_Offset_Start"  # KernelWriterAssembly's label behind the compatibility prologue

    def __init__(self, text):
        raw = text.splitlines()
        # A comment separates the words on its two sides, as it does for the assembler.
        code = _COMMENT.sub(lambda match: " " + "\n" * match.group().count("\n"), text).splitlines()
        blocks = self._blocks(code)
        labels = {match.group(1) for number, line in enumerate(code) if number not in blocks
                  for match in [_LABEL.match(line.strip())] if match}

        self.name = None
        self.hsa = {}             # .amdhsa_<key> <value> of the kernel descriptor
        self.instructions = []
        self.labels = {}          # the index of the instruction that follows each label, by name
        self.undefined = []
        symbols, metadata = {}, []
        for number, line in enumerate(code):
            line = line.strip()
            block = blocks.get(number)
            if block == "metadata":
                metadata.append(raw[number])
            elif not line or line in (".amdgpu_metadata", ".end_amdgpu_metadata", ".end_amdhsa_kernel"):
                pass
            elif block == "descriptor":
                key, _, value = line.partition(" ")
                field = key[len(".amdhsa_"):]
                if not key.startswith(".amdhsa_") or field not in _LAUNCH_STATE | _NO_LAUNCH_STATE:
                    raise TraceError("line %d: no model for %s in the kernel descriptor" % (number + 1, line))
                if field in self.hsa:
                    raise TraceError("line %d: the kernel descriptor sets %s twice" % (number + 1, field))
                self.hsa[field] = evaluate(value, {})
            elif line.startswith(".amdhsa_kernel "):
                if self.name is not None:
                    raise TraceError("the text holds more than one kernel")
                self.name = line.split()[1]
            elif line.startswith(".set "):
                name, _, expression = line[len(".set "):].partition(",")
                try:
                    symbols[name.strip()] = evaluate(expression, symbols)
                except UndefinedSymbol:
                    symbols.pop(name.strip(), None)
            elif _LABEL.match(line):
                if line[:-1] in self.labels:
                    raise TraceError("line %d: the label %s stands twice in the text" % (number + 1, line[:-1]))
                self.labels[line[:-1]] = len(self.instructions)
            elif line.startswith("."):
                if line.split()[0] not in _IGNORED_DIRECTIVES:
                    raise TraceError("line %d: no model for the directive %s" % (number + 1, line))
            elif _LABEL_AHEAD.match(line):
                raise TraceError("line %d: a label shares its line with an instruction" % (number + 1))
            else:
                self.instructions.append(self._instruction(number + 1, line, symbols, labels))

        if self.name not in self.labels:
            raise TraceError("the text holds no kernel entry")
        described = yaml.safe_load("\n".join(metadata))["amdhsa.kernels"]
        if len(described) != 1 or described[0][".name"] != self.name:
            raise TraceError("the metadata does not describe the kernel %s alone" % self.name)
        self.arguments = [Argument(a[".name"], a[".offset"], a[".size"], a[".value_kind"], a.get(".value_type"))
                          for a in described[0][".args"]]
        self.kernarg_size = described[0][".kernarg_segment_size"]
        self.wave_size = described[0][".wavefront_size"]
        self.work_items = described[0][".max_flat_workgroup_size"]
        self.waves = -(-self.work_items // self.wave_size)
        ends = [index for name, index in self.labels.items() if name.startswith(self.END_PREFIX)]
        if not ends:
            raise TraceError("the text has no label %s*" % self.END_PREFIX)
        self.end = min(ends)

    @staticmethod
    def _blocks(code):
        """Map each line index inside .amdgpu_metadata to "metadata" and inside .amdhsa_kernel to "descriptor"."""
        ends = {"metadata": ".end_amdgpu_metadata", "descriptor": ".end_amdhsa_kernel"}
        blocks, inside = {}, None
        for number, line in enumerate(code):
            line = line.strip()
            if line in ends.values():
                if line != ends.get(inside):
                    raise TraceError("line %d: %s ends no block of its kind" % (number + 1, line))
                inside = None
            elif inside:
                blocks[number] = inside
            elif line == ".amdgpu_metadata":
                inside = "metadata"
            elif line.startswith(".amdhsa_kernel "):
                inside = "descriptor"
        if inside:
            raise TraceError("the %s block has no end" % inside)
        return blocks

    def _instruction(self, number, line, symbols, labels):
        mnemonic, _, rest = line.partition(" ")
        instruction = Instruction(number, line, mnemonic)
        for part in _split_operands(rest):
            words, used = part.split(), []
            # An operand is a whole expression, so its words go on while an operator joins them.
            # The words behind it are modifiers, refused where the instruction has no model for them.
            count = 1
            while count < len(words) and (words[count][0] in "+-*)" or words[count - 1][-1] in "+-*("):
                count += 1
            operand = " ".join(words[:count])
            try:
                instruction.operands.append(_parse_operand(operand, symbols, labels, used))
            except UndefinedSymbol as error:
                instruction.operands.append(("undefined", error.symbol))
                instruction.error = instruction.error or str(error)
                if _REGISTER.match(operand):
                    self.undefined.append((number, error.symbol, line))
            except TraceError as error:
                instruction.operands.append(("unread", operand))
                instruction.error = instruction.error or str(error)
            instruction.names.append(tuple(used))
            instruction.modifiers.extend(words[count:])
        return instruction

    def reads_after_summation(self):
        """The reasons an operand read could still run once the summation has ended.

        The list is empty when, behind the end label, there is no global or flat load, nothing
        names a label in front of it, and every s_setpc_b64 takes the SGPR pair of an
        s_getpc_b64 that stands in front of it and behind the label. This reads the text and
        follows no value. It does not see a branch around that s_getpc_b64, and it reports a
        target that reaches s_setpc_b64 through a copy.
        """
        problems, pairs = [], []
        for instruction in self.instructions[self.end:]:
            if instruction.mnemonic.startswith(("global_load", "flat_load")):
                problems.append("line %d reads: %s" % (instruction.line, instruction.text))
            for word in re.findall(r"[A-Za-z_.$][\w.$]*", instruction.text):
                if self.labels.get(word, self.end) < self.end:
                    problems.append("line %d goes back to %s" % (instruction.line, word))
            if instruction.mnemonic == "s_getpc_b64":
                pairs.extend(instruction.operands)
            elif instruction.mnemonic == "s_setpc_b64" and not all(pair in pairs for pair in instruction.operands):
                problems.append("line %d jumps through a pair that no s_getpc_b64 behind the end label wrote: %s"
                                % (instruction.line, instruction.text))
        return problems


# ---- The result --------------------------------------------------------------------------------

@dataclass(frozen=True)
class Read:
    """One global read of the wave."""
    index: int
    line: int
    text: str
    tensor: str       # operand the address register is named for (vgprGlobalReadAddr<tensor>), or ""
    addresses: tuple  # the 64-bit address of each lane, UNKNOWN only in a lane that is off
    nbytes: int       # bytes read per lane
    active: tuple     # whether each lane is on in EXEC


@dataclass
class Trace:
    reads: list = field(default_factory=list)
    lines: list = field(default_factory=list)          # line of every executed instruction, in order
    mnemonics: Counter = field(default_factory=Counter)
    end: str = ""                                      # "summation end" or "s_endpgm"
    masks_under_partial_exec: int = 0                  # see _Wave.set_mask
    stray_carries: list = field(default_factory=list)  # see _Wave.add_carry


# ---- Values ------------------------------------------------------------------------------------

# The long branch is five instructions (s_getpc_b64, s_add_i32 with a label, s_add_u32, s_addc_u32, s_setpc_b64).
# A code address is the address of instruction ``target``, less that of ``base`` unless None, plus bias.
# ``summed`` marks the lower half of a sum, whose carry the upper half must take before a jump.
_CodeAddress = namedtuple("_CodeAddress", "target base bias summed")
_CODE_HIGH = object()                             # the upper half of the address s_getpc_b64 gives
_CodeHighSum = namedtuple("_CodeHighSum", "low")  # that upper half plus the carry of the lower half ``low``
_CODE_CARRY = object()                            # SCC after adding to the lower half


def _signed(value, bits):
    return value - (1 << bits) if value >> (bits - 1) else value


def _join(low, high):
    if low is UNKNOWN or high is UNKNOWN:
        return UNKNOWN
    _integers(low, high)
    return low | high << 32


def _halves(value):
    return (UNKNOWN, UNKNOWN) if value is UNKNOWN else (value & M32, value >> 32)


def _integers(*values):
    if any(type(value) is not int for value in values):
        raise TraceError("a code address is used as data")


def _constant(value, bits):
    if bits == 32:
        if not -(1 << 31) <= value <= M32:
            raise TraceError("the constant %#x does not fit 32 bits" % value)
        return value & M32
    # A 64-bit operand takes an inline constant, sign-extended. A 32-bit literal there is not modelled.
    value = _signed(value & M64, 64) if 0 <= value <= M64 else value
    if not -16 <= value <= 64:
        raise TraceError("no model for the 64-bit literal %#x" % value)
    return value & M64


def _lanes(function, *columns):
    """Apply ``function`` lane by lane. An UNKNOWN in a lane makes that lane UNKNOWN."""
    return [UNKNOWN if any(value is UNKNOWN for value in lane) else function(*lane) for lane in zip(*columns)]


def _f32(bits):
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def _f32_bits(value):
    """The bits of the float nearest to ``value``, an infinity when it is out of range."""
    try:
        return struct.unpack("<I", struct.pack("<f", value))[0]
    except OverflowError:
        return 0xFF800000 if value < 0 else 0x7F800000


def _f64(bits):
    return struct.unpack("<d", struct.pack("<Q", bits))[0]


def _f64_bits(value):
    return struct.unpack("<Q", struct.pack("<d", value))[0]


def _unsigned(value):
    """The unsigned 32-bit integer V_CVT_U32_F32 and V_CVT_U32_F64 give. A value out of range
    saturates and NaN is 0."""
    if value != value or value <= 0:
        return 0
    return M32 if value >= 4294967296.0 else int(value)


def _nonzero(result, *_):
    return int(result != 0)


# Each name maps to (destination bits, source bits, value(sources..., SCC), SCC(result, sources..., SCC)).
# The last entry is None when the instruction keeps SCC.
_SCALAR = {
    "s_mov_b32": (32, (32,), lambda a, c: a, None),
    "s_not_b32": (32, (32,), lambda a, c: ~a & M32, _nonzero),
    "s_abs_i32": (32, (32,), lambda a, c: abs(_signed(a, 32)) & M32, _nonzero),
    "s_sext_i32_i8": (32, (32,), lambda a, c: _signed(a & 0xFF, 8) & M32, None),
    "s_sext_i32_i16": (32, (32,), lambda a, c: _signed(a & 0xFFFF, 16) & M32, None),
    "s_ff1_i32_b32": (32, (32,), lambda a, c: ((a & -a).bit_length() - 1) & M32, None),  # -1 when no bit is set
    "s_add_u32": (32, (32, 32), lambda a, b, c: (a + b) & M32, lambda d, a, b, c: (a + b) >> 32),
    "s_addc_u32": (32, (32, 32), lambda a, b, c: (a + b + c) & M32, lambda d, a, b, c: (a + b + c) >> 32),
    "s_sub_u32": (32, (32, 32), lambda a, b, c: (a - b) & M32, lambda d, a, b, c: int(b > a)),
    "s_subb_u32": (32, (32, 32), lambda a, b, c: (a - b - c) & M32, lambda d, a, b, c: int(b + c > a)),
    "s_add_i32": (32, (32, 32), lambda a, b, c: (a + b) & M32,
                  lambda d, a, b, c: int(a >> 31 == b >> 31 and a >> 31 != d >> 31)),
    "s_sub_i32": (32, (32, 32), lambda a, b, c: (a - b) & M32,
                  lambda d, a, b, c: int(a >> 31 != b >> 31 and a >> 31 != d >> 31)),
    "s_mul_i32": (32, (32, 32), lambda a, b, c: (a * b) & M32, None),
    "s_mul_hi_u32": (32, (32, 32), lambda a, b, c: (a * b) >> 32, None),
    "s_min_u32": (32, (32, 32), lambda a, b, c: min(a, b), lambda d, a, b, c: int(a < b)),
    "s_max_u32": (32, (32, 32), lambda a, b, c: max(a, b), lambda d, a, b, c: int(a > b)),
    "s_min_i32": (32, (32, 32), lambda a, b, c: min(_signed(a, 32), _signed(b, 32)) & M32,
                  lambda d, a, b, c: int(_signed(a, 32) < _signed(b, 32))),
    "s_max_i32": (32, (32, 32), lambda a, b, c: max(_signed(a, 32), _signed(b, 32)) & M32,
                  lambda d, a, b, c: int(_signed(a, 32) > _signed(b, 32))),
    "s_and_b32": (32, (32, 32), lambda a, b, c: a & b, _nonzero),
    "s_or_b32": (32, (32, 32), lambda a, b, c: a | b, _nonzero),
    "s_xor_b32": (32, (32, 32), lambda a, b, c: a ^ b, _nonzero),
    "s_and_b64": (64, (64, 64), lambda a, b, c: a & b, _nonzero),
    "s_or_b64": (64, (64, 64), lambda a, b, c: a | b, _nonzero),
    "s_xor_b64": (64, (64, 64), lambda a, b, c: a ^ b, _nonzero),
    "s_lshl_b32": (32, (32, 32), lambda a, b, c: (a << (b & 31)) & M32, _nonzero),
    "s_lshr_b32": (32, (32, 32), lambda a, b, c: a >> (b & 31), _nonzero),
    "s_ashr_i32": (32, (32, 32), lambda a, b, c: (_signed(a, 32) >> (b & 31)) & M32, _nonzero),
    "s_lshl_b64": (64, (64, 32), lambda a, b, c: (a << (b & 63)) & M64, _nonzero),
    "s_lshr_b64": (64, (64, 32), lambda a, b, c: a >> (b & 63), _nonzero),
    "s_bfm_b32": (32, (32, 32), lambda a, b, c: (((1 << (a & 31)) - 1) << (b & 31)) & M32, None),
    "s_bfe_u32": (32, (32, 32), lambda a, b, c: (a >> (b & 31)) & ((1 << (b >> 16 & 0x7F)) - 1), _nonzero),
}
_READS_SCC = {"s_addc_u32", "s_subb_u32"}

# Each name maps to (destination bits, source bits, value(sources...)). A lane that is off keeps its value.
_VECTOR = {
    "v_mov_b32": (32, (32,), lambda a: a),
    "v_not_b32": (32, (32,), lambda a: ~a & M32),
    "v_add_u32": (32, (32, 32), lambda a, b: (a + b) & M32),
    "v_sub_u32": (32, (32, 32), lambda a, b: (a - b) & M32),
    "v_subrev_u32": (32, (32, 32), lambda a, b: (b - a) & M32),
    "v_and_b32": (32, (32, 32), lambda a, b: a & b),
    "v_or_b32": (32, (32, 32), lambda a, b: a | b),
    "v_xor_b32": (32, (32, 32), lambda a, b: a ^ b),
    "v_min_u32": (32, (32, 32), min),
    "v_max_u32": (32, (32, 32), max),
    "v_lshlrev_b32": (32, (32, 32), lambda a, b: (b << (a & 31)) & M32),
    "v_lshrrev_b32": (32, (32, 32), lambda a, b: b >> (a & 31)),
    "v_ashrrev_i32": (32, (32, 32), lambda a, b: (_signed(b, 32) >> (a & 31)) & M32),
    "v_lshlrev_b64": (64, (32, 64), lambda a, b: (b << (a & 63)) & M64),
    "v_lshrrev_b64": (64, (32, 64), lambda a, b: b >> (a & 63)),
    "v_mul_lo_u32": (32, (32, 32), lambda a, b: (a * b) & M32),
    "v_mul_hi_u32": (32, (32, 32), lambda a, b: (a * b) >> 32),
    "v_mul_u32_u24": (32, (32, 32), lambda a, b: ((a & 0xFFFFFF) * (b & 0xFFFFFF)) & M32),
    "v_lshl_add_u32": (32, (32, 32, 32), lambda a, b, c: ((a << (b & 31)) + c) & M32),
    "v_add_lshl_u32": (32, (32, 32, 32), lambda a, b, c: ((a + b) << (c & 31)) & M32),
    "v_add3_u32": (32, (32, 32, 32), lambda a, b, c: (a + b + c) & M32),
    # The integer divisions of the kernel go through these and _Wave.reciprocal.
    "v_cvt_f32_u32": (32, (32,), lambda a: _f32_bits(float(a))),
    "v_cvt_u32_f32": (32, (32,), lambda a: _unsigned(_f32(a))),
    "v_mul_f32": (32, (32, 32), lambda a, b: _f32_bits(_f32(a) * _f32(b))),
    "v_cvt_f64_u32": (64, (32,), lambda a: _f64_bits(float(a))),
    "v_cvt_u32_f64": (32, (64,), lambda a: _unsigned(_f64(a))),
    "v_mul_f64": (64, (64, 64), lambda a, b: _f64_bits(_f64(a) * _f64(b))),
}

_COMPARISONS = {"lt": operator.lt, "eq": operator.eq, "le": operator.le, "gt": operator.gt,
                "lg": operator.ne, "ne": operator.ne, "ge": operator.ge}
_INTEGER_TYPES = {"i32": (32, True), "u32": (32, False), "i64": (64, True), "u64": (64, False)}

# Instructions whose result is operand data, each listed by name. A mnemonic maps to (index of
# the destination or None, why). The lanes of the destination that are on become UNKNOWN and
# nothing else happens.
DATA_PATH = {
    "v_mfma_f64_16x16x4_f64": (0, "matrix multiply-accumulate of operand values"),
    "v_mfma_f32_16x16x4_f32": (0, "matrix multiply-accumulate of operand values"),
    "ds_read_b32": (0, "LDS holds operand values and is not modelled"),
    "ds_read_b64": (0, "LDS holds operand values and is not modelled"),
    "ds_read_b128": (0, "LDS holds operand values and is not modelled"),
    "ds_write_b32": (None, "LDS holds operand values and is not modelled"),
    "ds_write_b64": (None, "LDS holds operand values and is not modelled"),
    "ds_write_b128": (None, "LDS holds operand values and is not modelled"),
    "v_accvgpr_write": (0, "the accumulator holds operand values"),
}
# Prefixes of the instructions that take the one modifier with a model, ``offset:<integer>``.
_TAKES_OFFSET = ("global_load_dword", "ds_read_b", "ds_write_b")
# Timing has no model and what other waves write (LDS) is not read, so these change no state.
# s_waitcnt still has its operands checked.
NO_OPERATION = ("s_nop", "s_waitcnt", "s_barrier")
_LOAD_WORDS = {"": 1, "x2": 2, "x4": 4, "x8": 8, "x16": 16}


# ---- One wave ----------------------------------------------------------------------------------

class _Wave:
    def __init__(self, kernel, kernarg, kernarg_address, memory, reciprocal):
        self.kernel = kernel
        self.kernarg = bytes(kernarg)
        self.memory = [(kernarg_address, self.kernarg)] + [(first, bytes(data)) for first, data in memory]
        self.reciprocal_rounding = reciprocal
        self.s = [UNKNOWN] * 128
        self.v = [[UNKNOWN] * LANES] * 256      # a register's list is replaced, never changed
        self.acc = [[UNKNOWN] * LANES] * 256
        self.scc = self.vcc = self.m0 = UNKNOWN
        self.set_exec(M64)
        self.pc = 0
        self.current = self.vcc_writer = None   # the instruction that runs, the one that last wrote VCC
        self.code_sum = None                    # the lower half of a code address whose carry SCC holds
        self.trace = Trace()

    # -- Operands --

    def scalar(self, operand, bits=32):
        kind = operand[0]
        if kind == "s" and operand[2] * 32 == bits:
            return self.s[operand[1]] if bits == 32 else _join(self.s[operand[1]], self.s[operand[1] + 1])
        if kind == "imm":
            return _constant(operand[1], bits)
        if kind == "float" and operand[1] == "0.0":
            return 0
        if kind in ("vcc", "exec") and bits == 64:
            return getattr(self, kind)
        if kind in ("vcc_lo", "vcc_hi", "exec_lo", "exec_hi") and bits == 32:
            return _halves(getattr(self, kind[:-3]))[kind.endswith("_hi")]
        if kind == "m0" and bits == 32:
            return self.m0
        raise TraceError("%s is not a %d-bit scalar source" % (" ".join(map(str, operand)), bits))

    def set_scalar(self, operand, value, bits=32):
        kind = operand[0]
        if kind == "s" and operand[2] * 32 == bits:
            if bits == 32:
                self.s[operand[1]] = value
            else:
                self.s[operand[1]], self.s[operand[1] + 1] = _halves(value)
        elif kind == "vcc" and bits == 64:
            self.vcc, self.vcc_writer = value, self.current
        elif kind == "exec" and bits == 64:
            self.set_exec(value)
        elif kind == "m0" and bits == 32:
            self.m0 = value
        else:
            raise TraceError("%s is not a %d-bit scalar destination" % (" ".join(map(str, operand)), bits))

    def vector(self, operand, bits=32):
        """The value of the operand in each lane. A scalar or a constant is the same in every lane."""
        if operand[0] == "v":
            if operand[2] * 32 != bits:
                raise TraceError("a %d-bit vector operand is needed" % bits)
            if bits == 32:
                return self.v[operand[1]]
            return [_join(low, high) for low, high in zip(self.v[operand[1]], self.v[operand[1] + 1])]
        value = self.scalar(operand, bits)
        if value is not UNKNOWN:
            _integers(value)
        return [value] * LANES

    def set_vector(self, operand, values, bits=32):
        if operand[0] != "v" or operand[2] * 32 != bits:
            raise TraceError("%s is not a %d-bit vector destination" % (" ".join(map(str, operand)), bits))
        if bits == 64:
            halves = [_halves(value) for value in values]
            self._store(operand[1], [low for low, _ in halves])
            self._store(operand[1] + 1, [high for _, high in halves])
        else:
            self._store(operand[1], values)

    def _store(self, register, values):
        if self.exec != M64:
            values = [new if on else old for new, old, on in zip(values, self.v[register], self.active)]
        self.v[register] = list(values)

    def set_exec(self, value):
        if type(value) is not int:
            raise TraceError("EXEC would be UNKNOWN")
        self.exec = value
        self.active = [bool(value >> lane & 1) for lane in range(LANES)]

    def set_mask(self, operand, mask):
        """Store ``mask``, the per-lane result of a vector instruction, in ``operand``. The bit of a
        lane that is off is 0, as in the reference model. ``masks_under_partial_exec`` counts the
        instructions for which that matters."""
        if self.exec != M64:
            self.trace.masks_under_partial_exec += 1
        self.set_scalar(operand, mask, 64)

    def flag(self, name):
        value = getattr(self, name)
        if type(value) is not int:
            raise TraceError("%s is UNKNOWN at a branch" % name.upper())
        return value

    # -- Scalar instructions --

    def scalar_operation(self, instruction):
        name = instruction.mnemonic
        if name in ("s_add_i32", "s_add_u32", "s_addc_u32") and self._code_address(instruction):
            return
        destination_bits, source_bits, value, scc = _SCALAR[name]
        destination, sources = instruction.operands[0], instruction.operands[1:]
        if len(sources) != len(source_bits):
            raise TraceError("%d sources are expected" % len(source_bits))
        inputs = [self.scalar(operand, bits) for operand, bits in zip(sources, source_bits)]
        inputs.append(self.scc if name in _READS_SCC else 0)
        if any(x is UNKNOWN for x in inputs):
            result = flag = UNKNOWN
        else:
            _integers(*inputs)
            result = value(*inputs)
            flag = scc(result, *inputs) if scc else None
        self.set_scalar(destination, result, destination_bits)
        if scc:
            self.scc = flag

    def s_cselect_b32(self, instruction):
        """D = SCC ? S0 : S1. Only the source that SCC selects is read, so the other may be UNKNOWN."""
        destination, if_set, if_clear = instruction.operands
        value = UNKNOWN
        if self.scc is not UNKNOWN:
            _integers(self.scc)
            value = self.scalar(if_set if self.scc else if_clear)
            _integers(*[value] if value is not UNKNOWN else [])
        self.set_scalar(destination, value)

    def _code_address(self, instruction):
        """Run the arithmetic of the long branch. Returns False when the instruction is not part of one."""
        destination, sources = instruction.operands[0], instruction.operands[1:]
        a, b = (self.s[op[1]] if op[0] == "s" and op[2] == 1 else op if op[0] == "label" else self.scalar(op)
                for op in sources)
        if not any(isinstance(x, tuple) or x is _CODE_HIGH for x in (a, b)):
            return False
        name = instruction.mnemonic
        if name == "s_add_i32" and sources[0][0] == "label" and type(b) is int:
            # A label operand assembles to label - address of the literal, the word behind the
            # instruction (a PC-relative fixup at offset 4 in LLVM's AMDGPUMCCodeEmitter).
            value = _CodeAddress(self.kernel.labels[a[1]], self.pc - 1, _signed(b, 32) - 4, False)
            self.scc = UNKNOWN
        elif (name == "s_add_u32" and isinstance(a, _CodeAddress) and isinstance(b, _CodeAddress)
              and a.base is None and not a.summed and b.base == a.target):
            # Adding the carry to the upper half is right only for a label behind the branch.
            if b.target < b.base:
                raise TraceError("no model for a long branch to a label in front of it")
            value = self.code_sum = _CodeAddress(b.target, None, a.bias + b.bias, True)
            self.scc = _CODE_CARRY
        elif name == "s_addc_u32" and a is _CODE_HIGH and type(b) is int and b == 0 and self.scc is _CODE_CARRY:
            value = _CodeHighSum(self.code_sum)
            self.scc = UNKNOWN
        else:
            raise TraceError("a code address is used in a way that has no model")
        self.set_scalar(destination, value)
        return True

    def s_mov_b64(self, instruction):
        destination, source = instruction.operands
        if source[0] == "s" and source[2] == 2 and destination[0] == "s" and destination[2] == 2:
            self.s[destination[1]], self.s[destination[1] + 1] = self.s[source[1]], self.s[source[1] + 1]
        else:
            self.set_scalar(destination, self.scalar(source, 64), 64)

    def s_cmov_b32(self, instruction):
        destination, source = instruction.operands
        if self.scc is UNKNOWN:
            self.set_scalar(destination, UNKNOWN)
        elif self.flag("scc"):
            self.set_scalar(destination, self.scalar(source))

    def saveexec(self, instruction, combine):
        """D takes EXEC, EXEC becomes combine(S0, EXEC) and SCC says whether EXEC is then not zero."""
        destination, source = instruction.operands
        mask = self.scalar(source, 64)
        saved = self.exec
        self.set_exec(UNKNOWN if mask is UNKNOWN else combine(mask, saved))
        self.set_scalar(destination, saved, 64)
        self.scc = int(self.exec != 0)

    def s_getpc_b64(self, instruction):
        destination, = instruction.operands
        if destination[0] != "s" or destination[2] != 2:
            raise TraceError("an SGPR pair is needed")
        # D is "the byte address of the next instruction" (ISA), which pc already names.
        self.s[destination[1]], self.s[destination[1] + 1] = _CodeAddress(self.pc, None, 0, False), _CODE_HIGH

    def s_setpc_b64(self, instruction):
        """Jump to the address a long branch has summed. Both halves must be summed."""
        source, = instruction.operands
        if source[0] != "s" or source[2] != 2:
            raise TraceError("an SGPR pair is needed")
        low, high = self.s[source[1]], self.s[source[1] + 1]
        if not (isinstance(low, _CodeAddress) and low.base is None and low.bias == 0 and low.summed
                and isinstance(high, _CodeHighSum) and high.low is low):
            raise TraceError("the branch target is not the address of an instruction")
        self.pc = low.target

    def scalar_compare(self, instruction, compare, bits, signed, immediate):
        a_operand, b_operand = instruction.operands
        a = self.scalar(a_operand, bits)
        if immediate:
            # SIMM16 is zero-extended for an unsigned comparison and sign-extended for a signed one.
            b = b_operand[1] if b_operand[0] == "imm" else None
            if b is None or not (-(1 << 15) <= b < (1 << 15) if signed else 0 <= b < (1 << 16)):
                raise TraceError("a 16-bit constant is needed")
            b &= M32
        else:
            b = self.scalar(b_operand, bits)
        if a is UNKNOWN or b is UNKNOWN:
            self.scc = UNKNOWN
            return
        _integers(a, b)
        self.scc = int(compare(_signed(a, bits), _signed(b, bits)) if signed else compare(a, b))

    def s_bitcmp(self, instruction, bit):
        a, b = (self.scalar(operand) for operand in instruction.operands)
        self.scc = UNKNOWN if a is UNKNOWN or b is UNKNOWN else int((a >> (b & 31) & 1) == bit)

    def branch(self, instruction, condition):
        target, = instruction.operands
        if target[0] != "label":
            raise TraceError("the branch names no label")
        if condition is None or condition():
            self.pc = self.kernel.labels[target[1]]

    def s_load(self, instruction, words):
        """Read dwords of the kernel-argument block or of other memory given, at (base + offset) & ~3.

        An immediate offset is 20 unsigned bits, as gfx9 encodes it.
        """
        destination, base, offset = instruction.operands
        if destination[0] != "s" or destination[2] != words:
            raise TraceError("%d SGPRs are needed" % words)
        if offset[0] == "imm" and not 0 <= offset[1] < 1 << 20:
            raise TraceError("the offset %d does not fit 20 unsigned bits" % offset[1])
        address, offset = self.scalar(base, 64), self.scalar(offset)
        if address is UNKNOWN or offset is UNKNOWN:
            raise TraceError("the address is UNKNOWN")
        start = (address + offset) & M64 & ~3
        region = [(first, data) for first, data in self.memory if first <= start < first + len(data)]
        if not region:
            raise TraceError("a scalar load outside the kernel-argument block and the memory given (%#x)" % start)
        first, data = region[0]
        for word in range(words):
            dword = data[start - first + 4 * word:start - first + 4 * word + 4]
            # Behind a block is memory the caller does not define.
            self.s[destination[1] + word] = int.from_bytes(dword, "little") if len(dword) == 4 else UNKNOWN

    # -- Vector instructions --

    def vector_operation(self, instruction):
        destination_bits, source_bits, value = _VECTOR[instruction.mnemonic]
        destination, sources = instruction.operands[0], instruction.operands[1:]
        if len(sources) != len(source_bits):
            raise TraceError("%d sources are expected" % len(source_bits))
        columns = [self.vector(operand, bits) for operand, bits in zip(sources, source_bits)]
        self.set_vector(destination, _lanes(value, *columns), destination_bits)

    def reciprocal(self, instruction, bits):
        """1.0 / S0 as the nearest float or, for ``reciprocal`` "below" or "above", as the float
        on that side of the exact value.

        The neighbour is taken for a positive finite S0 whose nearest reciprocal is finite. Any
        other S0 gives the nearest result. The ISA does not say how the hardware rounds. A result
        within 1 ulp of the exact value is one of those floats. The kernel only divides integers
        with it (LLVM's expansion of a 32-bit unsigned division for v_rcp_iflag_f32, a product
        and a correction step for v_rcp_f64). The quotient is the same for all three for the
        pairs in ``_DIVISIONS`` of test_flat_load_trace.py, and not for every pair. With the
        float above, the single-precision sequence divides 104755299 by 104755300 to 3.
        """
        destination, source = instruction.operands
        to_float, to_bits = (_f32, _f32_bits) if bits == 32 else (_f64, _f64_bits)

        def one_over(a):
            value = to_float(a)
            nearest = to_bits(1.0 / value if value else math.copysign(float("inf"), value))
            if (self.reciprocal_rounding != "nearest" and 0 < value < float("inf")
                    and math.isfinite(to_float(nearest))):
                error = Fraction(to_float(nearest)) - 1 / Fraction(value)
                if error > 0 and self.reciprocal_rounding == "below":
                    nearest -= 1
                elif error < 0 and self.reciprocal_rounding == "above":
                    nearest += 1
            return nearest

        self.set_vector(destination, _lanes(one_over, self.vector(source, bits)), bits)

    def vector_compare(self, instruction, compare, bits, signed, to_exec, as_float=None):
        """D[lane] = compare(S0, S1) in the lanes that are on. v_cmpx also sets EXEC to D."""
        destination, a_operand, b_operand = instruction.operands
        a, b = self.vector(a_operand, bits), self.vector(b_operand, bits)
        mask = 0
        for lane in range(LANES):
            if not self.active[lane]:
                continue
            x, y = a[lane], b[lane]
            if x is UNKNOWN or y is UNKNOWN:
                mask = UNKNOWN
                break
            if as_float:
                x, y = as_float(x), as_float(y)
            elif signed:
                x, y = _signed(x, bits), _signed(y, bits)
            if compare(x, y):
                mask |= 1 << lane
        self.set_mask(destination, mask)
        if to_exec:
            self.set_exec(mask)

    def add_carry(self, instruction, sign, carry_in):
        """D = S0 +- S1 (+- carry in). The carry or borrow out of each lane goes to the mask operand.

        The upper half of a 64-bit sum takes its carry from VCC. Its lower half is the carry-out
        instruction that writes the register below the upper half's destination.
        ``stray_carries`` lists the upper halves whose carry operand is vcc and for which another
        instruction, or none, wrote VCC last.
        """
        if len(instruction.operands) != (5 if carry_in else 4):
            raise TraceError("%d operands are expected" % (5 if carry_in else 4))
        destination, carry_out, a_operand, b_operand = instruction.operands[:4]
        a, b = self.vector(a_operand), self.vector(b_operand)
        carry = self.scalar(instruction.operands[4], 64) if carry_in else 0
        if carry_in and instruction.operands[4] == ("vcc",):
            writer = self.vcc_writer
            if not (writer and writer.mnemonic.endswith("_co_u32") and destination[0] == "v"
                    and writer.operands[0] == ("v", destination[1] - 1, 1)):
                self.trace.stray_carries.append("line %d: %s takes the VCC of %s" % (
                    instruction.line, instruction.text,
                    "line %d: %s" % (writer.line, writer.text) if writer else "no instruction"))
        values, mask = [], 0
        for lane in range(LANES):
            x, y = a[lane], b[lane]
            if x is UNKNOWN or y is UNKNOWN or carry is UNKNOWN:
                values.append(UNKNOWN)
                if self.active[lane]:
                    mask = UNKNOWN
                continue
            total = x + sign * (y + (carry >> lane & 1))
            values.append(total & M32)
            if self.active[lane] and mask is not UNKNOWN and not 0 <= total <= M32:
                mask |= 1 << lane
        self.set_vector(destination, values)
        self.set_mask(carry_out, mask)

    def v_cndmask_b32(self, instruction):
        """D = mask[lane] ? S1 : S0."""
        destination, if_clear, if_set, mask_operand = instruction.operands
        mask = self.scalar(mask_operand, 64)
        a, b = self.vector(if_clear), self.vector(if_set)
        values = [UNKNOWN] * LANES if mask is UNKNOWN else [b[lane] if mask >> lane & 1 else a[lane]
                                                         for lane in range(LANES)]
        self.set_vector(destination, values)

    def v_readfirstlane_b32(self, instruction):
        """The first lane that is on in EXEC, lane 0 when none is."""
        destination, source = instruction.operands
        lane = (self.exec & -self.exec).bit_length() - 1 if self.exec else 0
        self.set_scalar(destination, self.vector(source)[lane])

    def v_readlane_b32(self, instruction):
        destination, source, lane = instruction.operands
        lane = self.scalar(lane)
        self.set_scalar(destination, UNKNOWN if lane is UNKNOWN else self.vector(source)[lane & (LANES - 1)])

    def global_load(self, instruction, words):
        """Read operand memory at the 64-bit address of each lane that is on. The data is UNKNOWN."""
        destination, address, base = instruction.operands
        offset = self.offset(instruction)
        if not -(1 << 12) <= offset < 1 << 12:
            raise TraceError("the offset %d does not fit 13 signed bits" % offset)
        if base != ("word", "off") or address[0] != "v" or address[2] != 2:
            raise TraceError("only a 64-bit VGPR address without an SGPR base has a model")
        if destination[0] != "v" or destination[2] != words:
            raise TraceError("%d VGPRs are needed" % words)
        addresses = [UNKNOWN if a is UNKNOWN else (a + offset) & M64 for a in self.vector(address, 64)]
        if any(a is UNKNOWN and on for a, on in zip(addresses, self.active)):
            raise TraceError("the address of a read is UNKNOWN")
        names = [name for name in instruction.names[1] if name.startswith("vgprGlobalReadAddr")]
        self.trace.reads.append(Read(len(self.trace.reads), instruction.line, instruction.text,
                                     names[0][len("vgprGlobalReadAddr"):] if names else "",
                                     tuple(addresses), 4 * words, tuple(self.active)))
        for register in range(destination[1], destination[1] + words):
            self._store(register, [UNKNOWN] * LANES)

    def offset(self, instruction):
        """The value of ``offset:<integer>``, 0 without one. Any other modifier and a second offset are refused."""
        offset = 0
        for number, modifier in enumerate(instruction.modifiers):
            if number or not modifier.startswith("offset:"):
                raise TraceError("no model for the modifier %s" % modifier)
            offset = evaluate(modifier[len("offset:"):], {})
        return offset

    def data_path(self, instruction, destination):
        self.offset(instruction)
        if destination is None:
            return
        kind, first, count = instruction.operands[destination]
        registers = {"v": self.v, "acc": self.acc}.get(kind)
        if registers is None:
            raise TraceError("the destination is not a vector register")
        for register in range(first, first + count):
            registers[register] = [UNKNOWN if on else old for old, on in zip(registers[register], self.active)]

    def s_waitcnt(self, instruction):
        """Check that the operands are counts to wait for. The wait itself does nothing here."""
        if not instruction.operands or any(operand[0] != "imm" and (operand[0] != "word" or operand[1] == "off")
                                           for operand in instruction.operands):
            raise TraceError("s_waitcnt takes a count, lgkmcnt(n) or vmcnt(n)")

    # -- The run --

    def run(self, max_steps):
        instructions, trace = self.kernel.instructions, self.trace
        while self.pc != self.kernel.end and not trace.end:
            if self.pc >= len(instructions):
                raise TraceError("ran past the end of the text")
            if len(trace.lines) >= max_steps:
                raise TraceError("no end after %d instructions" % max_steps)
            instruction = self.current = instructions[self.pc]
            self.pc += 1
            trace.lines.append(instruction.line)
            trace.mnemonics[instruction.mnemonic] += 1
            try:
                if instruction.error:
                    raise TraceError(instruction.error)
                self.execute(instruction)
            except TraceError as error:
                raise TraceError("line %d: %s: %s" % (instruction.line, instruction.text, error)) from None
            except (IndexError, KeyError, TypeError, ValueError, ArithmeticError) as error:
                raise TraceError("line %d: %s: operands without a model (%s)"
                                 % (instruction.line, instruction.text, error)) from None
        trace.end = trace.end or "summation end"
        return trace

    def execute(self, instruction):
        name = instruction.mnemonic
        handler = _HANDLERS.get(name)
        if not handler and name not in DATA_PATH:
            raise TraceError("no model for %s" % name)
        if instruction.modifiers and not name.startswith(_TAKES_OFFSET):
            raise TraceError("no model for the modifier %s" % instruction.modifiers[0])
        return handler(self, instruction) if handler else self.data_path(instruction, DATA_PATH[name][0])


def _end(wave, instruction):
    wave.trace.end = "s_endpgm"


_HANDLERS = {name: (lambda wave, instruction: None) for name in NO_OPERATION}
_HANDLERS.update({name: _Wave.scalar_operation for name in _SCALAR})
_HANDLERS.update({name: _Wave.vector_operation for name in _VECTOR})
_HANDLERS.update({
    "s_waitcnt": _Wave.s_waitcnt,
    "s_mov_b64": _Wave.s_mov_b64,
    "s_cmov_b32": _Wave.s_cmov_b32,
    "s_cselect_b32": _Wave.s_cselect_b32,
    "s_or_saveexec_b64": lambda wave, instruction: wave.saveexec(instruction, operator.or_),
    "s_and_saveexec_b64": lambda wave, instruction: wave.saveexec(instruction, operator.and_),
    "s_getpc_b64": _Wave.s_getpc_b64,
    "s_setpc_b64": _Wave.s_setpc_b64,
    "s_bitcmp0_b32": lambda wave, instruction: wave.s_bitcmp(instruction, 0),
    "s_bitcmp1_b32": lambda wave, instruction: wave.s_bitcmp(instruction, 1),
    "s_endpgm": _end,
    "s_branch": lambda wave, instruction: wave.branch(instruction, None),
    "s_cbranch_scc0": lambda wave, instruction: wave.branch(instruction, lambda: wave.flag("scc") == 0),
    "s_cbranch_scc1": lambda wave, instruction: wave.branch(instruction, lambda: wave.flag("scc") == 1),
    "s_cbranch_vccz": lambda wave, instruction: wave.branch(instruction, lambda: wave.flag("vcc") == 0),
    "s_cbranch_vccnz": lambda wave, instruction: wave.branch(instruction, lambda: wave.flag("vcc") != 0),
    "s_cbranch_execz": lambda wave, instruction: wave.branch(instruction, lambda: wave.exec == 0),
    "s_cbranch_execnz": lambda wave, instruction: wave.branch(instruction, lambda: wave.exec != 0),
    "v_rcp_iflag_f32": lambda wave, instruction: wave.reciprocal(instruction, 32),
    "v_rcp_f64": lambda wave, instruction: wave.reciprocal(instruction, 64),
    "v_add_co_u32": lambda wave, instruction: wave.add_carry(instruction, 1, False),
    "v_addc_co_u32": lambda wave, instruction: wave.add_carry(instruction, 1, True),
    "v_sub_co_u32": lambda wave, instruction: wave.add_carry(instruction, -1, False),
    "v_subb_co_u32": lambda wave, instruction: wave.add_carry(instruction, -1, True),
    "v_cndmask_b32": _Wave.v_cndmask_b32,
    "v_readfirstlane_b32": _Wave.v_readfirstlane_b32,
    "v_readlane_b32": _Wave.v_readlane_b32,
    "v_cmp_eq_f32": lambda wave, instruction: wave.vector_compare(instruction, operator.eq, 32, False, False, _f32),
    "v_cmp_eq_f64": lambda wave, instruction: wave.vector_compare(instruction, operator.eq, 64, False, False, _f64),
})


def _family(method, *arguments):
    return lambda wave, instruction: method(wave, instruction, *arguments)


for _suffix, _words in _LOAD_WORDS.items():
    _HANDLERS["s_load_dword" + _suffix] = _family(_Wave.s_load, _words)
for _suffix in ("", "x2", "x4"):
    _HANDLERS["global_load_dword" + _suffix] = _family(_Wave.global_load, _LOAD_WORDS[_suffix])
for _type, (_bits, _is_signed) in _INTEGER_TYPES.items():
    for _name in ("lt", "eq", "le", "gt", "ne", "ge"):
        _HANDLERS["v_cmp_%s_%s" % (_name, _type)] = _family(
            _Wave.vector_compare, _COMPARISONS[_name], _bits, _is_signed, False)
        _HANDLERS["v_cmpx_%s_%s" % (_name, _type)] = _family(
            _Wave.vector_compare, _COMPARISONS[_name], _bits, _is_signed, True)
    for _name in {"i32": ("eq", "lg", "gt", "ge", "lt", "le"), "u32": ("eq", "lg", "gt", "ge", "lt", "le"),
                  "u64": ("eq", "lg")}.get(_type, ()):
        _HANDLERS["s_cmp_%s_%s" % (_name, _type)] = _family(
            _Wave.scalar_compare, _COMPARISONS[_name], _bits, _is_signed, False)
        if _bits == 32:
            _HANDLERS["s_cmpk_%s_%s" % (_name, _type)] = _family(
                _Wave.scalar_compare, _COMPARISONS[_name], _bits, _is_signed, True)

MODELLED = sorted(_HANDLERS)


def trace_wave(kernel, kernarg, work_group=0, wave=0, entry="symbol", kernarg_address=0x7F0000001000,
               memory=(), reciprocal="nearest", max_steps=1 << 21):
    """The ``Trace`` of one wave of ``kernel``, from its entry until the summation ends.

    ``kernarg`` is the kernel-argument block. ``memory`` is more memory a scalar load may read,
    as (address, bytes) pairs. ``work_group`` is the work-group id, an int for a grid of one
    dimension (how TensileLite launches) or (x, y, z). ``wave`` is the index of the wave in its
    work-group, which must be a whole number of waves. A wave starts as the kernel descriptor of
    the text asks. The address of the argument block is in the first user SGPRs, the work-group
    ids are behind the user SGPRs, the work-item id is in v0 and every lane is on. Every other
    register is UNKNOWN. The descriptor must keep denormals (float_denorm_mode 3), as the float
    instructions here do.

    ``entry`` is "symbol", the kernel's entry, or "preload", the entry of a loader that
    preloads the first arguments into SGPRs. Such a loader skips the first 256 bytes, which
    TensileLite fills up to ``Kernel.PRELOAD_ENTRY``.

    The trace ends at the first label that starts with ``Kernel.END_PREFIX``, behind which
    ``Kernel.reads_after_summation`` finds no way back to an operand read, or at s_endpgm.
    ``reciprocal`` is "nearest", "below" or "above", as ``_Wave.reciprocal`` describes.
    """
    if reciprocal not in ("nearest", "below", "above"):
        raise ValueError("reciprocal is 'nearest', 'below' or 'above'")
    if kernel.wave_size != LANES or kernel.work_items % LANES:
        raise TraceError("only a work-group of whole waves of %d lanes has a model" % LANES)
    if not 0 <= wave < kernel.waves:
        raise TraceError("the work-group has %d waves" % kernel.waves)
    problems = kernel.reads_after_summation()
    if problems:
        raise TraceError("an operand read can follow the end of the summation: %s" % "; ".join(problems))

    state = _Wave(kernel, kernarg, kernarg_address, memory, reciprocal)
    hsa = dict(kernel.hsa)
    if (hsa.pop("float_denorm_mode_32", None), hsa.pop("float_denorm_mode_16_64", None)) != (3, 3):
        raise TraceError("the kernel descriptor must set float_denorm_mode_32 and float_denorm_mode_16_64 to 3")
    if hsa.pop("user_sgpr_kernarg_segment_ptr", 0) != 1:
        raise TraceError("the kernel does not ask for the address of its arguments")
    state.s[0], state.s[1] = kernarg_address & M32, kernarg_address >> 32
    register = 2
    preload, first = hsa.pop("user_sgpr_kernarg_preload_length", 0), hsa.pop("user_sgpr_kernarg_preload_offset", 0)
    if entry == "preload":
        if not preload:
            raise TraceError("the kernel asks for no preloaded arguments")
        for word in range(preload):
            data = state.kernarg[4 * (first + word):4 * (first + word) + 4]
            state.s[register + word] = int.from_bytes(data, "little") if len(data) == 4 else UNKNOWN
    elif entry != "symbol":
        raise ValueError("entry is 'symbol' or 'preload'")
    register += preload
    if hsa.pop("user_sgpr_count", register) != register:
        raise TraceError("the user SGPRs are not the argument address and the preloaded arguments alone")
    ids = (work_group, 0, 0) if isinstance(work_group, int) else tuple(work_group)
    for axis, identifier in zip("xyz", ids):
        if hsa.pop("system_sgpr_workgroup_id_" + axis, 0):
            state.s[register] = identifier & M32
            register += 1
        elif identifier:
            raise TraceError("the kernel does not ask for the work-group id %s" % axis)
    if hsa.pop("system_vgpr_workitem_id", 0) != 0:
        raise TraceError("only the work-item id of the first dimension has a model")
    state.v[0] = [wave * LANES + lane for lane in range(LANES)]
    unmodelled = set(hsa) - _NO_LAUNCH_STATE
    if unmodelled:
        raise TraceError("no model for the launch state %s" % ", ".join(sorted(unmodelled)))

    start = kernel.name if entry == "symbol" else kernel.PRELOAD_ENTRY
    if start not in kernel.labels:
        raise TraceError("the text has no label %s" % start)
    state.pc = kernel.labels[start]
    return state.run(max_steps)
