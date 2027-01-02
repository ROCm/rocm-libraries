################################################################################
#
# Copyright (C) 2025 Advanced Micro Devices, Inc. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#
# SPDX-License-Identifier: MIT
################################################################################
import shutil
from os import environ
from os import name as os_name
from pathlib import Path
from re import IGNORECASE, MULTILINE, match, search, sub
from shlex import split
from struct import calcsize
from subprocess import DEVNULL, PIPE, STDOUT, CalledProcessError, check_output, run
from typing import List, Optional, Sequence, Union

from ..Common import SemanticVersion, print2
from ..Common.Architectures import codeObjectVersionFor, compilerTargetOf
from .Validators import validateToolchain

# One argv/envp slot, which execve charges against the same budget as the strings.
_POINTER_BYTES = calcsize("P")
# The kernel also stores the program name and rounds the stack it builds, neither
# of which is worth modelling; a page covers both.
_EXEC_ARG_MARGIN = 4096

def _invoke(args: List[str], desc: str=""):
  """Invokes a command with the provided arguments in a subprocess.
  Args:
      args: A list of arguments to pass to the subprocess.
      desc: A description of the subprocess invocation.
  Raises:
      RuntimeError: If the subprocess invocation fails.
  Return:
      subprocess output
  """
  print2(f"{desc}: {' '.join(args)}")
  try:
      out = check_output(args, stderr=STDOUT)
  except CalledProcessError as err:
      raise RuntimeError(
          f"Error with {desc}: {err.output}\n"
          f"Failed command: {' '.join(args)}"
      )
  return out


def driverJobs(args: List[str]) -> List[List[str]]:
    """The jobs (each a command line) the compiler driver command args would run (`-###`).

    Raises:
        CalledProcessError: If the driver rejects the command.
    """
    out = run(
        [*map(str, args), "-###"], stdin=DEVNULL, stdout=PIPE, stderr=STDOUT, check=True
    ).stdout.decode()
    return [split(line) for line in out.splitlines() if line.startswith(' "')]


def _getVersion(executable: str, versionFlag: str, regex: str) -> str:
    """Compute the version string of a toolchain component.

    Args:
        executable: The toolchain component to check the version of.
        versionFlag: The flag to pass to the executable to get the version.
        regex: pattern used to extract version string.
    Raises:
        RuntimeError: If querying executable for version fails.
    Return:
        Executable version
    """
    executable = validateToolchain(executable)
    args = f'"{executable}" "{versionFlag}"'
    try:
        output = run(args, stdout=PIPE, shell=True).stdout.decode().strip()
        match = search(regex, output, IGNORECASE)
        if match:
            result = match.group(1)
            return SemanticVersion(*[int(c.split("-")[0]) for c in result.split(".")[:3]])
        raise Exception(f"No version from {output} matches regex {regex}")
    except Exception as e:
        raise RuntimeError(f"Failed to get version when calling {args}: {e}")


_DEFAULT_ROCM_ROOT = Path("/opt/rocm")
_HIP_VERSION_PARTS = ("MAJOR", "MINOR", "PATCH")


def _parse_hip_version(version_str: str) -> SemanticVersion:
    version_match = match(r"^\s*(\d+)\.(\d+)\.(\d+)", version_str)
    if not version_match:
        raise RuntimeError(f"Invalid HIP version: {version_str!r}")
    return SemanticVersion(*(int(part) for part in version_match.groups()))


def _read_hip_build_version(path: Path) -> Optional[str]:
    """Read HIP_VERSION_MAJOR/MINOR/PATCH from a HIP metadata file."""
    try:
        contents = path.read_text()
    except OSError:
        return None

    values = []
    for part in _HIP_VERSION_PARTS:
        value = search(
            rf"^\s*(?:#define\s+)?HIP_VERSION_{part}(?:\s*=\s*|\s+)(\d+)",
            contents,
            MULTILINE,
        )
        if not value:
            raise RuntimeError(f"Invalid HIP version file: {path}")
        values.append(value.group(1))
    return ".".join(values)


def _read_version_from_root(root: Path) -> Optional[str]:
    """Read the HIP build version from HIP metadata files only.

    Reads share/hip/version and include/hip/hip_version.h, which contain the
    HIP build version including the patch/build number used for feature gating.
    The ROCm release file (.info/version) is intentionally excluded — it contains
    only the release version and silently drops the build number, which can cause
    incorrect feature detection when patch-level thresholds are checked.
    """
    for relative_path in (Path("share/hip/version"), Path("include/hip/hip_version.h")):
        version_str = _read_hip_build_version(root / relative_path)
        if version_str:
            return version_str
    return None


def get_rocm_version() -> SemanticVersion:
    """Compute the HIP build version used by the selected ROCm toolchain.

    Reads ROCM_VERSION (set by CMake from hip_VERSION) first. Standalone
    discovery prefers HIP's build-version metadata over the ROCm release file.

    Note: Python ROCm SDK (pip) version detection is intentionally omitted here;
    it will be handled by PR #11023 with proper feature-gating once the
    infrastructure is in place.

    Raises:
        RuntimeError: If the version cannot be determined or parsed.
    Return:
        HIP build SemanticVersion
    """
    version_str = environ.get("ROCM_VERSION")
    if version_str:
        return _parse_hip_version(version_str)

    for root in (environ.get("ROCM_PATH"), environ.get("HIP_PATH"), _DEFAULT_ROCM_ROOT):
        if root:
            version_str = _read_version_from_root(Path(root))
            if version_str:
                return _parse_hip_version(version_str)

    for exe in ("amdclang++", "rocm-smi", "amd-smi"):
        exe_path = shutil.which(exe)
        if not exe_path:
            continue
        candidate = Path(exe_path).resolve().parent
        for _ in range(5):
            version_str = _read_version_from_root(candidate)
            if version_str:
                return _parse_hip_version(version_str)
            parent = candidate.parent
            if parent == candidate:
                break
            candidate = parent

    raise RuntimeError(
        "Failed to get ROCm version from ROCM_VERSION, ROCM_PATH, HIP_PATH, "
        "/opt/rocm, or a PATH-derived ROCm root"
    )


class Component:
    """A class used to represent a ROCm toolchain component such as clang++"""

    _rocm_version = get_rocm_version()

    def __init__(self, component_path: Path, version_flag: str="--version", version_regex: str=r"version\s+([\d.]+)"):
        self._version = _getVersion(str(component_path), version_flag, version_regex)
        self._component_path = component_path

    def __str__(self):
        result = f"ROCm {Component._rocm_version.major}.{Component._rocm_version.minor}.{Component._rocm_version.patch} "
        result += f"Component path: {self._component_path} version: {self._version.major}.{self._version.minor}.{self._version.patch}"
        return result

    @property
    def path(self):
        return self._component_path

    @property
    def version(self):
        return self._version

    @property
    def rocm_version(self):
        return Component._rocm_version


class Assembler(Component):
    """
    ROCm assembler class used to build objects from assembly source files.

    ...

    Attributes
    ----------
    version : str
        the version of the component
    rocm_version : str
        the ROCm version
    path : str
        path to assembler

    Methods
    -------
    __call__(self, targetGfx: str, wavefrontSize: int, debug: bool, srcPath: str, destPath: str)
        Invokes the assembler on the provided arguments
    """

    def __init__(self, component_path: Path, co_version: str, debug: bool=False):
        """Constructs an instance of an Assembler.

        Args:
            assembler_path: The path to the assember.
            co_version: The code object version to use, raised per target to
                that architecture's minimum (codeObjectVersionFor).
        """

        super(Assembler, self).__init__(component_path)
        self._code_object_version = co_version

        self._default_args = [
            *split(environ.get('Tensile_ASM_COMPILER_LAUNCHER', '')),
            str(component_path),
            "-x", "assembler",
            "--target=amdgcn-amd-amdhsa",
            "-g" if debug else "",
            f"-mcode-object-version={co_version}",
            "-c",
        ]

    @staticmethod
    def _retargetedAssembly(targetGfx: str, src: str) -> str:
        """src with its .amdgcn_target and amdhsa.target naming targetGfx."""
        target = f"amdgcn-amd-amdhsa--{targetGfx}"
        # The processor is the whole hyphenated name: a stepping (gfx1250-strict)
        # or a generic (gfx9-4-generic) must be replaced as one token, or a source
        # already naming the stepping gains its suffix twice. Only the `:feature`
        # tail is carried over.
        processor = r'gfx[0-9a-fA-F]+(?:-[0-9A-Za-z]+)*'
        updated = sub(
            rf'(\.amdgcn_target\s+")amdgcn-amd-amdhsa--{processor}([^"]*")',
            rf'\1{target}\2',
            src,
        )
        return sub(
            rf'(amdhsa\.target:\s*)amdgcn-amd-amdhsa--{processor}([^\s]*)',
            rf'\1{target}\2',
            updated,
        )

    @staticmethod
    def _retargetAssemblySource(targetGfx: str, srcPath: str):
        path = Path(srcPath)
        try:
            src = path.read_text()
        except (UnicodeDecodeError, OSError):
            # Opportunistic rewrite: a source that can't be read here (missing,
            # unreadable, not text) is left alone -- the assembler invocation
            # right after this will raise its own clear error if srcPath is
            # genuinely bad, rather than a confusing traceback from this helper.
            return

        updated = Assembler._retargetedAssembly(targetGfx, src)
        if updated != src:
            print2(f"Retargeting assembly source {path.name} to {targetGfx}")
            path.write_text(updated)

    @staticmethod
    def _checkCodeObjectVersion(srcPath: str, coVersion: str):
        """Refuse a source that declares an older code object version than ``coVersion``.

        An older ``.amdhsa_code_object_version`` directive overrides the flag, and
        ld.lld refuses to link objects of different versions. Older metadata
        assembles cleanly, but comgr reads only the notes whose amdhsa.version
        matches the first one in a code object, so the kernel goes missing at load.
        """
        try:
            src = Path(srcPath).read_text()
        except (UnicodeDecodeError, OSError):
            return
        directive = search(r"^\s*\.amdhsa_code_object_version\s+(\d+)", src, MULTILINE)
        if directive and int(directive.group(1)) < int(coVersion):
            raise RuntimeError(
                f"{srcPath} sets .amdhsa_code_object_version {directive.group(1)}, "
                f"but its target needs code object v{coVersion} or later")
        metadata = search(
            r"amdhsa\.version:\s*(?:\[\s*1\s*,\s*(\d+)\s*\]|\n\s*-\s*1\s*\n\s*-\s*(\d+))", src)
        minor = metadata and (metadata.group(1) or metadata.group(2))
        if minor is not None and int(coVersion) >= 5 and int(minor) < 2:
            raise RuntimeError(
                f"{srcPath} declares amdhsa.version [1, {minor}] (code object v4 or older), "
                f"but its target needs code object v{coVersion}: use [1, 2]")

    def __call__(self, targetGfx: str, wavefrontSize: int, srcPath: str, destPath: str):
        """Assemble an assembly source file into an object file.
        Args:
            targetGfx: The target GPU gfx architecture.
            wavefrontSize: The wavefront size to use.
            debug: add debug flags if True.
            srcPath: The path to the assembly source file.
            destPath: The destination path for the generated object file.
        """
        targetGfx = compilerTargetOf(targetGfx, self.path)
        self._retargetAssemblySource(targetGfx, srcPath)
        args = self._default_args
        coVersion = codeObjectVersionFor(self._code_object_version, targetGfx)
        if coVersion != self._code_object_version:
            self._checkCodeObjectVersion(srcPath, coVersion)
            # The last -mcode-object-version wins.
            args = args + [f"-mcode-object-version={coVersion}"]
        # Enable true16 on all gfx11*/gfx12* (NoSDWA); gfx10* stays fake16.
        if targetGfx.startswith(("gfx11", "gfx12")):
            args = args + ["-Xclangas", "-target-feature", "-Xclangas", "+real-true16"]
        args = [
            *args,
            f"-mcpu={targetGfx}",
            "-mwavefrontsize64" if wavefrontSize == 64 else "-mno-wavefrontsize64",
            srcPath,
            "-o",
            destPath
        ]
        return _invoke(args, "Assembling assembly source code into object file (.s -> .o)")

    @property
    def code_object_version(self):
        return self._code_object_version

class Compiler(Component):
    """
    ROCm compiler class used to build objects from C++ source files.

    ...

    Attributes
    ----------
    version : str
        the version of the component
    rocm_version : str
        the ROCm version
    path : str
        path to compiler
    launcher : List[str]
        the Tensile_CXX_COMPILER_LAUNCHER command the compiler runs under (empty if none)
    save_temps : bool
        whether compiles keep their intermediate files (--save-temps)

    Methods
    -------
    __call__(self, include_path: str, target_list: List[str], srcPath: str, destPath: str,
             pch_path: Optional[str]=None):
        Invokes the compiler on the provided arguments, with a precompiled header if given
    compileArgs(self, include_path: str, target_list: List[str], srcPath: str, destPath: str,
                pch_path: Optional[str]=None):
        The command __call__ runs
    pchArgs(self, target_list: List[str], preprocess: bool=False):
        The command that builds or preprocesses the PCH source from stdin to stdout
    buildPch(self, target_list: List[str], source: bytes, pchPath: Union[Path, str]):
        Builds a precompiled header of source for target_list into pchPath
    """

    def __init__(self, compiler_path: Path, build_id_kind: str, asan_build: bool=False, save_temps: bool=False):
        """Constructs an instance of a Compiler."""
        super(Compiler, self).__init__(compiler_path)

        self.launcher = split(environ.get("Tensile_CXX_COMPILER_LAUNCHER", ""))
        self.save_temps = save_temps
        self.default_args = [
            *self.launcher,
             compiler_path,
            "-D__HIP_HCC_COMPAT_MODE__=1",
            "--offload-device-only",
            "-x", "hip", "-O3",
            "-Xoffload-linker", f"--build-id={build_id_kind}",
            "-std=c++20",
        ]

        if asan_build:
            self.default_args.extend(["-fsanitize=address", "-shared-libasan", "-fuse-ld=lld"])
        if save_temps:
            self.default_args.append("--save-temps")
        if os_name == "nt":                                                    # should we use fPIIC on all arches?
            self.default_args.extend(["-fms-extensions", "-fms-compatibility", "-fPIC", "-Wno-deprecated-declarations"])
            bin_dir = Path(compiler_path).parent
            # Python SDK launchers under Scripts handle SDK discovery themselves.
            if bin_dir.name.lower() == "bin":
                tool_root = bin_dir.parent
                if tool_root.name.lower() == "llvm" and tool_root.parent.name.lower() == "lib":
                    # Pin the staged HIP headers without overriding clang's
                    # independent search for a complete device library.
                    sdk_root = tool_root.parent.parent
                    if (sdk_root / "include" / "hip" / "hip_runtime.h").is_file():
                        self.default_args.append(f"--hip-path={sdk_root}")
                else:
                    self.default_args.append(f"--rocm-path={tool_root}")


    def _targetArgs(self, target_list: List[str]) -> List[str]:
        return [f"--offload-arch={compilerTargetOf(gfx, self.path)}" for gfx in target_list]

    def pchArgs(self, target_list: List[str], *, preprocess: bool=False,
                include_path: Optional[str]=None) -> List[str]:
        """The command that builds or preprocesses the PCH source from stdin to stdout.

        The same arguments as a compile for target_list, minus the files: clang refuses a
        PCH built with another target, -O or -std, and silently keeps a -D the PCH was built
        with in a compile that does not define it.

        Preprocessing retains macro definitions as well as expanded header contents, so the
        cache can detect changed header lookup and macros that affect the later helper source.
        """
        includeArgs = [] if include_path is None else ["-I", include_path]
        actionArgs = ["-E", "-dD"] if preprocess else [
            "-fpch-instantiate-templates", "-Xclang", "-emit-pch", "-fsyntax-only"
        ]
        return [
            *(self.default_args), *includeArgs, *self._targetArgs(target_list), *actionArgs, "-"
        ]

    def buildPch(self, target_list: List[str], source: bytes, pchPath: Union[Path, str],
                 *, include_path: Optional[str]=None):
        """Builds a precompiled header of source for target_list into pchPath.

        Raises:
            RuntimeError: If building the precompiled header fails.
        """
        args = self.pchArgs(target_list, include_path=include_path)
        desc = "Building the HIP header precompiled header (.h -> .pch)"
        print2(f"{desc}: {' '.join(map(str, args))}")
        with open(pchPath, "wb") as pch:
            result = run(args, input=source, stdout=pch, stderr=PIPE)
        if result.returncode != 0:
            raise RuntimeError(
                f"Error with {desc}: {result.stderr}\n"
                f"Failed command: {' '.join(map(str, args))}"
            )

    def compileArgs(self, include_path: str, target_list: List[str], srcPath: str, destPath: str,
                    pch_path: Optional[str]=None, deviceLinkInputs: Sequence[str]=()) -> List[str]:
        """The command that compiles a source file into an object file (see __call__)."""
        pchFlags = [] if pch_path is None else ["-include-pch", str(pch_path)]
        linkFlags = [flag for obj in deviceLinkInputs for flag in ("-Xoffload-linker", obj)]
        return [
            *(self.default_args), "-I", include_path, *self._targetArgs(target_list), *pchFlags,
            *linkFlags, srcPath, "-c", "-o", destPath
        ]

    def __call__(self, include_path: str, target_list: List[str], srcPath: str, destPath: str,
                 pch_path: Optional[str]=None, deviceLinkInputs: Sequence[str]=()):
        """Compiles a source file into an object file.

        Args:
            include_path: Path appened to "-I" to directory with required include files.
            target_list: List of offload architectures of the form gfxXYZ e.g. gfx942.
            sercPath: The path to the source file.
            destPath: Path to the object file output during compilation.
            pch_path: A precompiled header from buildPch for the same target_list to compile
                with, or None. Clang does not check the modification times of the system
                headers in it: HelperKernelPch keys the PCH on their preprocessed contents.
            deviceLinkInputs: Device objects linked into the code object of every
                target in target_list; pass one target when they are target specific.
        Raises:
            RuntimeError: If the compilation command fails.
        """
        args = self.compileArgs(include_path, target_list, srcPath, destPath, pch_path,
                                deviceLinkInputs)
        return _invoke(args, f"Compiling HIP source kernels into objects (.cpp -> .o)")

    def assemble(self, target: str, srcPath: str, destPath: str):
        """Assembles an AMDGPU assembly file into a device object for target (gfxXYZ).

        A source shared by the architectures of one ISA names one of them; for another
        (a stepping, as gfx1250-strict), a copy naming target is assembled, written
        next to destPath, as the GEMM kernels are retargeted (Assembler)."""
        mcpu = compilerTargetOf(target, self.path)
        src = Path(srcPath).read_text()
        retargeted = Assembler._retargetedAssembly(mcpu, src)
        if retargeted != src:
            srcPath = str(Path(destPath).with_suffix(".s"))
            Path(srcPath).write_text(retargeted)
        args = [
            *split(environ.get("Tensile_CXX_COMPILER_LAUNCHER", "")), self.path,
            "-x", "assembler", "-target", "amdgcn-amd-amdhsa",
            f"-mcpu={mcpu}", "-c", srcPath, "-o", destPath,
        ]
        return _invoke(args, "Assembling helper kernels (.s -> .o)")


class Bundler(Component):
    """
    ROCm bundler class used to unbundle objects into code object files.

    ...

    Attributes
    ----------
    version : str
        the version of the component
    rocm_version : str
        the ROCm version
    Methods
    -------
    __call__(self, targetGfx: str, wavefrontSize: int, debug: bool, srcPath: str, destPath: str)
        Invokes the assembler on the provided arguments
    def targets(self, objFile: str):
      returns a list of target triple strings of the form amdgcn-amd--gfx942
    def compress(self, srcPath: str, destPath: str, target: str):
        Compresses a code object file using the provided bundler.
    """

    def __init__(self, bundler_path: Path):
        """Constructs an instance of a Bunder."""
        super(Bundler, self).__init__(bundler_path)

    def targets(self, objFile: str):
        """returns a list of target triple strings of the form amdgcn-amd--gfx942"""
        args = [self._component_path, "--type=o", f"--input={objFile}", "-list"]
        return _invoke(args, f"Listing target triples in object file").decode().split("\n")

    def compress(self, srcPath: str, destPath: str, target: str):
        """Compresses a code object file using the provided bundler.

        Args:
            srcPath: The source path of the code object file to be compressed.
            destPath: The destination path for the compressed code object file.
            target: The compiler target to tag the bundle entry with. This is the
                stepping's own name where one was asked for, not the ISA-derived
                name, since the runtime unbundles by matching the agent's target.

        Raises:
            RuntimeError: If compressing the code object file fails.
        """
        devnull = "/dev/null" if os_name != "nt" else "NUL"
        args = [
            self._component_path,
            "--compress",
            "--type=o",
            "--bundle-align=4096",
            f"--targets=host-x86_64-unknown-linux-gnu,hipv4-amdgcn-amd-amdhsa-unknown-{target}",
            f"--input={devnull}",
            f"--input={srcPath}",
            f"--output={destPath}",
        ]

        return _invoke(args, "Bundling/compressing code object file (.co -> .co)")

    def __call__(self, target: str, srcPath: str, destPath: str):
        """Unbundles source code object files using the Clang Offload Bundler.
        Args:
            target: The target triple, see https://llvm.org/docs/AMDGPUUsage.html#target-triples.
            srcPath: The path to the input object file.
            destPath: The path to the unbundled code object.
        Raises:
            RuntimeError: If unbundling the source code object file fails.
        """
        args = [
            self._component_path,
            "--type=o",
            f"--targets={target}",
            f"--input={srcPath}",
            f"--output={destPath}",
            "--unbundle",
        ]
        return _invoke(args, f"Unbundling source code object file")


class Linker(Component):
    """
    ROCm Linker class used to link objects into code object files.

    ...

    Attributes
    ----------
    version : str
        the version of the component
    rocm_version : str
        the ROCm version
    Methods
    -------
    __call__(self, srcPaths: List[str], destPath: str):
        Invokes the linker on the provided arguments
    """

    def __init__(self, linker_path: Path, build_id_kind: str):
        """Constructs an instance of a Linker."""
        super(Linker, self).__init__(linker_path)
        self.default_args = [
                self._component_path,
                "--target=amdgcn-amd-amdhsa",
                "-Xlinker", f"--build-id={build_id_kind}",
        ]

    def _response_file_args(
        self, srcPaths: List[str], destPath: str, extraArgs: Optional[List[str]] = None
    ) -> List[str]:
        """
        Create a response file and return the arguments to pass to the linker.

        Since it is possible for the character limit of the operating system to be exceeded
        when invoking the linker, LLVM allows the provision of arguments via a "response file"
        Reference: https://llvm.org/docs/CommandLine.html#response-files

        Named after the code object it describes, and so written beside it rather
        than into the working directory: two builds covering architectures that
        share an ISA run at once from one directory, and a shared name lets one
        link the other's objects into its own code object, silently.
        """
        responsePath = Path(destPath).with_name(Path(destPath).name + ".linker_args")
        with open(responsePath, "wt") as file:
            file.write(" ".join(srcPaths).replace('\\', '\\\\') if os_name == "nt" else " ".join(srcPaths))
        return [*(self.default_args), *(extraArgs or []), "-o", destPath, f"@{responsePath}"]

    def _use_response_file(self, args: List[str]) -> bool:
        """
        Determine if a response file should be used for the linker arguments.

        On Windows: always use response file due to 8191 char limit
        On Unix: check against what execve actually charges, which is the argv
        strings PLUS the environment PLUS one pointer per entry of both -- see
        `bprm_stack_limits` in the kernel's fs/exec.c. `SC_ARG_MAX` is that whole
        budget, not the argv share of it, and it is not simply the stack rlimit
        over four: an unlimited stack reports the kernel's own _STK_LIM clamp
        (6 MiB), which moves the threshold rather than removing it.
        """
        if os_name == "nt":
            return True
        from os import sysconf
        strings = sum(len(arg) + 1 for arg in args)
        strings += sum(len(key) + len(value) + 2 for key, value in environ.items())
        # argv and envp each carry a NULL terminator alongside their entries.
        pointers = (len(args) + len(environ) + 2) * _POINTER_BYTES
        return strings + pointers + _EXEC_ARG_MARGIN >= sysconf("SC_ARG_MAX")

    def __call__(self, srcPaths: List[str], destPath: str, threads: Optional[int] = None):
        """
        Links object files into a code object file.

        Args:
            srcPaths: A list of paths to object files.
            destPath: A destination path for the generated code object file.
            threads: Number of threads ld.lld may use. When None, it uses every
                hardware thread.
        Raises:
            RuntimeError: If linker invocation fails.
        """
        extraArgs = ["-Xlinker", f"--threads={threads}"] if threads else []
        args = [*(self.default_args), *extraArgs, *srcPaths, "-o", destPath]
        if self._use_response_file(args):
            args = self._response_file_args(srcPaths, destPath, extraArgs)
        return _invoke(args, "Linking assembly object files into code object (*.o -> .co)")


# class DeviceEnumerator(Component):
#     """
#     ROCm amdgpu-arch or rocm_agent_enumerator class used to inspect system for current architecture.

#     ...

#     Attributes
#     ----------
#     version : str
#         the version of the component
#     rocm_version : str
#         the ROCm version
#     path : str
#         path to component

#     Methods
#     -------
#     __call__(self)
#         Invokes component.
#     """
#     def __init__(self, component_path: Path):
#         """Constructs instance of SystemInterogator.

#         Args:
#             component_path: The path to amdgpu-arch or rocm_agent_enumeraor.
#         """
#         super(Assembler, self).__init__(component_path)
#         self._default_args = [str(component_path)]

#     def __call__(self):
#         """Run component without args to detect system settings."""

#         return _invoke(self._default_args, "running system inspection")
