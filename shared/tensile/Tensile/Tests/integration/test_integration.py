################################################################################
#
# Copyright (C) 2020-2022 Advanced Micro Devices, Inc. All rights reserved.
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
################################################################################

import os
import random
import shutil
import subprocess
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request

import pytest
from filelock import FileLock
from Tensile import ClientWriter, LibraryIO, Common
from Tensile.SolutionStructs import ProblemType, ProblemSizesMock

# 1. Call TensileCreateLibrary
# 2. Get client instance from ClientExecutable()
# 3. Write some problem types/sizes to ClientParameters with writeClientConfig()
# 4. Run client with small subset of GEMM problems
# $ pytest Tensile/Tests -m integration --capture=tee-sys --builddir /tmp/pytest

# TODO fix TensileCreateLibrary build configs:
#   --library-format=msgpack is currently known to fail
#   --short-file-names is currently known to fail

LOGIC_PREFIX = "projects/rocblas/library/src/blas3/Tensile/Logic/asm_full"
RAW_LOGIC_BASE_URL = (
    "https://raw.githubusercontent.com/ROCm/rocm-libraries/develop/" + LOGIC_PREFIX
)
TEST_DATA = {
    "pre_checkin": [
        "arcturus/arcturus_Cijk_Ailk_Bjlk_SB.yaml",
        "vega20/vega20_Cijk_Ailk_Bjlk_SB.yaml",
        "vega10/vega10_Cijk_Ailk_Bjlk_SB.yaml",
        "hip/hip_Cijk_Ailk_Bjlk_CB.yaml",
    ],
    "quick": [
        "arcturus/arcturus_Cijk_Ailk_Bjlk_SB.yaml",
        "vega20/vega20_Cijk_Ailk_Bjlk_SB.yaml",
        "vega10/vega10_Cijk_Ailk_Bjlk_SB.yaml",
    ],
}


def _findRepoRoot(startPath=None):
  path = os.path.abspath(startPath or __file__)
  # shared/tensile/Tensile/Tests/integration/test_integration.py -> monorepo root
  candidate = os.path.abspath(os.path.join(os.path.dirname(path), "..", "..", "..", "..", ".."))
  if os.path.isdir(os.path.join(candidate, *LOGIC_PREFIX.split("/"))) or os.path.exists(
      os.path.join(candidate, ".git")
  ):
    return candidate
  return None


def _readLogicFileFromWorktree(repoRoot, relPath):
  if not repoRoot:
    return None
  path = os.path.join(repoRoot, *LOGIC_PREFIX.split("/"), *relPath.split("/"))
  if not os.path.isfile(path):
    return None
  with open(path, "rb") as f:
    data = f.read()
  return data or None


def _readLogicFileFromGit(repoRoot, relPath):
  # Sparse CI checkouts omit projects/rocblas from the working tree while
  # keeping its blobs in the local git object store.
  if not repoRoot or not os.path.exists(os.path.join(repoRoot, ".git")):
    return None
  gitExe = shutil.which("git")
  if not gitExe:
    return None
  result = subprocess.run(
      [gitExe, "-C", repoRoot, "-c", "safe.directory=*", "show", f"HEAD:{LOGIC_PREFIX}/{relPath}"],
      stdout=subprocess.PIPE,
      stderr=subprocess.PIPE,
      check=False,
  )
  if result.returncode == 0 and result.stdout:
    return result.stdout
  return None


def _downloadLogicFile(relPath, baseUrl=RAW_LOGIC_BASE_URL, timeout=60, attempts=3):
  url = f"{baseUrl.rstrip('/')}/{relPath}"
  parsed = urllib.parse.urlparse(url)
  if parsed.scheme != "https" or not parsed.netloc:
    raise ValueError(f"Expected https URL for logic file download, got: {url}")

  req = urllib.request.Request(url, headers={"User-Agent": "tensile-integration-test"})
  lastError = None
  for attempt in range(attempts):
    try:
      with urllib.request.urlopen(req, timeout=timeout) as resp:  # nosec B310 # https scheme validated above
        data = resp.read()
      if not data:
        raise RuntimeError(f"Downloaded empty logic file from {url}")
      return data
    except urllib.error.HTTPError as err:
      lastError = err
      if err.code not in (429, 500, 502, 503, 504) or attempt + 1 == attempts:
        raise RuntimeError(f"Failed to download {url}: HTTP {err.code} {err.reason}") from err
    except urllib.error.URLError as err:
      lastError = err
      if attempt + 1 == attempts:
        raise RuntimeError(f"Failed to download {url}: {err.reason}") from err
    time.sleep(attempt + 1)
  raise RuntimeError(f"Failed to download {url}") from lastError


def _loadLogicFile(relPath, repoRoot, downloader=_downloadLogicFile):
  data = _readLogicFileFromWorktree(repoRoot, relPath)
  if data is not None:
    return data
  data = _readLogicFileFromGit(repoRoot, relPath)
  if data is not None:
    return data
  return downloader(relPath)


def populateLogicFiles(logicDir, repoRoot=None, loader=None):
  if repoRoot is None:
    repoRoot = _findRepoRoot()
  load = loader if loader is not None else (lambda relPath: _loadLogicFile(relPath, repoRoot))

  parentDir = os.path.dirname(os.path.abspath(logicDir))
  os.makedirs(parentDir, exist_ok=True)
  # Stage into a sibling directory and publish atomically so a failure never
  # leaves an empty logicDir that subsequent xdist workers treat as ready.
  stagingDir = tempfile.mkdtemp(prefix="logic_yaml_staging_", dir=parentDir)
  try:
    uniqueFiles = dict.fromkeys(f for files in TEST_DATA.values() for f in files)
    contents = {}
    for relPath in uniqueFiles:
      data = load(relPath)
      if not data:
        raise RuntimeError(f"Empty logic file content for {relPath}")
      contents[relPath] = data

    for schedule, files in TEST_DATA.items():
      scheduleDir = os.path.join(stagingDir, schedule)
      os.makedirs(scheduleDir, exist_ok=True)
      for relPath in files:
        dst = os.path.join(scheduleDir, os.path.basename(relPath))
        with open(dst, "wb") as f:
          f.write(contents[relPath])

    if os.path.exists(logicDir):
      shutil.rmtree(logicDir)
    os.replace(stagingDir, logicDir)
  except BaseException:
    shutil.rmtree(stagingDir, ignore_errors=True)
    raise


@pytest.fixture(scope="session")
def getLogicFileDir(tmp_path_factory, worker_id):

  if not worker_id or worker_id == "master":
    rootTmpDir = tmp_path_factory.getbasetemp()
    destDir = os.path.join(rootTmpDir, "logic_yaml")
    populateLogicFiles(destDir)
  else:
    rootTmpDir = tmp_path_factory.getbasetemp().parent
    destDir = os.path.join(rootTmpDir, "logic_yaml")
    lockPath = os.path.join(rootTmpDir, "get_logic.lock")

    with FileLock(lockPath):
      if not os.path.isdir(destDir):
        populateLogicFiles(destDir)

  return destDir

def isSkippedTest(testYamls, mergeFiles, libraryFormat, shortNames, legacyComponents):
  if testYamls == "pre_checkin":
    # for more extensive tests,
    # we run only on single combination of build params
    if (mergeFiles           == True
        and shortNames       == False
        and libraryFormat    == "yaml"
        and legacyComponents == False):
      return False
    else:
      return True
  elif testYamls == "quick":
    return False
  else:
    assert(False) # should've caught all params already

def str2bool(mergeFiles, shortNames, legacyComponents):
  return (True if mergeFiles=="mergeFiles" else False,
          True if shortNames=="shortNames" else False,
          True if legacyComponents=="legacyComponents" else False)

@pytest.mark.parametrize("testYamls",         ["quick", "pre_checkin"])
@pytest.mark.parametrize("mergeFiles",        ["mergeFiles", "noMergeFiles"])
@pytest.mark.parametrize("libraryFormat",     ["yaml", "msgpack"])
@pytest.mark.parametrize("shortNames",        ["shortNames", "noShortName"])
@pytest.mark.parametrize("legacyComponents",  ["legacyComponents", "noLegacyComponents"])
def test_integration(useGlobalParameters, builddir, getLogicFileDir,
                     testYamls, mergeFiles, libraryFormat, shortNames, legacyComponents):
  mergeFiles, shortNames, legacyComponents = str2bool(mergeFiles, shortNames, legacyComponents)

  if isSkippedTest(testYamls, mergeFiles, libraryFormat, shortNames, legacyComponents):
    pytest.skip("only run pre_checkin test in certain combo")

  logicFileDir = os.path.join(getLogicFileDir, testYamls)
  outputDir    = os.path.join(builddir, "lib")

  with useGlobalParameters(OutputPath=outputDir,
                           WorkingPath=outputDir,
                           MergeFiles=mergeFiles,
                           LibraryFormat=libraryFormat,
                           LegacyComponents=legacyComponents,
                           ShortNames=shortNames,
                           GenerateManifestAndExit=False
                           ):
    Common.ensurePath(outputDir)

    createLibraryScript = ClientWriter.getBuildClientLibraryScript(outputDir, logicFileDir)
    subprocess.run(createLibraryScript, cwd=outputDir, check=True)

    coList = []
    libList = []
    coExt = "co"
    libExt = "yaml" if libraryFormat == "yaml" else "dat"
    with open(os.path.join(outputDir,"library","TensileManifest.txt"), "r") as f:
      lines = f.read().split("\n")
      coList = [line for line in lines if coExt in line]
      libList = [line for line in lines if libExt in line]

    logicFiles = [os.path.join(logicFileDir, f) for f in os.listdir(logicFileDir) \
      if (os.path.isfile(os.path.join(logicFileDir, f)) and os.path.splitext(f)[1]==".yaml")]
    assert logicFiles, f"No logic YAML files found in {logicFileDir}"

    clientParametersPaths = []
    isaStr = "".join([str(e) for e in Common.globalParameters["CurrentISA"]])
    for logicFileName in logicFiles:
      (scheduleName, archName, problemType, _, exactLogic, newLibrary) = \
          LibraryIO.parseLibraryLogicFile(logicFileName)
      problemSizes = ProblemSizesMock(random.sample(exactLogic, min(len(exactLogic), 16))) # sample at most 16 problems
      if isaStr in archName:
        clientParametersPaths.append(ClientWriter.writeClientConfig(
                                      forBenchmark=False,
                                      solutions=None,
                                      problemSizes=problemSizes,
                                      stepName=str(ProblemType(problemType)),
                                      stepBaseDir=outputDir,
                                      newLibrary=newLibrary,
                                      configBase="ClientParameters_%s_%s"%(scheduleName, str(ProblemType(problemType))),
                                      codeObjectFiles=coList,
                                      tileAwareSelection=False,
                                      libraryFile=libList[0]))

    forBenchmark = False
    enableTileSelection = False
    returncode = ClientWriter.runClient(logicFileDir, forBenchmark, enableTileSelection, clientParametersPaths)

    assert(returncode == 0)
