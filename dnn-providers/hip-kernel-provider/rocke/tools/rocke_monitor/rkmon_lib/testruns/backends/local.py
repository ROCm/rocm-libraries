# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The `local` backend: test-run jobs on the monitor's own host, as PR code in PR runners' slots.

- Its jobs are detached jobs of kind JOB_KIND (plugin.JOB_KIND; rkmon_lib/jobs.py, one of its PR-code kinds), each named
  `<backend>.<run name>`. The job's script (`wrapper`) takes a slot (prcode's `prslot`), hands the job its script, the
  preflight's input and script.HANDED, runs the job script as PR code (`prc`) with its work folder and private folder
  in the slot's `build` and its output and record in the slot's `out`, then copies the output and the record into the
  job's folder of the monitor's (DEST, `prr`), and the artifacts the job script moved out of the output
  (script.ARTIFACTS) into the run's staging folder, never into DEST. Freeing the slot deletes the work folder.
- `slots` (default 1): at most that many of its jobs hold a place at once (`busy`); a job past them waits.
- Environments: a `host` base, `installed` trees, and a Python layer in `storage.envs` (default: WORK_ROOT/envs, one
  folder `<component>-<pin>`; `prune` keeps a folder whose pin is in KEEP). It gives no placement fields, no machine
  of its own, and no tree at `owner: administrator`. Its preparation of a Python layer belongs to the preparation
  step; `prepare` refuses one.
- Staging, under WORK_ROOT/stage/<run id>/: `tree`, the shallow repository (trees.shallow; for review the merge
  commit of the head into the base, trees.merge_commit), `base_tree` (trees.unpack) when asked, `artifacts/<job
  name>`, the artifacts each try kept, and `outputs/<job>`, the collected outputs a job reads with their tries'
  artifacts (a sharded job's with one folder per shard). `release` removes the run's folder when the run ended.
"""

from __future__ import annotations

import json
import math
import os
import pathlib
import shlex
import shutil

from ... import jobs, paths, prcode
from .. import plugin, script, trees
from . import Backend

JOB_KIND = plugin.JOB_KIND
KINDS = ("host", "tree", "python")
LATE_MIN = 10  # the detached job's own time limit past the job's limit and grace, twice with a flaky rerun


class Local(Backend):
    TYPE = "local"

    def __init__(
        self,
        name: str,
        settings: dict,
        *,
        store,
        repo,
        work_root,
        package_root=paths.PACKAGE,
    ):
        super().__init__(name, settings)
        self.store, self.repo = store, str(repo)
        self.work_root = pathlib.Path(work_root)
        self.package_root = pathlib.Path(package_root)
        storage = self.settings.get("storage") or {}
        self.envs = str(storage.get("envs") or self.work_root / "envs")

    def describe(self) -> dict:
        return {
            "kinds": list(KINDS),
            "exclusive_machine": False,
            "placement_fields": [],
            "max_job_minutes": None,
            "slots": int(self.settings.get("slots") or 1),
            "storage": [self.envs],
        }

    def _metas(self) -> list:
        out = []
        folder = self.store.dir / "jobs"
        for p in (
            sorted(folder.glob(f"{JOB_KIND}-{self.name}.*")) if folder.exists() else []
        ):
            try:
                meta = json.loads((p / "meta.json").read_text())
            except (OSError, ValueError):
                continue
            if meta.get("kind") == JOB_KIND and str(meta.get("name", "")).startswith(
                f"{self.name}."
            ):
                out.append(meta)
        return out

    def busy(self) -> int:
        return sum(
            1
            for m in self._metas()
            if jobs.status(self.store, m) in ("running", "timeout")
        )

    def stage(self, job: dict, files: dict) -> dict:
        root = self.work_root / "stage" / str(job["run_id"])
        root.mkdir(parents=True, exist_ok=True)
        shas = job["shas"]
        out = {
            "tree": str(root / "tree"),
            "base_tree": None,
            "outputs": {},
            "artifacts": str(root / "artifacts"),
        }
        out["merge"] = shas.get("merge")
        if not (root / "tree" / ".git").exists():
            if shas.get("head"):
                out["merge"] = trees.merge_commit(self.repo, shas["base"], shas["head"])
                commits, checkout = [shas["base"], out["merge"]], out["merge"]
            else:
                commits, checkout = [shas["base"]], shas["base"]
            trees.shallow(self.repo, out["tree"], commits, checkout)
        elif shas.get("head") and not out["merge"]:
            out["merge"] = trees.merge_commit(self.repo, shas["base"], shas["head"])
        if files.get("base_tree"):
            out["base_tree"] = str(root / "base_tree")
            if not os.path.isdir(out["base_tree"]):
                trees.unpack(self.repo, shas["base"], out["base_tree"])
        (root / "outputs").mkdir(exist_ok=True)
        for name, sources in sorted((files.get("outputs") or {}).items()):
            dest = root / "outputs" / name
            out["outputs"][name] = str(dest)
            if dest.exists():
                continue
            present = [
                (sub, src, root / "artifacts" / str(name))
                for sub, src, name in sources
                if os.path.isdir(src)
            ]
            if not present:
                continue
            why = prcode.tree(str(dest))
            if why:
                raise ValueError(why)
            for sub, src, kept in present:
                into = dest / sub if sub else dest
                shutil.copytree(src, into, dirs_exist_ok=True)
                if kept.is_dir():
                    shutil.copytree(kept, into, dirs_exist_ok=True)
        return out

    def wrapper(self, dest, kept=None) -> str:
        """The detached job's script: the job script run as PR code in a slot, its output and record copied to DEST,
        its artifacts to KEPT (none kept without it)."""
        q = shlex.quote
        d = pathlib.Path(dest)
        return "\n".join(
            [
                prcode.shell(self.package_root),
                "prslot || exit 3",
                f"prin {q(str(d / 'job.sh'))} job.sh || exit 3",
                f"prin {q(str(d / 'check_input.json'))} check_input.json || exit 3",
                *[
                    f"prin {q(path)} {q(name)} || exit 3"
                    for name, path in script.HANDED.items()
                ],
                'prc bash "$SI/job.sh" "$SB/work" "$SO/output" "$SO/record" "$SI" "$SB/private"',
                f"prr output {q(str(d / 'output'))}",
                f"prr record {q(str(d / 'record'))}",
                *([f"prr {script.ARTIFACTS} {q(str(kept))}"] if kept else []),
            ]
        )

    def submit(self, spec: dict, avoid=(), exclusive: bool = False):
        if exclusive:
            raise ValueError(
                f"{self.name}: the local backend gives no machine of its own"
            )
        if self.busy() >= self.describe()["slots"]:
            return None
        dest = pathlib.Path(spec["dest"])
        dest.mkdir(parents=True, exist_ok=False)
        (dest / "job.sh").write_text(script.write(spec))
        (dest / "check_input.json").write_text(json.dumps(spec["check_input"]))
        staged = spec.get("staged") or {}
        env = prcode.with_trees(
            {}, *[t for t in (staged.get("tree"), staged.get("base_tree")) if t]
        )
        limit_s = (int(spec["limit_s"]) + int(spec.get("grace_s", script.GRACE_S))) * (
            2 if spec.get("rerun") else 1
        )
        meta = jobs.start(
            self.store,
            JOB_KIND,
            f"{self.name}.{spec['name']}",
            self.wrapper(dest, self._kept(spec)),
            timeout_min=math.ceil(limit_s / 60) + LATE_MIN,
            env=env,
            writes=[str(dest)],
        )
        return {"backend": self.name, "job": meta, "dest": str(dest)}

    def _kept(self, spec: dict):
        """Where SPEC's artifacts are kept: its job name's folder in the run's staging folder; None with none."""
        folder = (spec.get("staged") or {}).get("artifacts")
        if not spec.get("artifacts") or not folder:
            return None
        return os.path.join(folder, str(spec["name"]))

    def release(self, run_id: str) -> None:
        shutil.rmtree(self.work_root / "stage" / str(run_id), ignore_errors=True)

    def poll(self, handles: list) -> list:
        out = []
        for h in handles:
            st = jobs.status(self.store, h["job"])
            if st == "timeout":
                jobs.kill(self.store, h["job"])
                out.append({"state": "done", "node": None, "lost": True})
            elif st == "running":
                out.append({"state": "running", "node": None, "lost": False})
            else:
                out.append(
                    {"state": "done", "node": None, "lost": st in ("lost", "none")}
                )
        return out

    def cancel(self, handle: dict) -> None:
        jobs.kill(self.store, handle["job"])

    def list_ours(self) -> list:
        return [
            {"backend": self.name, "job": m, "dest": (m.get("writes") or [""])[0]}
            for m in self._metas()
            if jobs.status(self.store, m) in ("running", "timeout")
        ]

    def collect(self, handle: dict) -> str:
        return handle["dest"]

    def prepared(self, component: dict, pin) -> str | None:
        if component.get("kind") != "python" or not pin:
            return None
        return os.path.join(self.envs, f"{component.get('name')}-{pin}")

    def prepare(self, component: dict, pin) -> str | None:
        kind = component.get("kind")
        source = component.get("source")
        if kind == "host" or (
            kind == "tree" and isinstance(source, dict) and "installed" in source
        ):
            return None
        raise ValueError(
            f"{component.get('name')}: the local backend prepares no {kind} component here"
        )

    def prune(self, keep) -> list:
        ends = tuple(f"-{k}" for k in keep)
        gone = []
        if os.path.isdir(self.envs):
            for name in sorted(os.listdir(self.envs)):
                if not name.endswith(ends):
                    shutil.rmtree(os.path.join(self.envs, name), ignore_errors=True)
                    gone.append(os.path.join(self.envs, name))
        return gone


BACKEND = Local
