# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Resolve a zero-shot request against the libraries a zero-shot build can generate."""

import re

from ..advisor import models, problem_words, spec
from ..advisor.zeroshot import always_on, coverage, driver, oracle, shapes

# The ProblemType field a request field states. A support check or an optional epilogue
# attachment alone cannot satisfy one.
PROBLEM_FIELDS = {
    **problem_words.SPEC_FLAGS,
    **problem_words.PROBLEM_FLAGS,
    **problem_words.LAYOUT_FLAGS,
    **problem_words.MX_PARAMS,
    "scale_ab_mode": "UseScaleAB",
    "bias_source": "BiasSrc",
    "activation_type": "ActivationType",
}
UNUSED = {
    "max_kernels": "the selection check sets the kernel count, with no kernel cap",
    "target_efficiency": "the selection check has fixed throughput-loss limits",
    "time_budget_s": "the build takes no time budget from the caller",
    "efficiency_reference": "the selection check compares against the generated kernels",
    "backend": "the build ranks kernels with Origami's model of the runtime's kernel selection",
    "compute_units": "the device profile supplies the CU count",
    "hardware": "the build uses the architecture's device profile",
    "problems": "the build samples its own M, N, K and batch sizes",
    # Stated in a wording no request field holds (spec.Request.stated).
    "duration": "the build takes no time budget from the caller",
    "kernel_count": "the selection check sets the kernel count, with no kernel cap",
    "dimensions": "the build samples its own M, N, K and batch sizes",
    **dict.fromkeys(
        problem_words.TYPE_KEYS, "a type needs a value in a_type, b_type, d_type or compute_type"
    ),
}
NO_FORMS = "the build generates no variant. A support check does not generate a library"
EVERY_LAYOUT = (
    "the build generates every supported transA/transB of a data type, and a variant beside "
    "the base libraries of its data type"
)


def _defaults():
    try:
        from tensilelite.SolutionStructs.Problem import _defaultProblemType
    except ImportError:
        return None
    return _defaultProblemType


def _sentence(text):
    return text[:1].upper() + text[1:]


def _batch_reason(arch, label, batch):
    domain = getattr(shapes, "domain", None)
    try:
        box = domain(arch, label)["box"] if domain else getattr(shapes, "BOX", {})
        if "batch" not in box:
            # Without a batch axis every sampled size is one GEMM, the layout's default count.
            if batch == spec.DEFAULT_BATCH:
                return None
            return (
                "the build samples no batch count: every size is a single GEMM "
                f"(batch count {spec.DEFAULT_BATCH})"
            )
        low, high = box["batch"]
        if not low <= batch <= high:
            return f"the sampled batch range is {low} through {high}"
    except (KeyError, TypeError, ValueError, RuntimeError, ImportError, OSError) as error:
        return f"the build cannot report the batch range it samples for {label} ({error})"
    return None


def _scheduled(label, layout):
    """The ProblemType fields the driver gives the library of a label and layout, before the
    optional epilogue. A label TensileLite's table does not hold gives no evidence."""
    try:
        return oracle.problem_type(label, layout, epilogue=False)
    except (KeyError, ValueError, ImportError):
        return {}


def _fnuz(arch, wanted):
    """Whether an 8-bit float named without an encoding is FNUZ on ``arch``, as HIP's headers
    define it. Asked only for a request that names one."""
    if not {wanted.a, wanted.b, wanted.d} & {"F8", "B8"}:
        return False
    return coverage.fp8_encodings(arch) == {"FNUZ"}


def _typed(fields, wanted, stated):
    """Whether a problem type has the storage, output and compute types a request states."""
    if not fields:
        return False
    actual = models.Types.of(fields)
    return (
        (wanted.a is None or (actual.a, actual.b) == (wanted.a, wanted.b))
        and (stated.d is None or actual.d == wanted.d)
        and (stated.compute is None or actual.compute == wanted.compute)
    )


def _squeezed(text):
    return re.sub(r"[\s_-]", "", text).casefold()


def _same(requested, actual):
    """Whether a value as a request writes it is the value a problem type holds."""
    if not isinstance(requested, str):
        return requested == actual
    if isinstance(actual, int):
        return requested.isdecimal() and int(requested) == actual
    if isinstance(actual, (list, tuple)):
        return [int(number) for number in re.findall(r"\d+", requested)] == list(actual)
    if not isinstance(actual, str):
        return False
    if _squeezed(requested) == _squeezed(actual):
        return True
    try:
        return spec.type_char(requested) == actual
    except ValueError:
        return False


def _value(name, fields, defaults):
    key = PROBLEM_FIELDS.get(name, name)
    return fields.get(key, (defaults or {}).get(key))


def _keys(name):
    """The ProblemType keys a stated field reads. That is one key, or the keys of both
    operands for ``mx`` (an MX block on either) and ``swizzle``."""
    if name in ("mx", "swizzle"):
        return [{"mx": "MXBlock", "swizzle": "SwizzleTensor"}[name] + side for side in "AB"]
    return [PROBLEM_FIELDS.get(name, name)]


def _switch(requested):
    """True or false as a request states a switch, by a boolean or a boolean word, else None."""
    if isinstance(requested, str):
        return spec.BOOLEANS.get(requested.lower())
    return requested if isinstance(requested, bool) else None


def _holds(name, requested, fields, defaults):
    """Whether a problem type, read over TensileLite's ``defaults``, meets one stated field.

    True or false names a switch. For a field that is not a switch, true means any value
    other than the default and false means the default. Any other value must be equal.
    """
    if not fields:
        return False
    if name in ("mx", "swizzle"):
        keys = _keys(name)
        if defaults is None and not set(keys) & fields.keys():
            return False
        return any(_value(key, fields, defaults) for key in keys) is _switch(requested)
    key = PROBLEM_FIELDS.get(name, name)
    if key not in fields and key not in (defaults or {}):
        return False  # a field the problem type omits needs the defaults as evidence
    if key.startswith(("DataTypeMXS", "MXBlockFree")) and requested is not False:
        # An operand's scale type or free block is stated only for an operand with a block,
        # because its default reads as a value on an unscaled operand too.
        if not _value("MXBlock" + key[-1], fields, defaults):
            return False
    default = (defaults or {}).get(key, "" if isinstance(fields.get(key), str) else 0)
    actual = fields.get(key, default)
    if isinstance(actual, bool):
        return actual is _switch(requested)
    if requested is False:
        return actual == default
    if requested is True:
        return bool(actual) and actual != default
    return _same(requested, actual)


def _epilogue(settings):
    """The epilogue features the required settings name (``always_on.AlwaysOn.as_dict``)."""
    return (settings.as_dict() if settings else {}).get("epilogue") or ()


def _problem_reason(filters, settings):
    keys = {PROBLEM_FIELDS.get(name, name) for name in filters}
    patterns = [name for name, fields in always_on.PATTERNS.items() if keys.intersection(fields)]
    optional = [name for name in patterns if name in _epilogue(settings)]
    if optional:
        return f"required_settings epilogue {', '.join(optional)} can attach or refuse these fields"
    if not _epilogue(settings) and keys.intersection(oracle.EPILOGUE):
        return "The generator can refuse the default epilogue, so the build cannot guarantee this setting"
    return None


def _leaves(value):
    """The status records of one class or form in ``buildable(...)["not_buildable"]``."""
    if isinstance(value, dict) and "reason" in value:
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _leaves(item)


class Selection:
    """The libraries a zero-shot request selects, and a question for each field it cannot use.

    Parse and build both consume the stated fields here, once.
    """

    def __init__(self, request, stated, settings):
        self.request = request
        self.stated = stated
        self.settings = settings
        self.variants = None
        self.mx_cases = None  # the MX restriction of the job (mx.scope_cases), once resolved
        self._mx = {}  # type -> its MX cases the job builds and leaves out
        self._offending = {}  # type -> what the job would build for it against a stated field
        self.questions = []
        pending = dict(stated)
        # The MCP has already parsed the description and chosen the CPU library path.
        for key in ("description", "arch", "mode", "no_gpu", "all_types", "required_settings"):
            pending.pop(key, None)
        self.filters = pending.copy()
        pending.pop("transpose", None)  # stated again as trans_a and trans_b
        self._pin(pending)
        # Named variants add libraries to the selected types. They do not filter the types.
        self.named = None
        if "variants" in pending:
            normalize = getattr(coverage, "form_selection", None)
            if normalize and getattr(coverage, "FORMS_BUILT", False):
                named = pending.pop("variants")
                self.named = normalize(
                    [named] if isinstance(named, str) and named != "all" else named
                )
            else:
                self.questions.append(f"Build without variants? {_sentence(NO_FORMS)}.")
                del pending["variants"]
        self.architecture = request.all_types and not pending
        self.types = {name: pending.pop(name) for name in spec.TYPE_FIELDS if name in pending}
        self.batch = pending.pop("batch", None)
        self.problem = {
            name: pending.pop(name)
            for name in (*PROBLEM_FIELDS, "mx", "swizzle", *problem_words.WORDS)
            if name in pending and name not in problem_words.TYPE_KEYS
        }
        for name in sorted(pending):
            field = problem_words.BENCH_FIELDS.get(name, name)
            reason = UNUSED.get(field) or problem_words.unused(name)
            reason = reason or "the build cannot select by this field"
            self.questions.append(f"Build without {name}? In a zero-shot build {reason}.")
        if self.batch is not None and not getattr(shapes, "domain", None):
            reason = _batch_reason(request.arch, None, self.batch)
            if reason:
                self.questions.append(f"Build without batch={self.batch}? {_sentence(reason)}.")
        reason = _problem_reason(
            {k: v for k, v in self.problem.items() if v is False or _epilogue(settings)},
            settings,
        )
        if reason:
            self.questions.append(f"Build without {', '.join(self.problem)}? {reason}.")

    def _pin(self, pending):
        """Move the kernel parameters a description fixes into the required settings."""
        names = {name.lower(): name for name in always_on.IN_PROCESS}
        pins = {}
        for written in [name for name in pending if name.lower() in names]:
            word = str(pending.pop(written))
            pins[names[written.lower()]] = int(word) if word.isdecimal() else word
        if not pins:
            return
        try:
            self.settings = always_on.merge(self.settings, {"kernel_parameters": pins})
        except always_on.AlwaysOnError as error:
            self.questions.append(f"Build without {', '.join(pins)}? {_sentence(str(error))}.")
        else:
            self.stated["required_settings"] = self.settings.as_dict()

    def _catalog(self, served):
        """The variants the build generates for these labels, or None without a generation
        path."""
        buildable = getattr(coverage, "buildable", None)
        if not buildable or not getattr(coverage, "FORMS_BUILT", False) or not served:
            return None
        return buildable(self.request.arch, types=sorted(row["type"] for row in served))

    def _refusals(self, catalog):
        """What the support checks say about the variants that set a stated field and have no
        kernel."""
        keys = {PROBLEM_FIELDS.get(name, name) for name in self.problem}
        found = []
        for forms in (catalog or {}).get("not_buildable", {}).values():
            for name, statuses in forms.items():
                if keys & {word.split("=")[0] for word in name.split("+")}:
                    why = "; ".join(sorted({str(v["reason"]) for v in _leaves(statuses)}))
                    found.append(f"{name} ({why})" if why else name)
        return found

    def _matching(self, served, excluded):
        """Narrow the rows to those whose libraries hold the stated types and fields.

        Returns ``(served, excluded, forms, reason)``. ``forms`` maps a base label to the
        forms that hold them. ``reason`` says why the request cannot be built as stated.
        """
        request = self.request
        # A label names one row of the matrix and its own 8-bit encodings. No other type is
        # selected through a form, and only a bare 8-bit float takes the target's encoding.
        if request.label:
            served = [row for row in served if row["type"] == request.label]
        bare = not request.label
        wanted = request.spec.resolved(request.arch, bare and _fnuz(request.arch, request.spec))
        defaults = _defaults()
        seen = []

        def meets(fields, names=None):
            seen.append(fields)
            return (names is not None or _typed(fields, wanted, request.spec)) and all(
                _holds(name, value, fields, defaults)
                for name, value in self.problem.items()
                if names is None or name in names
            )

        kept, forms, partial, base = [], {}, [], {}
        for row in served:
            label = row["type"]
            base[label] = {
                layout: _scheduled(label, layout)
                for layout, verdict in row["layouts"].items()
                if verdict["status"] == "served"
            }
            hits = [layout for layout, fields in base[label].items() if meets(fields)]
            if hits and len(hits) == len(base[label]):
                kept.append(label)
            elif hits:
                rest = [layout for layout in base[label] if layout not in hits]
                partial.append(f"{label} would include {', '.join(rest)}")
        catalog = None
        if any(value is not False for value in self.problem.values()):
            try:
                catalog = self._catalog(served)
            except (LookupError, ValueError, RuntimeError, ImportError, OSError) as error:
                return [], [], {}, f"the build cannot list its variants ({error})"
        near = []
        for group in (catalog or {"classes": {}})["classes"].values():
            for name, form in group["forms"].items():
                for label, entry in form["types"].items():
                    if label not in base or not entry["layouts"]:
                        continue
                    # A form's full fields differ by type. A converted input implies MAC types.
                    built = {
                        layout: {
                            **(base[label].get(layout) or _scheduled(label, layout)),
                            **entry["fields"],
                        }
                        for layout in entry["layouts"]
                    }
                    hits = [layout for layout, fields in built.items() if meets(fields)]
                    # The base libraries hold a field the layout sets, or the job contradicts it.
                    varying = {
                        key
                        for key in self.problem
                        if len({repr(_value(key, f, defaults)) for f in base[label].values()}) > 1
                    }
                    rest = [layout for layout in built if layout not in hits]
                    rest += [
                        f"{label} {layout}"
                        for layout, fields in base[label].items()
                        if not meets(fields, varying)
                    ]
                    if hits and not rest:
                        forms.setdefault(label, set()).add(name)
                    elif hits:
                        near.append(f"{label}+{name} would include {', '.join(rest)}")
        if partial:
            return [], [], {}, f"{EVERY_LAYOUT}. {'; '.join(partial[:3])}"
        try:
            scaled, unserved = self._mx_matching(served, base, meets, {*kept, *forms})
        except (LookupError, ValueError, RuntimeError, ImportError, OSError) as error:
            return [], [], {}, f"the build cannot list its MX cases ({error})"
        chosen = [row for row in served if {row["type"]} & {*kept, *forms, *scaled}]
        if self.types:
            excluded = [
                row
                for row in excluded
                if _typed(
                    _scheduled(row["type"], next(iter(row["layouts"]), "NN")), wanted, request.spec
                )
            ]
        if chosen or not self.problem:
            return chosen, excluded, forms, None
        if near:
            return [], [], {}, f"{EVERY_LAYOUT}. {'; '.join(near[:3])}"
        if unserved:
            # The stage that stopped each case, in the MX report's words.
            why = "; ".join(
                f"{row['case']} is {row['status']}"
                + (f" at the {row['stage']} stage" if row["stage"] else "")
                + f" ({str(row['reason'])[:200]})"
                for row in unserved[:3]
            )
            stated = ", ".join(f"{name}={value}" for name, value in self.problem.items())
            return [], [], {}, f"no MX case with {stated} is supported. {why}"
        refusals = self._refusals(catalog)
        reason = None if refusals else _problem_reason(self.problem, self.settings)
        missing = [
            f"{name}={value}"
            for name, value in self.problem.items()
            if not any(_holds(name, value, fields, defaults) for fields in seen)
        ]
        if refusals:
            reason = (
                "no matching variant is built. The support checks refuse "
                f"{'; '.join(refusals[:3])}"
            )
        elif not reason and missing:
            reason = f"no library the build generates has {', '.join(missing)}"
            if catalog is None:
                reason += f". {_sentence(NO_FORMS)}"
        return [], [], {}, reason or "no library the build generates has these fields together"

    def _mx_matching(self, served, base, meets, selected):
        """Judge the MX cases of the served types by the stated fields.

        Fills ``self._mx`` per type. ``required`` lists the served cases whose library holds
        the stated fields an MX case sets, which the job builds. ``excluded`` lists the cases
        that do not hold them, which the job's scope leaves out. A request that states no such
        field fills nothing, and the job then builds every served case.

        Fills ``self._offending`` per type with what the job would build for it that
        contradicts a stated field. That is a built MX case that does not hold a stated field
        its type's base libraries all hold and, for a type an MX case selects, a base library
        that does not hold the stated fields an MX case does not set.

        Returns ``(types, unserved)``. ``types`` are the types with a served case that holds
        every stated field, built beside the type's base libraries as a form is. ``unserved``
        are the cases that would hold them all but are not served. ``selected`` names the
        types the base libraries or a form select. Without a stated MX field no other type
        builds an MX case.
        """
        mx = coverage.mx_module()
        names = [name for name in self.problem if set(_keys(name)) & set(mx.PROBLEM_KEYS)]
        others = [name for name in self.problem if name not in names]
        self._mx, self._offending = {}, {}
        if not names and not (self.problem and selected):
            return set(), []  # nothing an MX case could select or contradict
        found = coverage.mx_matrix(self.request.arch)
        chosen, unserved = set(), []
        for row in served:
            label, every = row["type"], []
            for verdict in found.get(label, ([], {}))[0]:
                case = mx.parse_id(verdict["case"])
                plain = base[label].get(case.layout) or _scheduled(label, case.layout)
                if plain and not mx.plain(case):
                    every.append((verdict, {**plain, **mx.problem(case)}))
            built = [
                (verdict, fields)
                for verdict, fields in every
                if verdict["status"] == "served" and meets(fields, names)
            ]
            # A built case is judged as the base libraries beside it are, by the stated fields
            # they all hold (a form's own fields are the form's to hold) and by the MX ones.
            shared = [
                name
                for name in self.problem
                if name in names or all(meets(fields, [name]) for fields in base[label].values())
            ]
            offending = [
                f"MX {verdict['case']}" for verdict, fields in built if not meets(fields, shared)
            ]
            if not names:
                # With no restriction and no type an MX case selects, only the check applies.
                if offending and label in selected:
                    self._offending[label] = offending
                continue
            gated = {verdict["case"] for verdict, fields in every if meets(fields, names)}
            self._mx[label] = {
                "required": [verdict["case"] for verdict, _ in built],
                "excluded": [
                    verdict["case"]
                    for verdict, _ in every
                    if verdict["status"] != "excluded" and verdict["case"] not in gated
                ],
            }
            hits = [verdict["case"] for verdict, fields in built if meets(fields)]
            if hits:
                chosen.add(label)
                # The base libraries are built beside the cases, so they must hold every stated
                # field but the MX ones.
                offending += [
                    f"{label} {layout}"
                    for layout, fields in base[label].items()
                    if not meets(fields, others)
                ]
            else:
                unserved += [
                    verdict
                    for verdict, fields in every
                    if verdict["status"] != "served" and meets(fields)
                ]
            if offending:
                self._offending[label] = offending
        return chosen, unserved

    def _mx_scope(self, served):
        """The job's MX restriction for the selected types (``mx.scope_cases``), or None when
        the request states no field an MX case sets, or those types have no MX case to build
        or to leave out."""
        found = {"required": [], "excluded": []}
        for row in served:
            for name, cases in self._mx.get(row["type"], {}).items():
                found[name] += cases
        if not (found["required"] or found["excluded"]):
            return None
        return {name: sorted(cases) for name, cases in found.items()}

    def _named_reason(self, served):
        """Why a named class or form adds no library to the selected types; None if each does."""
        catalog = self._catalog(served)
        if catalog is None:
            return NO_FORMS
        classes = catalog["classes"]
        forms = {name: cls for cls, group in classes.items() for name in group["forms"]}
        if self.named["all"]:
            return None if forms else "no variant has a kernel for the selected types"
        for name in (*self.named["classes"], *self.named["forms"]):
            if name not in classes and name not in forms:
                found = catalog.get("not_buildable", {})
                found = found.get(name) or next((g[name] for g in found.values() if name in g), {})
                why = "; ".join(sorted({str(v["reason"]) for v in _leaves(found)}))
                return f"{name} has no kernel for the selected types" + (f" ({why})" if why else "")
        return None

    def resolve(self):
        request = self.request
        served, excluded = driver.served_types(request.arch)
        forms = {}
        self.mx_cases, self._mx, self._offending = None, {}, {}
        if self.types or self.problem:
            served, excluded, forms, reason = self._matching(served, excluded)
            if reason:
                return self._excluded(reason)
        if self.batch is not None:
            kept, outside = [], []
            for row in served:
                reason = _batch_reason(request.arch, row["type"], self.batch)
                if reason:
                    outside.append(dict(row, status="excluded", reason=reason))
                else:
                    kept.append(row)
            served, excluded = kept, outside + excluded
        # Everything a type that is still selected would build is judged (every-layout rule).
        offending = [
            f"{row['type']} would include {', '.join(self._offending[row['type']][:3])}"
            for row in sorted(served, key=lambda row: row["type"])
            if self._offending.get(row["type"])
        ]
        if offending:
            return self._excluded(f"{EVERY_LAYOUT}. {'; '.join(offending[:3])}")
        if not served and not excluded:
            return self._excluded("no matching row of TensileLite's typed-GEMM table")
        names = {name for row in served for name in forms.get(row["type"], ())}
        everything = False
        if self.named and served:
            try:
                reason = self._named_reason(served)
            except (LookupError, ValueError, RuntimeError, ImportError, OSError) as error:
                reason = f"the build cannot list its variants ({error})"
            if reason:
                return self._excluded(reason)
            names.update(self.named["classes"], self.named["forms"])
            everything = self.named["all"]
        if names or everything:
            # The driver's own normal form, as it records it in the scope.
            normalize = getattr(coverage, "form_selection", lambda value: value)
            self.variants = normalize("all" if everything else sorted(names))
        self.mx_cases = self._mx_scope(served)
        return served, excluded

    def _excluded(self, reason):
        return [], [{"type": "request", "status": "excluded", "reason": reason}]

    def labels(self, served):
        return None if self.architecture else sorted(row["type"] for row in served)
