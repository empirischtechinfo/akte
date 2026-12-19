"""Profiles: what every build of a task must record.

A project picks a profile (by default the one for its task); nobody writes
one. Profiles live in data/profiles/*.yaml and are maintained with the tool.
Each one has:

  metrics   the metric ids builds may report, whether higher or lower is
            better, and the valid range (fractions, never percent)
  requires  which metrics every build must report
  project   JSON Schema for akte.yaml, fixed per project: labels, input
            format, evaluation suite, primary metric
  build     JSON Schema for build.yaml, written by the training script for
            every build: base model, seed, data, settings
  example   a filled-in project form, build form and metrics

Metric keys are <eval set>.<metric>[.<qualifier>], e.g. test.map,
test.ap.traffic_cone, raid.tpr_at_fpr_1pct. The scope "model" is reserved for
numbers about the model itself (model.size_gb, model.latency_ms). Keys that
start with custom. are always allowed and never checked.
"""

from __future__ import annotations

import copy
import difflib
import hashlib
import json
import math
from dataclasses import dataclass
from functools import lru_cache
from importlib.resources import files
from typing import Any

import yaml
from jsonschema import Draft202012Validator

from akte import tasks as task_catalog
from akte.errors import VaultError

MODEL_SCOPE = "model"
CUSTOM_PREFIX = "custom."
PLACEHOLDER = "FILL_IN"  # what templates put in required fields, so nothing passes on a default
QUALIFIED = ("label", "channel", "operating_point")  # qualifiers that must all be reported
_DIR = files("akte") / "data" / "profiles"


@dataclass(frozen=True)
class Metric:
    id: str
    name: str
    goal: str  # "max" (higher is better) or "min"
    low: float | None
    high: float | None
    per: str | None  # label, channel, operating_point, any, or None
    scope: str  # "eval" (per eval set) or "model"
    description: str = ""


@dataclass(frozen=True)
class Profile:
    id: str
    version: int
    tasks: tuple[str, ...]
    title: str
    description: str
    metrics: dict[str, Metric]
    requires: dict[str, Any]
    project_schema: dict[str, Any]
    build_schema: dict[str, Any]
    example: dict[str, Any]

    @property
    def key(self) -> str:
        return f"{self.id}@{self.version}"

    def applies_to(self, task_id: str) -> bool:
        return "*" in self.tasks or task_id in self.tasks


# -- loading -----------------------------------------------------------------------


def _metric(metric_id: str, spec: dict[str, Any]) -> Metric:
    low, high = spec.get("range") or (None, None)
    return Metric(
        id=metric_id,
        name=spec.get("name", metric_id),
        goal=spec["goal"],
        low=low,
        high=high,
        per=spec.get("per"),
        scope=spec.get("scope", "eval"),
        description=spec.get("description", ""),
    )


def _with_common_defs(schema: dict[str, Any], common: dict[str, Any]) -> dict[str, Any]:
    schema = copy.deepcopy(schema)
    schema["$defs"] = {**common, **schema.get("$defs", {})}
    Draft202012Validator.check_schema(schema)
    return schema


@lru_cache(maxsize=1)
def _load() -> dict[str, Profile]:
    common = yaml.safe_load((_DIR / "_common.yaml").read_text(encoding="utf-8"))["$defs"]
    loaded: dict[str, Profile] = {}
    for entry in sorted(_DIR.iterdir(), key=lambda e: e.name):
        if not entry.name.endswith(".yaml") or entry.name.startswith("_"):
            continue
        raw = yaml.safe_load(entry.read_text(encoding="utf-8"))
        profile = Profile(
            id=raw["id"],
            version=int(raw["version"]),
            tasks=tuple(raw["tasks"]),
            title=raw["title"],
            description=" ".join(str(raw.get("description", "")).split()),
            metrics={k: _metric(k, v) for k, v in (raw.get("metrics") or {}).items()},
            requires=raw.get("requires") or {},
            project_schema=_with_common_defs(raw["project"], common),
            build_schema=_with_common_defs(raw["build"], common),
            example=raw.get("example") or {},
        )
        loaded[profile.id] = profile
    return loaded


def all_profiles() -> list[Profile]:
    return list(_load().values())


def get(ref: str) -> Profile:
    """'object-detection' or 'object-detection@1'."""
    profile_id, _, version = ref.partition("@")
    found = _load().get(profile_id)
    if found is None:
        close = difflib.get_close_matches(profile_id, list(_load()), n=3, cutoff=0.5)
        hint = f"; did you mean {', '.join(close)}?" if close else ""
        raise VaultError(f"unknown profile {profile_id!r}{hint} (list them with `akte profiles`)")
    if version and version != str(found.version):
        raise VaultError(f"this version of akte has {found.key}, not {ref}")
    return found


def default_for(task_id: str) -> Profile:
    """The task's own profile, or generic if it doesn't have one yet."""
    for profile in all_profiles():
        if task_id in profile.tasks:
            return profile
    return get("generic")


def resolve(profile_ref: str | None, task_id: str) -> Profile:
    profile = get(profile_ref) if profile_ref else default_for(task_id)
    if not profile.applies_to(task_id):
        raise VaultError(f"profile {profile.id!r} is for {', '.join(profile.tasks)}, not {task_id!r}")
    return profile


# -- helpers -------------------------------------------------------------------------


def normalise(form: Any) -> Any:
    """Make a YAML-loaded form JSON-shaped (e.g. integer label keys become strings)."""
    return json.loads(json.dumps(form, default=str))


def definition_sha(form: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(normalise(form), sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def vocabulary(profile: Profile, form: dict[str, Any]) -> dict[str, Metric]:
    """The metric ids this project may use. The generic profile takes them from the project."""
    if profile.metrics or not isinstance(form.get("metric_definitions"), dict):
        return profile.metrics
    return {
        mid: _metric(mid, spec)
        for mid, spec in form["metric_definitions"].items()
        if isinstance(spec, dict) and spec.get("goal") in ("max", "min")
    }


def _qualifiers(form: dict[str, Any], eval_set: Any = None) -> dict[str, list[str]]:
    """Class names, channels and operating points. An eval set that lists its own channels uses those
    instead of the project's (in the pde profile, every PDE family has different fields)."""
    labels = form.get("labels") if isinstance(form.get("labels"), dict) else {}
    channels = form.get("channels") if isinstance(form.get("channels"), list) else []
    if _own_channels(eval_set):
        channels = eval_set["channels"]
    points = form.get("operating_points") if isinstance(form.get("operating_points"), dict) else {}
    return {"label": [str(v) for v in labels.values()], "channel": [str(c) for c in channels], "operating_point": list(points)}


def _own_channels(eval_set: Any) -> bool:
    return isinstance(eval_set, dict) and isinstance(eval_set.get("channels"), list)


def _eval_sets(form: dict[str, Any]) -> dict[str, dict[str, Any]]:
    sets = form.get("eval_sets")
    return {k: v for k, v in sets.items() if isinstance(v, dict)} if isinstance(sets, dict) else {}


def _suggest(word: str, options: list[str]) -> str:
    close = difflib.get_close_matches(word, options, n=2, cutoff=0.6)
    return f" (did you mean {' or '.join(close)}?)" if close else ""


def _schema_problems(schema: dict[str, Any], instance: Any, where: str) -> list[str]:
    problems = []
    for error in sorted(Draft202012Validator(schema).iter_errors(instance), key=lambda e: list(map(str, e.absolute_path))):
        path = ".".join(str(p) for p in error.absolute_path) or "top level"
        message = error.message
        if error.instance == PLACEHOLDER:
            message = "not filled in yet"
        elif error.validator == "not":
            message = f"{error.instance!r} isn't allowed here" + (" (it must be set)" if error.instance is None else "")
        message = message if len(message) < 180 else message[:177] + "..."
        problems.append(f"{where} {path}: {message}")
    return problems


def required_by(profile: Profile, form: dict[str, Any], subtask: str | None) -> list[str]:
    """Metric ids the profile insists on for the primary eval set."""
    needed = list(profile.requires.get("metrics") or [])
    for field, options in (profile.requires.get("by") or {}).items():
        value = subtask if field == "subtask" else form.get(field)
        needed += list(options.get(value, []))
    return list(dict.fromkeys(needed))


# -- checks --------------------------------------------------------------------------


def check_project(profile: Profile, form: Any, subtask: str | None = None) -> list[str]:
    """Problems with a project form (akte.yaml). An empty list means it's valid."""
    if not isinstance(form, dict):
        return ["akte.yaml: must be a mapping of fields (see `akte profiles show " + profile.id + "`)"]
    form = normalise(form)
    problems = _schema_problems(profile.project_schema, form, "akte.yaml")
    vocab = vocabulary(profile, form)
    quals = _qualifiers(form)
    sets = _eval_sets(form)

    if profile.requires.get("subtask") and not subtask:
        problems.append(f"task: profile {profile.id!r} needs a subtask: akte init --task <task>/<subtask>")
    names = quals["label"]
    if len(names) != len(set(names)):
        problems.append("akte.yaml labels: two classes have the same name")

    for set_name, eval_set in sets.items():
        set_quals = _qualifiers(form, eval_set)
        for metric_id in eval_set.get("metrics") or []:
            metric = vocab.get(metric_id)
            if metric is None:
                problems.append(f"akte.yaml eval_sets.{set_name}: unknown metric {metric_id!r}{_suggest(metric_id, list(vocab))}")
            elif metric.scope == MODEL_SCOPE:
                problems.append(f"akte.yaml eval_sets.{set_name}: {metric_id!r} is about the model itself; builds report it as model.{metric_id}")
            elif metric.per in QUALIFIED and not set_quals[metric.per]:
                problems.append(f"akte.yaml eval_sets.{set_name}: {metric_id!r} is reported per {metric.per}, but the project defines none")

    primary = form.get("primary_metric")
    if isinstance(primary, str) and "." in primary:
        set_name, metric_id = primary.split(".", 1)
        metric = vocab.get(metric_id)
        if set_name not in sets:
            problems.append(f"akte.yaml primary_metric: no eval set named {set_name!r}")
        elif metric is None or metric_id not in (sets[set_name].get("metrics") or []):
            problems.append(f"akte.yaml primary_metric: {metric_id!r} must be one of the metrics listed for {set_name!r}")
        elif metric.per:
            problems.append(f"akte.yaml primary_metric: {metric_id!r} is reported per {metric.per}; pick a single-number metric")
        missing = [m for m in required_by(profile, form, subtask) if m not in (sets.get(set_name, {}).get("metrics") or [])]
        if set_name in sets and missing:
            problems.append(f"akte.yaml eval_sets.{set_name}: profile {profile.id!r} requires these metrics on the primary eval set: {', '.join(missing)}")

    if profile.requires.get("baseline") and isinstance(form.get("baseline"), dict):
        for key in expected_metric_keys(profile, form, include_model=False, per_any=False):
            if key not in form["baseline"]:
                problems.append(f"akte.yaml baseline: missing the base model's {key}")
        for key in form["baseline"]:
            problems += [f"akte.yaml baseline: {p}" for p in _key_problems(key, form["baseline"][key], vocab, form, sets)]
    if "base_task" in form and isinstance(form["base_task"], str):
        try:
            task_catalog.get(form["base_task"])
        except VaultError as exc:
            problems.append(f"akte.yaml base_task: {exc}")
    return problems


def check_build(profile: Profile, build: Any, form: dict[str, Any]) -> list[str]:
    """Problems with a build form (build.yaml)."""
    if not isinstance(build, dict):
        return [f"build.yaml: missing or not a mapping (template: akte profiles template {profile.id} --build)"]
    build = normalise(build)
    form = normalise(form) if isinstance(form, dict) else {}
    problems = _schema_problems(profile.build_schema, build, "build.yaml")
    for build_key, project_key in profile.requires.get("match_keys") or []:
        given = set(build.get(build_key) or {}) if isinstance(build.get(build_key), dict) else set()
        expected = set(form.get(project_key) or {}) if isinstance(form.get(project_key), dict) else set()
        if given != expected:
            problems.append(
                f"build.yaml {build_key}: needs exactly one entry per {project_key} in akte.yaml "
                f"(missing: {', '.join(sorted(expected - given)) or '-'}; unknown: {', '.join(sorted(given - expected)) or '-'})"
            )
    return problems


def _key_problems(key: str, value: Any, vocab: dict[str, Metric], form: dict[str, Any], sets: dict) -> list[str]:
    parts = key.split(".", 2)
    if len(parts) < 2:
        return [f"{key}: name it <eval set>.<metric>, e.g. {next(iter(sets), 'test')}.{key}"]
    scope, metric_id = parts[0], parts[1]
    qualifier = parts[2] if len(parts) == 3 else None
    quals = _qualifiers(form, sets.get(scope))
    metric = vocab.get(metric_id)
    if metric is None:
        return [f"{key}: unknown metric {metric_id!r}{_suggest(metric_id, list(vocab))}. Use the profile's names, or custom.<name>"]
    problems = []
    if scope == MODEL_SCOPE:
        if metric.scope != MODEL_SCOPE:
            problems.append(f"{key}: {metric_id!r} is measured on an eval set, e.g. {next(iter(sets), 'test')}.{metric_id}")
    elif scope not in sets:
        problems.append(f"{key}: no eval set named {scope!r} in akte.yaml (declared: {', '.join(sets) or 'none'})")
    elif metric.scope == MODEL_SCOPE:
        problems.append(f"{key}: {metric_id!r} is about the model itself; report it as model.{metric_id}")
    if metric.per and qualifier is None:
        problems.append(f"{key}: report it per {metric.per}, e.g. {key}.<{metric.per}>")
    elif metric.per in QUALIFIED and qualifier not in quals[metric.per]:
        owner = f"eval set {scope!r}" if metric.per == "channel" and _own_channels(sets.get(scope)) else "this project"
        problems.append(f"{key}: {qualifier!r} isn't a {metric.per} of {owner}{_suggest(str(qualifier), quals[metric.per])}")
    elif not metric.per and qualifier is not None:
        problems.append(f"{key}: {metric_id!r} is a single number; drop .{qualifier}")
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        problems.append(f"{key}: must be a number, got {value!r}")
    elif not math.isfinite(value):  # NaN fails every comparison, so the range check can't catch it
        problems.append(f"{key}: must be a finite number, got {value}")
    elif (metric.low is not None and value < metric.low) or (metric.high is not None and value > metric.high):
        bounds = f"between {metric.low if metric.low is not None else '-inf'} and {metric.high if metric.high is not None else 'inf'}"
        hint = " (fractions, not percent)" if metric.high == 1 and value > 1 else ""
        problems.append(f"{key}: {value} should be {bounds}{hint}")
    return problems


def expected_metric_keys(profile: Profile, form: dict[str, Any], *, include_model: bool = True, per_any: bool = True) -> list[str]:
    """Every metric key a build must report, expanded per label, channel or operating point.
    Metrics reported per free-form qualifier ('any') appear as '<set>.<metric>.*'."""
    form = normalise(form)
    vocab = vocabulary(profile, form)
    keys = []
    for set_name, eval_set in _eval_sets(form).items():
        quals = _qualifiers(form, eval_set)
        for metric_id in eval_set.get("metrics") or []:
            metric = vocab.get(metric_id)
            if metric is None or metric.scope == MODEL_SCOPE:
                continue
            if metric.per in QUALIFIED:
                keys += [f"{set_name}.{metric_id}.{q}" for q in quals[metric.per]]
            elif metric.per == "any":
                if per_any:
                    keys.append(f"{set_name}.{metric_id}.*")
            else:
                keys.append(f"{set_name}.{metric_id}")
    if include_model:
        keys += [f"{MODEL_SCOPE}.{m}" for m in profile.requires.get("model_metrics") or []]
    return keys


def check_metrics(profile: Profile, form: dict[str, Any], metrics: dict[str, Any]) -> list[str]:
    """Problems with a build's metrics: unknown names, wrong ranges, missing required ones."""
    form = normalise(form) if isinstance(form, dict) else {}
    vocab = vocabulary(profile, form)
    sets = _eval_sets(form)
    problems = []
    for key, value in metrics.items():
        if not key.startswith(CUSTOM_PREFIX):
            problems += [f"metrics {p}" for p in _key_problems(key, value, vocab, form, sets)]
    missing = []
    for key in expected_metric_keys(profile, form):
        if key.endswith(".*"):
            if not any(k.startswith(key[:-1]) for k in metrics):
                missing.append(key)
        elif key not in metrics:
            missing.append(key)
    if missing:
        shown = ", ".join(missing[:12]) + (f" and {len(missing) - 12} more" if len(missing) > 12 else "")
        problems.append(f"metrics: missing {shown}")
    return problems


def check_quantize_config(build: dict[str, Any], config: dict[str, Any]) -> list[str]:
    """Compare a GPTQ quantize_config.json shipped with the model to what build.yaml says."""
    quant = build.get("quantization") if isinstance(build.get("quantization"), dict) else {}
    meta = config.get("meta") if isinstance(config.get("meta"), dict) else {}
    pairs = {
        "method": config.get("quant_method"),
        "bits": config.get("bits"),
        "group_size": config.get("group_size"),
        "act_order": config.get("desc_act"),
        "symmetric": config.get("sym"),
        "damp_percent": config.get("damp_percent", meta.get("damp_percent")),
        "true_sequential": config.get("true_sequential", meta.get("true_sequential")),
    }
    problems = []
    for field, actual in pairs.items():
        stated = quant.get(field)
        if actual is not None and stated is not None and stated != actual:
            problems.append(f"build.yaml quantization.{field}: says {stated!r}, but the model's quantize_config.json says {actual!r}")
    quantizers = [q for q in meta.get("quantizer", []) if isinstance(q, str) and ":" in q]
    tool = build.get("tool") if isinstance(build.get("tool"), dict) else {}
    for name, _, version in (q.partition(":") for q in quantizers):
        if tool.get("name") == name and tool.get("version") and tool["version"] != version:
            problems.append(f"build.yaml tool.version: says {tool['version']!r}, but quantize_config.json was written by {name} {version}")
    return problems


# -- templates -----------------------------------------------------------------------


def _resolve(node: dict[str, Any], root: dict[str, Any]) -> dict[str, Any]:
    while "$ref" in node:
        target = root["$defs"][node["$ref"].split("/")[-1]]
        node = {**target, **{k: v for k, v in node.items() if k != "$ref"}}
    if "allOf" in node:
        merged: dict[str, Any] = {k: v for k, v in node.items() if k != "allOf"}
        for part in node["allOf"]:
            part = _resolve(part, root)
            merged.setdefault("properties", {}).update(part.get("properties", {}))
            merged["required"] = list(dict.fromkeys(merged.get("required", []) + part.get("required", [])))
            for key in ("description", "type"):
                if key in part and key not in merged:
                    merged[key] = part[key]
        node = merged
    return node


def _comment(node: dict[str, Any], required: bool) -> str:
    bits = []
    if node.get("description"):
        bits.append(str(node["description"]).rstrip("."))
    if "enum" in node:
        bits.append("one of: " + ", ".join(str(v) for v in node["enum"]))
    text = "; ".join(bits)
    status = "required" if required else ("conditional" if "required " in text.lower() else "optional")
    return f"  # {text + ' ' if text else ''}({status})"


_EXAMPLE_KEYS = {"eval_sets": "test", "operating_points": "strict", "metric_definitions": "my_metric"}


def _template_lines(schema: dict[str, Any], root: dict[str, Any], indent: int, hidden: bool = False) -> list[str]:
    """Required fields get FILL_IN (or an empty list or map); optional ones are commented out."""
    lines = []
    required = set(schema.get("required", []))
    for name, prop in schema.get("properties", {}).items():
        node = _resolve(prop, root)
        hide = hidden or name not in required
        pad = " " * indent + ("# " if hide else "")
        comment = _comment(node, name in required)
        children = node.get("additionalProperties")
        if node.get("properties") and "oneOf" not in node:
            lines.append(f"{pad}{name}:{comment}")
            lines += _template_lines(node, root, indent + 2, hide)
        elif isinstance(children, dict) and children:
            child = _resolve(children, root)
            if child.get("properties"):
                lines.append(f"{pad}{name}:{comment}")
                lines.append(f"{pad}  {_EXAMPLE_KEYS.get(name, 'name')}:  # one entry each; rename freely")
                lines += _template_lines(child, root, indent + 4, hide)
            else:
                lines.append(f"{pad}{name}: {{}}{comment}")
        elif node.get("type") == "array":
            lines.append(f"{pad}{name}: []{comment}")
        else:
            lines.append(f"{pad}{name}:{'' if hide else ' ' + PLACEHOLDER}{comment}")
    return lines


def template(profile: Profile, which: str) -> str:
    """An empty, commented project form ('project') or build form ('build')."""
    if which == "project":
        schema = profile.project_schema
        head = [
            f"# akte.yaml: this project's definition under profile {profile.key} ({profile.title}).",
            f"# Replace every {PLACEHOLDER} and fill the empty lists; uncomment optional fields you need.",
            "# The fields come from the profile and are checked on every push.",
            f"# A filled-in example: akte profiles show {profile.id} --example",
        ]
    else:
        schema = profile.build_schema
        head = [
            f"# build.yaml: written by your training script for every build ({profile.key}).",
            f"# Replace every {PLACEHOLDER}; uncomment optional fields you need. Push it with --build build.yaml.",
        ]
    return "\n".join(head + _template_lines(schema, schema, 0)) + "\n"
