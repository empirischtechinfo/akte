"""Task profiles: what every build of a task must record."""

import copy
import json

import pytest
import yaml

from akte import profiles
from akte.utils import flatten

ALL = profiles.all_profiles()
GPTQ_CONFIG = {
    "bits": 8, "group_size": 128, "desc_act": True, "sym": True, "quant_method": "gptq",
    "meta": {"quantizer": ["gptqmodel:4.0.0"], "damp_percent": 0.05, "true_sequential": True},
}


def write_example(folder, profile_id):
    example = profiles.get(profile_id).example
    (folder / "akte.yaml").write_text(yaml.safe_dump(example["project"], sort_keys=False))
    (folder / "build.yaml").write_text(yaml.safe_dump(example["build"], sort_keys=False))
    (folder / "metrics.json").write_text(json.dumps(example["metrics"]))


def run_id(result):
    return result.stdout.strip().splitlines()[-1]


# -- the profiles themselves -----------------------------------------------------------


@pytest.mark.parametrize("profile", ALL, ids=lambda p: p.id)
def test_every_profile_accepts_its_own_example(profile):
    example = profile.example
    assert profiles.check_project(profile, example["project"], example.get("subtask")) == []
    assert profiles.check_build(profile, example["build"], example["project"]) == []
    assert profiles.check_metrics(profile, example["project"], flatten(example["metrics"])) == []


@pytest.mark.parametrize("profile", ALL, ids=lambda p: p.id)
def test_every_template_is_a_form_that_still_needs_filling(profile):
    project_form = yaml.safe_load(profiles.template(profile, "project"))
    build_form = yaml.safe_load(profiles.template(profile, "build"))
    assert isinstance(project_form, dict) and isinstance(build_form, dict)
    assert profiles.check_project(profile, project_form, "semantic-segmentation")  # empty values never pass


def test_the_profiles_cover_the_teams_tasks():
    defaults = {task: profiles.default_for(task).id for task in [
        "object-detection", "text-classification", "text-generation", "image-to-image",
        "image-classification", "image-segmentation", "depth-estimation",
    ]}
    assert defaults == {
        "object-detection": "object-detection", "text-classification": "text-classification",
        "text-generation": "text-generation", "image-to-image": "image-to-image",
        "image-classification": "image-classification", "image-segmentation": "image-segmentation",
        "depth-estimation": "generic",
    }
    assert profiles.get("quantization").applies_to("text-generation")
    with pytest.raises(Exception, match="not 'text-generation'"):
        profiles.resolve("object-detection", "text-generation")


def test_metric_mistakes_are_caught():
    detection = profiles.get("object-detection")
    example = detection.example
    metrics = flatten(example["metrics"])
    metrics.update({"test.map": 47.2, "test.mAP50": 0.6, "test.latency_ms": 3.0, "val.map": 0.4})
    del metrics["test.ap.car"]
    problems = "\n".join(profiles.check_metrics(detection, example["project"], metrics))
    assert "47.2 should be between 0 and 1 (fractions, not percent)" in problems
    assert "unknown metric 'mAP50' (did you mean map50?)" in problems
    assert "report it as model.latency_ms" in problems
    assert "no eval set named 'val'" in problems
    assert "missing test.ap.car" in problems
    assert profiles.check_metrics(detection, example["project"], {**flatten(example["metrics"]), "custom.anything": 7}) == []


def test_metrics_must_be_finite():
    """NaN fails every comparison, so a range check alone would let it through."""
    detection = profiles.get("object-detection")
    example = detection.example
    for key, value in (("test.map", float("nan")), ("test.map", float("inf")), ("model.latency_ms", float("inf"))):
        metrics = {**flatten(example["metrics"]), key: value}
        problems = profiles.check_metrics(detection, example["project"], metrics)
        assert problems == [f"metrics {key}: must be a finite number, got {value}"]


def test_project_definition_rules():
    detection = profiles.get("object-detection")
    form = copy.deepcopy(detection.example["project"])
    form["eval_sets"]["test"]["metrics"].remove("map50")
    form["lables"] = {}
    problems = "\n".join(profiles.check_project(detection, form))
    assert "requires these metrics on the primary eval set: map50" in problems and "'lables' was unexpected" in problems

    segmentation = profiles.get("image-segmentation")
    assert "needs a subtask" in profiles.check_project(segmentation, segmentation.example["project"], None)[0]
    instance = profiles.check_project(segmentation, segmentation.example["project"], "instance-segmentation")
    assert "mask_map, mask_map50, mask_ap" in instance[0]

    quantization = profiles.get("quantization")
    form = copy.deepcopy(quantization.example["project"])
    del form["baseline"]["wikitext2.perplexity"]
    form["base_task"] = "text-generaton"
    problems = "\n".join(profiles.check_project(quantization, form))
    assert "missing the base model's wikitext2.perplexity" in problems and "did you mean text-generation" in problems


def test_build_form_rules():
    quantization = profiles.get("quantization")
    build = copy.deepcopy(quantization.example["build"])
    del build["calibration"]
    assert "'calibration' is a required property" in profiles.check_build(quantization, build, {})[0]
    mismatch = profiles.check_quantize_config(quantization.example["build"], {**GPTQ_CONFIG, "bits": 4})
    assert mismatch == ["build.yaml quantization.bits: says 8, but the model's quantize_config.json says 4"]

    classifier = profiles.get("text-classification")
    build = copy.deepcopy(classifier.example["build"])
    del build["thresholds"]["lenient"]
    problems = "\n".join(profiles.check_build(classifier, build, classifier.example["project"]))
    assert "one entry per operating_points" in problems and "missing: lenient" in problems

    llm = profiles.get("text-generation")
    build = copy.deepcopy(llm.example["build"])
    build.update(method="sft", base_model=None)
    assert "it must be set" in profiles.check_build(llm, build, {})[0]


def test_pde_profile_takes_poseidon_and_walrus_on_1d_2d_and_3d_grids():
    """The example is a walrus fine-tune on a 3D and a 2D family; poseidon is one 2D family scored by NRMSE."""
    pde = profiles.get("pde")
    assert profiles.resolve("pde", "other") is pde and profiles.default_for("other").id == "generic"

    poseidon = {
        "version": 1, "error_metric": "nrmse", "nrmse_scale": "range", "primary_metric": "cylinder.nrmse_mean",
        "eval_sets": {"cylinder": {"source": "s3://my-bucket/datasets/cylinder", "split": "holdout", "grid": [128, 128],
                                   "channels": ["rho", "u", "v", "p"], "metrics": ["nrmse_mean", "nrmse", "rollout_nrmse"]}},
    }
    build = {**copy.deepcopy(pde.example["build"]), "base_model": {"id": "camlab-ethz/Poseidon-B", "revision": None},
             "input_steps": 1, "conditioning": {"lead_time": "k/(T-1), T = 21"}, "normalization": {"stats_file": "norm_stats.json"}}
    metrics = {"cylinder.nrmse_mean": 0.018, "cylinder.rollout_nrmse.step20": 0.017,
               **{f"cylinder.nrmse.{c}": 0.02 for c in ["rho", "u", "v", "p"]}}
    assert profiles.check_project(pde, poseidon) == []
    assert profiles.check_build(pde, build, poseidon) == []
    assert profiles.check_metrics(pde, poseidon, metrics) == []

    del poseidon["nrmse_scale"]  # NRMSE means different things in different codebases
    assert "'nrmse_scale' is a required property" in "\n".join(profiles.check_project(pde, poseidon))

    form = copy.deepcopy(pde.example["project"])
    form["eval_sets"]["burgers"] = {"source": "s3://my-bucket/datasets/burgers", "grid": [1024], "channels": ["u"], "metrics": ["vrmse_mean"]}
    assert profiles.check_project(pde, form) == []
    form["eval_sets"]["burgers"]["grid"] = [8, 8, 8, 8]
    assert "[8, 8, 8, 8] is too long" in "\n".join(profiles.check_project(pde, form))


def test_pde_channels_are_checked_per_eval_set():
    """Every PDE family has its own fields, so per-channel metrics follow the eval set's channels."""
    pde = profiles.get("pde")
    example = pde.example
    expected = profiles.expected_metric_keys(pde, example["project"])
    assert "cns3d-turb.vrmse.Vz" in expected and "cns2d-rand.vrmse.Vz" not in expected
    metrics = flatten(example["metrics"])
    del metrics["cns2d-rand.vrmse.Vy"]
    metrics["cns2d-rand.vrmse.Vz"] = 0.1
    problems = "\n".join(profiles.check_metrics(pde, example["project"], metrics))
    assert "'Vz' isn't a channel of eval set 'cns2d-rand'" in problems and "missing cns2d-rand.vrmse.Vy" in problems

    form = copy.deepcopy(example["project"])
    del form["eval_sets"]["cns2d-rand"]["channels"]
    assert "'channels' is a required property" in "\n".join(profiles.check_project(pde, form))


# -- through the CLI ---------------------------------------------------------------------


def test_profiles_commands(cli):
    listing = cli("profiles").stdout
    assert "quantization@1" in listing and "any task" in listing and "object-detection@1" in listing
    detail = cli("profiles", "show", "object-detection").stdout
    assert "mAP@[.50:.95]" in detail and "akte.yaml, once per project" in detail and "build.yaml" in detail
    example = yaml.safe_load(cli("profiles", "show", "quantization", "--example").stdout)
    assert example["build.yaml"]["quantization"]["bits"] == 8
    assert "calibration:" in cli("profiles", "template", "quantization", "--build").stdout
    assert "did you mean quantization" in cli("profiles", "show", "quantisation", ok=False).output


def test_init_picks_and_checks_the_profile(cli, workdir, bucket):
    assert "needs a subtask" in cli("init", "--bucket", bucket, "--task", "image-segmentation", ok=False).output
    wrong = cli("init", "--bucket", bucket, "--task", "text-generation", "--profile", "object-detection", ok=False)
    assert "is for object-detection, not 'text-generation'" in wrong.output
    assert not (workdir / "akte.yaml").exists()

    cli("init", "--bucket", bucket, "--project", "chaperone", "--task", "text-generation", "--profile", "quantization")
    assert "base_model:" in (workdir / "akte.yaml").read_text()
    template_check = cli("check", ok=False)
    assert template_check.exit_code == 1 and "problem(s) against quantization@1" in template_check.output


def test_detection_project_end_to_end(cli, workdir, bucket, s3):
    cli("init", "--bucket", bucket, "--project", "cones", "--task", "object-detection")
    write_example(workdir, "object-detection")
    (workdir / "model.pth").write_bytes(b"weights")
    assert "ok:" in cli("check", "--build", "build.yaml", "--metrics", "metrics.json").stdout
    push = ("push", "-q", "-M", "model.pth", "--build", "build.yaml", "--metrics", "metrics.json")

    first = run_id(cli(*push))
    manifest = json.loads(cli("show", first, "--json").stdout)
    assert manifest["profile"] == "object-detection@1" and manifest["definition"]["version"] == 1
    assert manifest["build"]["training"]["epochs"] == 300 and manifest["metrics"]["test.ap.traffic_cone"] == 0.78
    registration = json.loads(s3.get_object(Bucket=bucket, Key="akte/projects/cones/project.json")["Body"].read())
    assert registration["profile"] == "object-detection@1"
    assert registration["definition"]["form"]["primary_metric"] == "test.map"
    assert "profile" in cli("show", first).stdout

    percent = cli(*push, "--metric", "test.map=47.2", ok=False)
    assert "fractions, not percent" in percent.output
    diverged = cli(*push, "--metric", "test.map=nan", ok=False)
    assert "test.map: must be a finite number, got nan" in diverged.output
    no_build = cli("push", "-M", "model.pth", "--metrics", "metrics.json", ok=False)
    assert "build.yaml: missing" in no_build.output

    # Changing akte.yaml needs a version bump, so builds never silently mix definitions.
    definition = yaml.safe_load((workdir / "akte.yaml").read_text())
    definition["postprocess"]["score_threshold"] = 0.3
    (workdir / "akte.yaml").write_text(yaml.safe_dump(definition, sort_keys=False))
    refused = cli(*push, ok=False)
    assert "changed: postprocess" in refused.output and "version: 2" in refused.output
    definition["version"] = 2
    (workdir / "akte.yaml").write_text(yaml.safe_dump(definition, sort_keys=False))
    second = run_id(cli(*push))
    registration = json.loads(s3.get_object(Bucket=bucket, Key="akte/projects/cones/project.json")["Body"].read())
    assert registration["definition"]["version"] == 2 and len(registration["history"]) == 1
    assert "different project definitions" in cli("compare", first, second).stdout
    assert "test.map" in cli("ls").stdout.split("\n")[1]  # the primary metric is the first metric column


def test_quantization_is_checked_against_quantize_config(cli, workdir, bucket):
    cli("init", "--bucket", bucket, "--project", "coder-33b-gptq", "--task", "text-generation", "--profile", "quantization")
    write_example(workdir, "quantization")
    model = workdir / "gptq"
    model.mkdir()
    (model / "model.safetensors").write_bytes(b"quantized")
    (model / "quantize_config.json").write_text(json.dumps({**GPTQ_CONFIG, "bits": 4}))
    push = ("push", "-q", "-M", "gptq", "--build", "build.yaml", "--metrics", "metrics.json")
    refused = cli(*push, ok=False)
    assert "quantization.bits: says 8, but the model's quantize_config.json says 4" in refused.output
    (model / "quantize_config.json").write_text(json.dumps(GPTQ_CONFIG))
    manifest = json.loads(cli("show", run_id(cli(*push)), "--json").stdout)
    assert manifest["task"]["id"] == "text-generation" and manifest["profile"] == "quantization@1"
    assert manifest["metrics"]["model.size_gb"] == 35.2


def test_pde_project_end_to_end(cli, workdir, bucket):
    cli("init", "--bucket", bucket, "--project", "walrus-cns3d", "--task", "other", "--profile", "pde")
    assert "grid: []" in (workdir / "akte.yaml").read_text()
    write_example(workdir, "pde")
    (workdir / "walrus.pt").write_bytes(b"weights")
    push = ("push", "-q", "-M", "walrus.pt", "--build", "build.yaml", "--metrics", "metrics.json")
    manifest = json.loads(cli("show", run_id(cli(*push)), "--json").stdout)
    assert manifest["task"]["id"] == "other" and manifest["profile"] == "pde@1"
    assert manifest["metrics"]["cns2d-rand.vrmse.Vy"] == 0.12 and manifest["build"]["input_steps"] == 3
