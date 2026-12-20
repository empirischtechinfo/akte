# akte

A small CLI that keeps your ML training runs (model, configs, metrics, data) and your datasets versioned in an S3 bucket or an Azure Blob Storage container. It needs no database and no tracking server. The bucket is the source of truth, and every run is a folder with a manifest. (On Azure, the container is the bucket.)

## Install

```bash
uv tool install .            # or: pipx install .
uv tool install ".[azure]"   # with Azure Blob Storage
# development:
uv venv && uv pip install -e ".[dev]" && pytest     # tests use an in-memory S3 and a local Azure test server: no cloud account needed
```

You need Python 3.10+, a bucket and a key for it. You don't need the AWS CLI or the Azure CLI: `akte init --global` asks for the bucket and the key (see [Storage and keys](#storage-and-keys)).

## Quick start

```bash
akte init --global                           # once per machine: asks for the bucket and a key
cd ~/work/yolox-pylon && akte init --task object-detection
                                              # once per project: writes .akte.toml and akte.yaml
$EDITOR akte.yaml && akte check               # fill in the project definition, then check it

python train.py                               # writes out/, build.yaml and metrics.json
akte push -M out/ --build build.yaml --metrics metrics.json -m "yolox-m, 300 epochs"

akte ls                                       # newest first; the primary metric is the first column
akte show latest                              # everything about one build
akte compare production latest                # metric changes + settings that differ
akte alias set production latest              # promote
akte pull production --only model -o serving/ # fetch for deployment, checksums verified
akte datasets                                 # every dataset, and the runs that used it
```

You can refer to a build by its full id, any unique start or end of it (for example the last 6 characters), an alias, or `latest`. Commit `.akte.toml` and `akte.yaml` to git.

## Storage and keys

Run `akte init --global` once per machine. It asks only what a push needs: where to keep the runs, and a key.

```
$ akte init --global
Keep the runs in s3 or azure [s3]:
S3 bucket: my-ml-bucket
wrote ~/.config/akte/config.toml
AWS access key ID: AKIA...
AWS secret access key:
ok: bucket my-ml-bucket is reachable (region eu-central-1)
saved the key in ~/.config/akte/credentials.toml, which only you can read
```

For Azure, answer `azure`: akte then asks for the storage account, the container, and an account key or SAS token (a connection string works too). Install the extra first: `uv tool install ".[azure]"`.

- akte tests the key on the bucket before it saves it. The bucket, its region and the storage account go in `~/.config/akte/config.toml`. The key goes in `~/.config/akte/credentials.toml`, which only you can read.
- To change something, run `akte init --global` again. Press Enter to keep an answer.
- `akte logout` deletes the saved keys (`akte logout s3` or `akte logout azure` deletes one of them). The bucket stays set, so the next command asks only for a key. Keys in environment variables or in `~/.aws` are not akte's to delete: `akte logout` tells you when it still finds one.
- A command that finds no bucket or no key asks the same questions. A teammate who clones a project with the bucket in `.akte.toml` is asked for a key only.
- You don't need the AWS CLI or the Azure CLI. If the machine has AWS credentials already (`aws configure`, an instance role), press Enter at the key question to use them.
- In CI, nobody can answer: set `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY`, or `AZURE_STORAGE_KEY` or `AZURE_STORAGE_SAS_TOKEN`, and give the rest as flags: `akte init --global --bucket NAME`, or `akte init --global --storage azure --azure-account NAME --bucket CONTAINER`. These variables, and the `aws_profile` setting, win over a saved key.

## Tasks: picked from a fixed catalog

Every project picks one task from a fixed catalog, optionally narrowed to a subtask. Nobody defines their own. The catalog is Hugging Face's task list from the [`@huggingface/tasks`](https://github.com/huggingface/huggingface.js/tree/main/packages/tasks) package (MIT licence, see `src/akte/data/HF_TASKS_LICENSE`). Its task ids are the Hub's `pipeline_tag` values, so they match model cards there.

```bash
akte tasks                          # all tasks, grouped by modality
akte tasks -m cv                    # only computer vision
akte tasks -s segment               # search ids, names and subtasks
akte tasks show image-segmentation  # subtasks, suggested metrics, inference input/output
akte init --task image-segmentation/semantic-segmentation
```

The task is recorded in every manifest. A project's first push also registers its task in the bucket (`projects/<project>/project.json`). That push uses a conditional write (`If-None-Match`), so two machines can't register different tasks. After that, `init` and `push` are checked against the registration, and a project's task can't change: a different task needs a new project. On a new machine, `akte init --project NAME` picks up the registered task by itself.

To refresh the catalog when Hugging Face adds tasks:

```bash
npm install --prefix scripts           # once: installs acorn, a JavaScript parser
node scripts/update_hf_catalog.mjs     # or --version X, or --package-dir DIR
git diff src/akte/data/hf_tasks.json && pytest
```

The script downloads the package with `npm pack` and parses its files without running any of its code.

## Profiles: what every build must record

The task says what a model does. The **profile** says what every build of that task must record, and every push is checked against it. Profiles ship with the tool (`src/akte/data/profiles/`), so a project picks one and never writes one.

| Profile | Used for | Required metrics, at least |
|---|---|---|
| `object-detection` | yolox-pylon | `map`, `map50`, `ap` per class |
| `text-classification` | paratrace detectors | `accuracy`, `f1_macro`, `f1` per class; a threshold per operating point |
| `text-generation` | fine-tunes, LoRA adapters, Kiwi pretraining | whatever the project's benchmark suite lists |
| `quantization` | the GPTQ models | `model.size_gb` and the suite, plus the base model's own scores |
| `image-to-image` | image restoration, or field prediction on one 2D grid | `nrmse_mean` and `nrmse` per channel, or `psnr` and `ssim` |
| `pde` | poseidon, walrus and other PDE models on 1D, 2D or 3D grids; each eval set has its own grid and channels | `vrmse_mean` and `vrmse` per channel, or `nrmse_mean` and `nrmse` |
| `image-segmentation` | semantic, instance or panoptic | `miou` and `iou` per class, `mask_map`..., or `pq`, `sq`, `rq` |
| `image-classification` | single- or multi-label | `accuracy`, `f1_macro`, `recall` per class (or `map` for multi-label) |
| `generic` | any task without its own profile | metrics the project defines |

A project uses its task's profile by default. Quantization works with any task: `akte init --task text-generation --profile quantization`. So does `pde`, because the task list has no PDE task: `akte init --task other --profile pde`.

```bash
akte profiles                                 # list them
akte profiles show quantization               # metrics, rules and both forms
akte profiles show quantization --example     # a filled-in example
akte profiles template quantization --build   # an empty build.yaml for your scripts
akte check --build build.yaml --metrics metrics.json   # check before pushing (no upload)
```

Every profile has three parts:

- **`akte.yaml`, once per project.** It holds the labels, the exact input format, the evaluation suite (eval sets with their sources, revisions and metrics), and the primary metric. `init` writes an empty one; required fields say `FILL_IN` so nothing passes on a default. The first push registers it in the bucket. After that, any change needs `version` bumped, every build records the version it used, and `compare` warns when two builds used different versions.
- **`build.yaml`, written by the training script for every build.** It holds the base model and its revision, the method (fine-tune, adapter, ...), seed, framework version, training data and key settings. For quantization, it holds the method, bits, group size and calibration data. If the model folder contains a GPTQ `quantize_config.json`, it's checked against build.yaml.
- **Metric names**, as `<eval set>.<metric>[.<class>]`: for example `test.map`, `test.ap.traffic_cone`, `raid.tpr_at_fpr_1pct`. `model.*` is for numbers about the model itself (`model.size_gb`, `model.latency_ms`). Values are fractions, never percent, so `47.2` for mAP is refused. Names outside the profile are refused (with a suggestion), except `custom.*`.

To add or change a profile, edit or add a YAML file next to the others: JSON Schema for both forms, plus the metric list. Bump its `version` when you change it, and add an `example`; the tests check that every example passes.

## Datasets

akte tracks two kinds of datasets:

- **Stored** datasets are in the bucket. Each file is stored once by its content hash, and a fingerprint identifies the whole dataset. `push --data` stores one with a run. `akte datasets push` stores one on its own and gives it a name and a version.
- **Referenced** datasets stay where they are. `build.yaml` (for example `data.train`) and the eval sets in `akte.yaml` name them by `source` and `revision`, such as `hf:polymathic-ai/shear_flow`. Use this for large data, such as multi-terabyte PDE corpora: `push --data` hashes every file on every push.

```bash
akte datasets push data/ -n cylinder-kh -m "PyFR export"   # stores cylinder-kh@v1
akte datasets push data/ -n cylinder-kh                    # same files: nothing to do; changed files: v2
akte datasets                                              # stored and referenced datasets, with run counts
akte datasets -p my-project                                # only the datasets this project's runs used
akte datasets show cylinder-kh                             # versions, files and the runs that used it
akte datasets show hf:polymathic-ai/shear_flow             # the runs that trained or were scored on it
akte datasets pull cylinder-kh@v1                          # into ./cylinder-kh-v1/data/..., checksums verified
```

A build names a stored dataset as `akte:<name>@<version>`, for example `data: {train: [{source: "akte:cylinder-kh@v1"}]}`. `push` refuses a build whose `akte:` references lack a version or name nothing in the bucket. A version never changes: a push with other files makes a new version. To show the runs that used a dataset, `akte datasets` reads the manifests of every run (cached locally after the first read).

## From Python

Call it at the end of a training script instead of, or as well as, using the CLI:

```python
from akte import Vault

vault = Vault.from_settings()                  # reads .akte.toml / AKTE_* env vars
run = vault.push(models="out/", configs="train.yaml", data="data/",
                 build={"base_model": {"id": "Qwen/Qwen3-4B-Base", "revision": "..."}, ...},  # or a path
                 metrics={"test.f1_macro": f1, "test.accuracy": acc},
                 message="baseline", aliases=["candidate"])
print(run.run_id)

version = vault.push_dataset("data/", name="cylinder-kh", message="PyFR export")
print(version.ref)                             # cylinder-kh@v1
for dataset in vault.datasets():               # stored and referenced, with the runs that used them
    print(dataset.label, dataset.runs)
```

## What gets stored

```
s3://<bucket>/akte/
  projects/<project>/
    runs/<run_id>/
      manifest.json            # written last: the commit marker
      model/...  config/...  metrics/...  extra/...
      project/akte.yaml  build/build.yaml
      env/uv.lock ...          # lockfiles found in the folder you pushed from
      git/diff.patch           # uncommitted changes, if there were any
    aliases/production.json    # {"run_id": ..., "set_at": ..., "set_by": ...}
    project.json               # task, profile and akte.yaml, registered by the first push
  datasets/<fingerprint>.json  # file list of one exact dataset version
  datasets/names/cylinder-kh/v1.json  # a name for a stored dataset: fingerprint, size, who, when
  blobs/sha256/ab/abcdef...    # data files, each stored once by content hash
```

On Azure, the layout is the same, under `akte/` in the container.

The manifest records the run id, task, profile and definition version, the build form, time, user and host, message, tags, params (flattened from your YAML/JSON/TOML configs) and metrics (every number in your metrics file). It also records the git commit, branch, remote and dirty flag, plus every file and data file with its size and SHA-256.

## Design rules (keep them as it grows)

1. **Runs are immutable.** A run is never edited after it's pushed: you push a new one instead. Manifests can then be cached forever (`~/.cache/akte`), and concurrent pushes can't clash.
2. **The manifest is written last.** It acts as the commit. An interrupted push leaves an invisible half-run, never a broken one.
3. **Data is content-addressed.** Each data file is stored once under its hash and shared by every run and project. Pushing an unchanged dataset uploads nothing.
4. **Aliases are the only objects that change.** With versioning on (bucket versioning on S3, blob versioning on Azure), every past target of `production` is kept at no extra effort.
5. **No database.** Listing is a prefix listing plus cached manifests. Add an index (SQLite/DuckDB) only when that gets slow.
6. **Library first.** The CLI only parses arguments and prints. The logic lives in `vault.py`. Storage is behind the small `Store` interface in `store.py` (S3 there, Azure in `azure_store.py`), so GCS or a local disk needs one more class.
7. **Keys stay private.** They never go in `config.toml` or `.akte.toml`, which people share and commit. `akte init --global` keeps them in `credentials.toml`, which only you can read, and `akte logout` deletes them.

## Bucket setup (recommended)

### AWS S3

- Block all public access and turn on default encryption (SSE-S3 or SSE-KMS).
- Turn on versioning. It keeps alias history and protects against accidental deletes.
- Add lifecycle rules: abort incomplete multipart uploads after about 7 days, and move old runs to cheaper storage classes.
- IAM: grant `s3:ListBucket` on the bucket, plus `s3:GetObject`, `s3:PutObject` and `s3:DeleteObject` on `akte/*`. An IAM user with only these rights gives a good key for `akte init --global`.

For S3-compatible stores (MinIO, R2, Ceph), run `akte init --global --bucket NAME --endpoint-url http://localhost:9000`. A local MinIO is also handy for trying things out. `akte init --global` asks for their access keys too.

### Azure Blob Storage

- Install the extra: `uv tool install ".[azure]"` (or `pip install 'akte[azure]'`).
- Make a storage account and a private container in it. akte doesn't make the container.
- Turn on blob versioning or soft delete. It keeps alias history and protects against accidental deletes.
- Key: make a SAS token for the container with read, write, delete and list rights (`sp=rwdl`), and give it to `akte init --global`. An account key works too, but it opens the whole account.
- Add a lifecycle rule that moves old runs to the cool or cold tier. Azure deletes the uncommitted blocks of an interrupted upload after 7 days by itself.

`--endpoint-url` takes another blob endpoint too, for example the Azurite emulator's `http://127.0.0.1:10000/devstoreaccount1`.

## Known limits and next steps

- Profiles ship with the tool, so adding one means a new release. Move them to a bucket folder only maintainers can write to if a team needs faster changes.
- A definition update (a version bump in akte.yaml) overwrites `project.json` without a conditional write. Two people bumping at once is the one race left.
- `rm` and `gc` aren't there yet: deleting runs, then the blobs that no run references.
- Datasets with very many small files: every file is hashed on each push. Push shards or archives, or add a local hash cache keyed by (path, size, mtime).
- Lockfiles are taken from the folder you push from. The CLI can't see your training environment any other way.
- `git/diff.patch` covers tracked files only.
- If several people promote at once, make alias updates compare-and-swap with conditional writes (`If-Match`, on S3 and Azure).
- Ideas: a training callback (PyTorch Lightning, HF Trainer), a config diff, DuckDB queries over manifests, a small web UI, notifications on promote.

## Upgrading from mlvault

akte was called mlvault before version 0.3.0. akte doesn't read the old names, and it prints a hint when it finds them:

- Rename `.mlvault.toml` to `.akte.toml`, and `mlvault.yaml` to `akte.yaml`, in each project folder.
- Move `~/.config/mlvault/config.toml` to `~/.config/akte/config.toml`.
- Rename `MLVAULT_*` environment variables to `AKTE_*`.
- The default folder in the bucket is now `akte/`. To keep using runs stored under `mlvault/`, set `prefix = "mlvault"` in your config, or copy the objects: `aws s3 sync s3://BUCKET/mlvault/ s3://BUCKET/akte/`.

## License

Apache License 2.0: see [LICENSE](LICENSE). Copies and derived works must keep the attribution in [NOTICE](NOTICE). The task catalog in `src/akte/data/` comes from `@huggingface/tasks` under the MIT License (`src/akte/data/HF_TASKS_LICENSE`).
