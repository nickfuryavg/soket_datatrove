"""Text (parquet or jsonl) -> Megatron .bin/.idx on Slurm, written with the datatrove blocks directly (like
examples/tokenize_c4.py).

Stages, each one SlurmPipelineExecutor (one Slurm job array):
    1. tokenize  Parquet/JsonlReader + MegatronTokenizer -> <IDXBIN>/<bucket>/*.bin/.idx (+ tokenized parquet)
    2. verify    MegatronOutputVerifier                  -> <IDXBIN>/_verify/  (.bin/.idx vs parquet and manifests)
    3. combine   MegatronShardMerger       (optional)    -> <IDXBIN>_combined/ (merged shards)
    4. validate  MegatronShardValidator                  -> <shards>/_validation/ (every document)
    5. checks    MegatronPipelineChecks                  -> <IDXBIN>/pipeline_summary.json (passed: true/false)

verify and combine both start when tokenize ends, validate waits for combine, checks waits for verify and validate.
Run it on a login node; it returns once the jobs are submitted. The same pipeline from a YAML file: config.yaml here.

    python scripts/megatron_tokenize/tokenize_megatron.py                      # settings below
    python scripts/megatron_tokenize/tokenize_megatron.py --input /data/text --idxbin /data/idxbin --tasks 280

After scripts/nl_filter/filter_nl_multilingual.py (parquet with id and text in <output>/output/<language>/):
--per-folder runs the stages above for every folder that has input files, each into its own <IDXBIN>/<language>/:

    python scripts/megatron_tokenize/tokenize_megatron.py --per-folder --id-key id --quality-key none \
        --input /data/nl_filter/output --idxbin /data/idxbin --parquet none
"""

import argparse
import fnmatch
import os

from datatrove.executor.slurm import SlurmPipelineExecutor
from datatrove.pipeline.readers import JsonlReader, ParquetReader
from datatrove.pipeline.tokens import EmptyTextAdapter, MegatronShardMerger, MegatronShardValidator, MegatronTokenizer
from datatrove.pipeline.tokens.megatron_config import (
    CombineConfig,
    InputConfig,
    MegatronPipelineChecks,
    MegatronTokenizeConfig,
    MultiDependencySlurmExecutor,
    OutputConfig,
    TokenizerConfig,
)
from datatrove.pipeline.tokens.megatron_verify import MegatronOutputVerifier


# ---------------------------------------------------------------- settings
INPUT = "/data/text/my_topic"  # text parquet: uuid, text, quality_label (or jsonl: id, text)
INPUT_FORMAT = "parquet"  # parquet | jsonl
ID_KEY = None  # id column (None = uuid for parquet, id for jsonl; the filter's parquet output has id)
QUALITY_KEY = None  # column for the high/low split (None = quality_label for parquet, none for jsonl)
IDXBIN = "/data/idxbin/my_topic"  # .bin/.idx output
PARQUET = "/data/tokenized/my_topic"  # tokenized parquet output (None = not written)
TOKENIZER = "/path/to/tokenizer.model"  # SentencePiece .model or HF tokenizer.json
VOCAB_SIZE, BOS_ID, EOS_ID = 256000, 1, 2
COMBINE = True  # merge the shards of each bucket
COMBINE_TARGET_SIZE = "16GB"  # max .bin per merged shard; None = one merged shard per bucket
TARGET_SHARD_SIZE = "20GB"  # max .bin per tokenizer shard

TASKS = 140  # tokenize tasks (e.g. ~10 nodes x 14); keep it fixed when re-running
CHECK_TASKS = 32  # tasks of the verify, combine and validate stages
WORKERS = -1  # array tasks running at the same time (-1 = no limit)
CPUS_PER_TASK = 8  # CPUs per tokenize task (also its tokenizer threads)
PARTITION = "defq"
TIME = "24:00:00"
VENV = "/path/to/datadrove/.venv/bin/activate"  # environment the jobs activate (None = none)
JOB_NAME = "megatron"


def parse_args() -> argparse.Namespace:
    """Command-line overrides of the settings above."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", default=INPUT)
    parser.add_argument("--input-format", choices=("parquet", "jsonl"), default=INPUT_FORMAT)
    parser.add_argument("--id-key", default=ID_KEY, help="id column (default: uuid for parquet, id for jsonl)")
    parser.add_argument(
        "--quality-key",
        default=QUALITY_KEY,
        help="column for the high/low split; 'none' = no split (default: quality_label for parquet, none for jsonl)",
    )
    parser.add_argument(
        "--per-folder",
        action="store_true",
        help="tokenize every folder under --input that has input files into <idxbin>/<its path> (e.g. web/hin_Deva)",
    )
    parser.add_argument("--idxbin", default=IDXBIN)
    parser.add_argument("--parquet", default=PARQUET, help="'none' = no tokenized parquet")
    parser.add_argument("--tokenizer", default=TOKENIZER)
    parser.add_argument("--vocab-size", type=int, default=VOCAB_SIZE)
    parser.add_argument("--no-combine", dest="combine", action="store_false", default=COMBINE)
    parser.add_argument("--shard-size", default=TARGET_SHARD_SIZE, help="max .bin per tokenizer shard")
    parser.add_argument("--combine-target-size", default=COMBINE_TARGET_SIZE, help="max .bin per merged shard")
    parser.add_argument("--tasks", type=int, default=TASKS)
    parser.add_argument("--workers", type=int, default=WORKERS)
    parser.add_argument("--partition", default=PARTITION)
    parser.add_argument("--venv", default=VENV, help="'none' = do not activate an environment")
    parser.add_argument("--nodelist", default=None, help="run every job on these nodes, e.g. node121")
    args = parser.parse_args()
    args.parquet = None if str(args.parquet).lower() == "none" else args.parquet
    args.venv = None if str(args.venv).lower() == "none" else args.venv
    _, default_id, default_quality = READ[args.input_format]
    args.id_key = args.id_key or default_id
    args.quality_key = default_quality if args.quality_key is None else args.quality_key
    args.quality_key = None if str(args.quality_key).lower() == "none" else args.quality_key
    return args


# what each input format reads: (files, id field, quality field used for the high/low split)
READ = {"parquet": ("**/*.parquet", "uuid", "quality_label"), "jsonl": ("**/*.jsonl*", "id", None)}


def input_folders(root: str, input_format: str) -> list[str]:
    """Folders under root (relative paths, e.g. web/hin_Deva) that directly contain input files."""
    pattern = READ[input_format][0].split("/")[-1]
    return sorted(
        os.path.relpath(folder, root)
        for folder, _, files in os.walk(root)
        if any(fnmatch.fnmatch(name, pattern) for name in files)
    )


def submit(args: argparse.Namespace, source: str, idxbin: str, parquet: str | None, job_name: str):
    """The 5 stages for one input folder; returns the last one (checks.run() submits them all)."""
    glob, id_key, quality_key = READ[args.input_format][0], args.id_key, args.quality_key
    reader = JsonlReader if args.input_format == "jsonl" else ParquetReader
    combined = f"{idxbin.rstrip('/')}_combined"
    shards = combined if args.combine else idxbin  # what validate checks
    slurm = {  # the same for every stage
        "workers": args.workers,
        "partition": args.partition,
        "time": TIME,
        "mem_per_cpu_gb": 4,
        "venv_path": args.venv,
        "sbatch_args": {"nodelist": args.nodelist} if args.nodelist else {},
    }

    # 1. tokenize
    tokenize = SlurmPipelineExecutor(
        job_name=f"{job_name}_tokenize",
        pipeline=[
            reader(
                source,
                glob_pattern=glob,
                text_key="text",
                id_key=id_key,
                adapter=EmptyTextAdapter(metadata_keys=[quality_key] if quality_key else []),
            ),
            MegatronTokenizer(
                output_folder=idxbin,
                parquet_folder=parquet,
                tokenizer_name_or_path=args.tokenizer,
                vocab_size=args.vocab_size,
                bos_id=BOS_ID,
                eos_id=EOS_ID,
                bos_token="<BOS>",  # HF tokenizer.json only: check these tokens have BOS_ID / EOS_ID
                eos_token="<EOS>",
                quality_key=quality_key,  # None = no high/low split
                target_shard_size=args.shard_size,
                num_threads=CPUS_PER_TASK,
            ),
        ],
        tasks=args.tasks,
        cpus_per_task=CPUS_PER_TASK,
        logging_dir=os.path.join(idxbin, "_datatrove_logs_tokenize"),
        **slurm,
    )

    # 2. verify: .bin/.idx against the tokenized parquet and the manifests; no special ids inside documents
    verify = SlurmPipelineExecutor(
        job_name=f"{job_name}_verify",
        pipeline=[MegatronOutputVerifier(idxbin, os.path.join(idxbin, "_verify"), parquet, args.tokenizer)],
        tasks=min(args.tasks, CHECK_TASKS),
        cpus_per_task=4,
        logging_dir=os.path.join(idxbin, "_datatrove_logs_verify"),
        depends=tokenize,
        **slurm,
    )

    # 3. combine (optional): plans from the tokenizer manifests when it starts
    if args.combine:
        combine = SlurmPipelineExecutor(
            job_name=f"{job_name}_combine",
            pipeline=[MegatronShardMerger(None, combined, args.combine_target_size, lazy=True, idxbin_root=idxbin)],
            tasks=CHECK_TASKS,
            cpus_per_task=4,
            logging_dir=os.path.join(idxbin, "_datatrove_logs_combine"),
            depends=tokenize,  # runs at the same time as verify
            **slurm,
        )

    # 4. validate: every document of the final shards
    validate = SlurmPipelineExecutor(
        job_name=f"{job_name}_validate",
        pipeline=[
            MegatronShardValidator(
                shards,
                os.path.join(shards, "_validation"),
                args.vocab_size,
                BOS_ID,
                EOS_ID,
                lazy=True,
                manifest_root=None if args.combine else idxbin,
                combine_plan=os.path.join(combined, "combine_plan.json") if args.combine else None,
            )
        ],
        tasks=CHECK_TASKS,
        cpus_per_task=4,
        logging_dir=os.path.join(idxbin, "_datatrove_logs_validate"),
        depends=combine if args.combine else tokenize,
        **slurm,
    )

    # 5. checks: totals across the stages -> pipeline_summary.json; the job fails if any check fails.
    # It waits for two jobs (validate and verify): SlurmPipelineExecutor takes one `depends`, so this stage uses
    # MultiDependencySlurmExecutor, a SlurmPipelineExecutor that also waits for `extra_depends`.
    summary = MegatronTokenizeConfig(
        input=InputConfig(path=source, format=args.input_format, id_key=id_key, quality_key=quality_key),
        output=OutputConfig(idxbin=idxbin, parquet=parquet),
        tokenizer=TokenizerConfig(path=args.tokenizer, vocab_size=args.vocab_size, bos_id=BOS_ID, eos_id=EOS_ID),
        combine=CombineConfig(enabled=args.combine, output=combined),
    )
    checks = MultiDependencySlurmExecutor(
        job_name=f"{job_name}_checks",
        pipeline=[MegatronPipelineChecks(summary)],
        tasks=1,
        cpus_per_task=1,
        logging_dir=os.path.join(idxbin, "_datatrove_logs_checks"),
        depends=validate,
        extra_depends=[verify],
        **{**slurm, "time": "02:00:00"},
    )

    return checks


def main() -> None:
    args = parse_args()
    if not args.per_folder:
        jobs = [(args.input, args.idxbin, args.parquet, JOB_NAME)]
    else:
        folders = input_folders(args.input, args.input_format)
        if not folders:
            raise SystemExit(f"no {READ[args.input_format][0]} files under {args.input}")
        jobs = [
            (
                os.path.join(args.input, folder),
                os.path.join(args.idxbin, folder),
                os.path.join(args.parquet, folder) if args.parquet else None,
                f"{JOB_NAME}_{folder.replace(os.sep, '_')}",
            )
            for folder in folders
        ]
    for source, idxbin, parquet, job_name in jobs:
        # submits every job array of this folder: each executor first submits the ones it depends on
        submit(args, source, idxbin, parquet, job_name).run()
        print(f"submitted {job_name}: {source} -> {idxbin}")


if __name__ == "__main__":
    main()
