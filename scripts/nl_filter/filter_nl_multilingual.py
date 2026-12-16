"""
This file runs the filtering of FineWeb 2 (https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) on Common Crawl
WARC files, for all languages at once (code: https://github.com/huggingface/fineweb-2), then removes near-duplicates
in each language.

1. filter job: we extract the text of every page and find its language with GlotLID; every page goes through the
   filters of its own language, with the thresholds of scripts/configs/fineweb2_languages/<language>_<script>.yml
   (english uses the FineWeb filters); final touches: ftfy, pii removal, table artifacts
   -> filtered/<language>/*.parquet   (output/<language>/ directly if dedup is off)
2. dedup: for every language, MinHash deduplication as in FineWeb-2 (4 Slurm jobs, each one waits for the one
   before it)                                                    -> output/<language>/*.parquet

Run it on the login node, it only submits the Slurm jobs (the dedup jobs wait for the filter job):
    python scripts/nl_filter/filter_nl_multilingual.py --config scripts/configs/filter_nl_multilingual.yaml
With languages: null (all languages) the languages are only known once the filter job is done: then run, after it,
    python scripts/nl_filter/filter_nl_multilingual.py --config ... --dedup-only
to deduplicate every language folder in filtered/.

Next: scripts/megatron_tokenize/tokenize_megatron.py --per-folder --id-key id --quality-key none
    --input <output>/output --idxbin ...   (one Megatron dataset per language)

Needs the word tokenizers of all languages: uv pip install -e ".[io,processing,multilingual]"
"""

import argparse
import os

import yaml

from datatrove.executor.slurm import SlurmPipelineExecutor
from datatrove.pipeline.dedup import MinhashDedupCluster, MinhashDedupFilter, MinhashDedupSignature
from datatrove.pipeline.dedup.minhash import MinhashConfig, MinhashDedupBuckets
from datatrove.pipeline.extractors import Trafilatura
from datatrove.pipeline.filters import LanguageFilter, PerLanguageFilter, URLFilter
from datatrove.pipeline.formatters import FTFYFormatter, PIIFormatter, SymbolLinesFormatter
from datatrove.pipeline.readers import ParquetReader, WarcReader
from datatrove.pipeline.writers import JsonlWriter, ParquetWriter
from datatrove.utils.hashing import HashConfig


# FineWeb-2's MinHash settings: 14 buckets x 8 hashes of 5-word n-grams
MINHASH = MinhashConfig(
    hash_config=HashConfig(hash_fc="xxhash", precision=64), num_buckets=14, hashes_per_bucket=8, n_grams=5
)
PLACEHOLDER = "placeholder.parquet"  # empty file, see add_placeholders


def slurm_args(config: dict) -> dict:
    slurm = config["slurm"]
    return {
        "workers": slurm["workers"],
        "partition": slurm["partition"],
        "venv_path": slurm["venv_path"],  # python environment the slurm jobs activate
        # extra sbatch options, e.g. {"nodelist": "soketlab-slurm[042,081]"} to run only on those nodes
        "sbatch_args": slurm.get("sbatch_args") or {},
    }


def dedup_enabled(config: dict) -> bool:
    return config.get("dedup", {}).get("enabled", False)


def build_executor(config: dict) -> SlurmPipelineExecutor:
    """The filter job: WARC -> text -> language -> that language's filters -> parquet per language."""
    out = config["output"].rstrip("/")
    slurm = config["slurm"]
    kept = f"{out}/filtered" if dedup_enabled(config) else f"{out}/output"

    return SlurmPipelineExecutor(
        job_name=slurm["job_name"],
        pipeline=[
            WarcReader(
                config["input"]["path"],
                glob_pattern=config["input"]["glob"],  # we want the warc files
                limit=config["input"]["limit"],  # max documents per task, -1 = all (use a small number to test)
            ),
            URLFilter(
                exclusion_writer=JsonlWriter(
                    f"{out}/removed/url",
                    output_filename="${rank}.jsonl",
                    compression=None,  # plain jsonl, no gzip
                )
            ),
            Trafilatura(favour_precision=True),
            # GlotLID only labels the language and script (e.g. hin + Deva), it does not remove anything
            LanguageFilter(backend="glotlid", label_only=True),
            # the filters of each page's language
            PerLanguageFilter(
                config_folder=config["language_configs"],
                languages=config["languages"],
                # e.g. anp_Deva -> hin_Deva: GlotLID often labels Hindi as a close Hindi-belt language
                language_aliases=config.get("language_aliases"),
                exclusion_writer=JsonlWriter(
                    f"{out}/removed",
                    # folder structure: reason/language/file, e.g. removed/gopher_qual/hin_Deva/00000.jsonl
                    output_filename="${filter_reason}/${language}_${language_script}/${rank}.jsonl",
                    compression=None,
                ),
            ),
            FTFYFormatter(),  # fix encoding issues. Important in a multilingual setting
            PIIFormatter(),  # remove PII
            SymbolLinesFormatter(symbols_to_remove=["|"], replace_char="\n"),  # fix trafilatura table artifacts
            ParquetWriter(
                kept,
                output_filename="${language}_${language_script}/${rank}.parquet",  # one folder per language
            ),
        ],
        tasks=slurm["tasks"],  # keep the same number when you re-run: finished tasks are skipped
        time=slurm["time"],
        cpus_per_task=slurm["cpus_per_task"],
        mem_per_cpu_gb=slurm["mem_per_cpu_gb"],
        logging_dir=f"{out}/logs/filter",  # stats.json: how many documents went in and out of every step
        **slurm_args(config),
    )


def build_dedup_executors(
    config: dict, language: str, depends: SlurmPipelineExecutor | None = None
) -> list[SlurmPipelineExecutor]:
    """MinHash dedup of one language (FineWeb-2 settings): filtered/<language>/ -> output/<language>/.
    The 4 jobs: signatures -> buckets -> clusters -> remove the duplicates; each waits for the one before."""
    out, slurm, dedup = config["output"].rstrip("/"), config["slurm"], config["dedup"]
    filtered, minhash, logs = f"{out}/filtered/{language}", f"{out}/minhash/{language}", f"{out}/logs/{language}"
    name = f"{slurm['job_name']}_{language}"
    # the same number of tasks for jobs 1 and 4: they must read the files in the same way
    tasks = {"tasks": slurm["tasks"], "time": slurm["time"], "mem_per_cpu_gb": slurm["mem_per_cpu_gb"]}

    def reader():
        return ParquetReader(filtered, glob_pattern="*.parquet")

    signatures = SlurmPipelineExecutor(  # 1. a MinHash signature for every page
        job_name=f"{name}_mh1",
        pipeline=[
            reader(),
            # language: the word splitter used to make the n-grams
            MinhashDedupSignature(output_folder=f"{minhash}/signatures", config=MINHASH, language=language),
        ],
        cpus_per_task=slurm["cpus_per_task"],
        logging_dir=f"{logs}/minhash_1_signatures",
        depends=depends,
        **tasks,
        **slurm_args(config),
    )
    buckets = SlurmPipelineExecutor(  # 2. pairs of near-duplicate pages, bucket by bucket
        job_name=f"{name}_mh2",
        pipeline=[
            MinhashDedupBuckets(
                input_folder=f"{minhash}/signatures", output_folder=f"{minhash}/buckets", config=MINHASH
            )
        ],
        tasks=MINHASH.num_buckets * dedup["tasks_per_bucket"],
        time=slurm["time"],
        cpus_per_task=dedup["bucket_cpus_per_task"],
        mem_per_cpu_gb=slurm["mem_per_cpu_gb"],
        logging_dir=f"{logs}/minhash_2_buckets",
        depends=signatures,
        **slurm_args(config),
    )
    clusters = SlurmPipelineExecutor(  # 3. group the duplicates, choose the pages to remove (one task)
        job_name=f"{name}_mh3",
        pipeline=[
            MinhashDedupCluster(
                input_folder=f"{minhash}/buckets", output_folder=f"{minhash}/remove_ids", config=MINHASH
            )
        ],
        tasks=1,
        time=dedup["cluster_time"],
        cpus_per_task=dedup["cluster_cpus_per_task"],
        mem_per_cpu_gb=dedup["cluster_mem_per_cpu_gb"],  # all duplicate pairs of the language are in memory
        logging_dir=f"{logs}/minhash_3_clusters",
        depends=buckets,
        **slurm_args(config),
    )
    remove = SlurmPipelineExecutor(  # 4. drop the duplicates, write the result
        job_name=f"{name}_mh4",
        pipeline=[
            reader(),
            MinhashDedupFilter(
                input_folder=f"{minhash}/remove_ids",
                exclusion_writer=JsonlWriter(
                    f"{out}/removed/dedup/{language}", output_filename="${rank}.jsonl", compression=None
                ),
            ),
            ParquetWriter(f"{out}/output/{language}"),
        ],
        cpus_per_task=slurm["cpus_per_task"],
        logging_dir=f"{logs}/minhash_4_filter",
        depends=clusters,
        **tasks,
        **slurm_args(config),
    )
    return [signatures, buckets, clusters, remove]


def build_executors(config: dict, dedup_languages: list[str] | None = None) -> list[SlurmPipelineExecutor]:
    """Every Slurm job in the order they run: the filter job, then the 4 dedup jobs of each language
    (config languages, or dedup_languages). With dedup_languages, only the dedup jobs (the filter job is done)."""
    if dedup_languages is not None:
        return [ex for language in dedup_languages for ex in build_dedup_executors(config, language)]
    executors = [build_executor(config)]
    if dedup_enabled(config) and config["languages"]:
        for language in config["languages"]:
            executors += build_dedup_executors(config, language, depends=executors[0])
    return executors


def add_placeholders(executors: list[SlurmPipelineExecutor]) -> None:
    """Put an empty parquet file in the folder every dedup job reads (filtered/<language>/).

    A reader stops with "No files found" on an empty folder, so a language with no kept pages would make its dedup
    jobs fail. With this file they just read 0 pages (and write nothing to output/)."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    empty = pa.table({"text": pa.array([], pa.string()), "id": pa.array([], pa.string())})
    for executor in executors:
        reader = executor.pipeline[0]
        if isinstance(reader, ParquetReader):
            with reader.data_folder.open(PLACEHOLDER, "wb") as f:
                pq.write_table(empty, f)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--config", required=True, help="YAML config, e.g. scripts/configs/filter_nl_multilingual.yaml"
    )
    parser.add_argument(
        "--dedup-only",
        action="store_true",
        help="only submit the dedup jobs, for every language folder in <output>/filtered/ (after the filter job)",
    )
    args = parser.parse_args()
    with open(args.config) as f:
        config = yaml.safe_load(f)
    # a relative language_configs path is taken from the folder of the yaml file, so it works from any folder
    config["language_configs"] = os.path.join(
        os.path.dirname(os.path.abspath(args.config)), config["language_configs"]
    )

    dedup_languages = None
    if args.dedup_only:
        if not dedup_enabled(config):
            raise SystemExit("--dedup-only needs dedup.enabled: true")
        filtered = os.path.join(config["output"], "filtered")
        dedup_languages = sorted(d for d in os.listdir(filtered) if os.path.isdir(os.path.join(filtered, d)))
    elif dedup_enabled(config) and not config["languages"]:
        print("languages: null: the dedup jobs are not submitted now. When the filter job is done, run this again")
        print("with --dedup-only to deduplicate every language it found.")
    executors = build_executors(config, dedup_languages)
    add_placeholders(executors)
    for executor in executors:  # each one first submits the job it waits for; a submitted job has a job_id
        if executor.job_id is None:
            executor.run()
    for executor in executors:
        print(f"  {executor.job_name}: job {executor.job_id} ({executor.world_size} tasks)")
    print(f"result: {config['output'].rstrip('/')}/output/<language>/*.parquet")


if __name__ == "__main__":
    main()
