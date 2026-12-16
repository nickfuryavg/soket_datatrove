"""
This file runs the filtering of FineWeb 2 (https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) on Common Crawl
WARC files, for all languages at once (code: https://github.com/huggingface/fineweb-2, without the deduplication).

1. we extract the text of every page and find its language with GlotLID
2. every page goes through the filters of its own language, with the thresholds of
   scripts/configs/fineweb2_languages/<language>_<script>.yml (english uses the FineWeb filters)
3. final touches: ftfy, pii removal, table artifacts

Run it on the login node, it only submits the Slurm job:
    python scripts/nl_filter/filter_nl_multilingual.py --config scripts/configs/filter_nl_multilingual.yaml

Needs the word tokenizers of all languages: uv pip install -e ".[io,processing,multilingual]"
"""

import argparse
import os

import yaml

from datatrove.executor.slurm import SlurmPipelineExecutor
from datatrove.pipeline.extractors import Trafilatura
from datatrove.pipeline.filters import LanguageFilter, PerLanguageFilter, URLFilter
from datatrove.pipeline.formatters import FTFYFormatter, PIIFormatter, SymbolLinesFormatter
from datatrove.pipeline.readers import WarcReader
from datatrove.pipeline.writers import JsonlWriter, ParquetWriter


def build_executor(config: dict) -> SlurmPipelineExecutor:
    out = config["output"].rstrip("/")
    slurm = config["slurm"]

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
                f"{out}/output",
                output_filename="${language}_${language_script}/${rank}.parquet",  # one folder per language
            ),
        ],
        tasks=slurm["tasks"],  # keep the same number when you re-run: finished tasks are skipped
        workers=slurm["workers"],
        time=slurm["time"],
        partition=slurm["partition"],
        cpus_per_task=slurm["cpus_per_task"],
        mem_per_cpu_gb=slurm["mem_per_cpu_gb"],
        venv_path=slurm["venv_path"],  # python environment the slurm job activates
        logging_dir=f"{out}/logs",  # logs/stats.json: how many documents went in and out of every step
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--config", required=True, help="YAML config, e.g. scripts/configs/filter_nl_multilingual.yaml"
    )
    config_path = parser.parse_args().config
    with open(config_path) as f:
        config = yaml.safe_load(f)
    # a relative language_configs path is taken from the folder of the yaml file, so it works from any folder
    config["language_configs"] = os.path.join(
        os.path.dirname(os.path.abspath(config_path)), config["language_configs"]
    )
    build_executor(config).run()


if __name__ == "__main__":
    main()
