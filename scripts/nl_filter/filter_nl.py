"""
This file runs the FineWeb filtering steps (https://huggingface.co/datasets/HuggingFaceFW/fineweb) on Common Crawl
WARC files, on Slurm. It is the first stage of examples/fineweb.py; deduplication is not part of it.

Run it on the login node, it only submits the Slurm job:
    python scripts/nl_filter/filter_nl.py --config scripts/configs/filter_nl.yaml
"""

import argparse

import yaml

from datatrove.executor.slurm import SlurmPipelineExecutor
from datatrove.pipeline.extractors import Trafilatura
from datatrove.pipeline.filters import (
    C4QualityFilter,
    FineWebQualityFilter,
    GopherQualityFilter,
    GopherRepetitionFilter,
    LanguageFilter,
    URLFilter,
)
from datatrove.pipeline.readers import WarcReader
from datatrove.pipeline.writers.jsonl import JsonlWriter


# The filters below need a few packages that are not in the "processing" extra:
#   uv pip install -e ".[io,processing]" spacy requests aiohttp warcio
# spacy is the english word tokenizer, requests/aiohttp download the language id model.
# nltk's "punkt" and "punkt_tab" data must also be downloaded once (nltk.download(...)) on a compute node.


def build_executor(config: dict) -> SlurmPipelineExecutor:
    out = config["output"].rstrip("/")
    removed = f"{out}/removed"  # every filter saves the documents it drops here, in its own folder
    slurm = config["slurm"]

    return SlurmPipelineExecutor(
        job_name=slurm["job_name"],
        pipeline=[
            # read the web pages from the WARC files (one document per page, url in its metadata)
            WarcReader(
                config["input"]["path"],
                glob_pattern=config["input"]["glob"],  # we only want the warc files
                limit=config["input"]["limit"],  # max documents per task, -1 = all (use a small number to test)
            ),
            # drop pages from blocked domains/urls (adult content, etc.)
            URLFilter(exclusion_writer=JsonlWriter(f"{removed}/1_url")),
            # get the main text out of the html. pages with no text are dropped (only counted in the stats)
            Trafilatura(favour_precision=True),
            # keep only the languages we want (FineWeb: english with score >= 0.65)
            LanguageFilter(
                languages=config["languages"],
                exclusion_writer=JsonlWriter(
                    f"{removed}/2_non_english",
                    output_filename="${language}/${rank}.jsonl.gz",  # folder structure: language/file
                ),
            ),
            # drop pages that repeat the same lines, paragraphs or n-grams too much
            GopherRepetitionFilter(exclusion_writer=JsonlWriter(f"{removed}/3_gopher_rep")),
            # drop pages that are too short/long or have too many symbols, bullets or non-words
            GopherQualityFilter(exclusion_writer=JsonlWriter(f"{removed}/4_gopher_qual")),
            # drop pages with lorem ipsum, javascript, "{" and too few sentences.
            # it also removes bad lines (cookie/policy text, very short lines) from the pages it keeps
            C4QualityFilter(
                filter_no_terminal_punct=False,  # as in FineWeb: lines do not need to end with punctuation
                exclusion_writer=JsonlWriter(f"{removed}/5_c4"),
            ),
            # FineWeb's own checks: lines without punctuation, many short lines, duplicated characters
            FineWebQualityFilter(exclusion_writer=JsonlWriter(f"{removed}/6_fineweb_qual")),
            # the pages that passed every filter
            JsonlWriter(f"{out}/output"),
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
    parser.add_argument("--config", required=True, help="YAML config, e.g. scripts/configs/filter_nl.yaml")
    with open(parser.parse_args().config) as f:
        config = yaml.safe_load(f)
    build_executor(config).run()


if __name__ == "__main__":
    main()
