import gzip
import importlib.util
import os
import shutil
import tempfile
import unittest

import yaml

from datatrove.data import Document
from datatrove.pipeline.extractors import Trafilatura
from datatrove.pipeline.filters import (
    C4QualityFilter,
    FineWebQualityFilter,
    GopherQualityFilter,
    GopherRepetitionFilter,
    LambdaFilter,
    LanguageFilter,
    PerLanguageFilter,
    URLFilter,
)
from datatrove.pipeline.formatters import FTFYFormatter, PIIFormatter, SymbolLinesFormatter
from datatrove.pipeline.readers import WarcReader
from datatrove.pipeline.writers import JsonlWriter, ParquetWriter

from ...utils import require_nltk


ROOT = os.path.join(os.path.dirname(__file__), "../../..")
CONFIGS = os.path.join(ROOT, "scripts/configs/fineweb2_languages")
SCRIPT = os.path.join(ROOT, "scripts/nl_filter/filter_nl_multilingual.py")
SCRIPT_CONFIG = os.path.join(ROOT, "scripts/configs/filter_nl_multilingual.yaml")


def doc(lang_script: str, score: float = 1.0, text: str = "some text") -> Document:
    lang, script = lang_script.split("_")
    return Document(text=text, id="1", metadata={"language": lang, "language_script": script, "language_score": score})


@require_nltk
class TestPerLanguageFilter(unittest.TestCase):
    def test_fineweb2_language_uses_its_config(self):
        filters = PerLanguageFilter(CONFIGS).get_filters("hin_Deva")
        with open(f"{CONFIGS}/hin_Deva.yml") as f:
            config = yaml.safe_load(f)
        self.assertEqual(
            [name for name, _ in filters], ["language_score", "gopher_rep", "fineweb_qual", "gopher_qual"]
        )
        self.assertEqual(
            [type(f) for _, f in filters],
            [LambdaFilter, GopherRepetitionFilter, FineWebQualityFilter, GopherQualityFilter],
        )
        gopher_rep, fineweb_qual, gopher_qual = (f for _, f in filters[1:])
        self.assertEqual(gopher_rep.dup_line_frac, config["dup_line_frac"])
        self.assertEqual(gopher_rep.dup_para_frac, 0)  # disabled in FineWeb-2
        self.assertEqual(fineweb_qual.line_punct_thr, config["line_punct_thr"])
        self.assertEqual(fineweb_qual.char_duplicates_ratio, 0.1)
        self.assertEqual(gopher_qual.stop_words, set(config["stopwords"]))
        self.assertEqual(gopher_qual.language, "hin_Deva")

    def test_english_uses_fineweb_filters(self):
        filters = PerLanguageFilter(CONFIGS).get_filters("eng_Latn")
        self.assertIn(C4QualityFilter, [type(f) for _, f in filters])
        self.assertFalse(dict(filters)["c4"].filter_no_terminal_punct)

    def test_missing_config_folder_fails(self):
        with self.assertRaises(FileNotFoundError):
            PerLanguageFilter("/no/such/folder")

    def test_drop_reasons(self):
        step = PerLanguageFilter(CONFIGS, languages=["hin_Deva", "xyz_Latn"])
        self.assertEqual(step.filter(doc("tel_Telu")), (False, "not_selected"))
        self.assertEqual(step.filter(doc("xyz_Latn")), (False, "no_config"))
        with open(f"{CONFIGS}/hin_Deva.yml") as f:
            min_score = yaml.safe_load(f)["language_score"]
        self.assertEqual(step.filter(doc("hin_Deva", score=min_score - 0.01)), (False, "language_score"))
        # a 2-word text: the first quality filter in the FineWeb-2 order (gopher_rep) drops it
        self.assertEqual(step.filter(doc("hin_Deva", text="बहुत छोटा")), (False, "gopher_rep"))

    def test_dropped_documents_saved_by_reason_and_language(self):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp)
        step = PerLanguageFilter(
            CONFIGS,
            languages=["hin_Deva"],
            exclusion_writer=JsonlWriter(
                tmp, output_filename="${filter_reason}/${language}_${language_script}/${rank}.jsonl.gz"
            ),
        )
        self.assertEqual(list(step.run([doc("tel_Telu"), doc("hin_Deva", score=0.1)])), [])
        for folder in ("not_selected/tel_Telu", "language_score/hin_Deva"):
            with gzip.open(f"{tmp}/{folder}/00000.jsonl.gz", "rt") as f:
                self.assertEqual(len(f.readlines()), 1)


class TestFilterNlMultilingualScript(unittest.TestCase):
    def test_pipeline(self):
        spec = importlib.util.spec_from_file_location("filter_nl_multilingual", SCRIPT)
        script = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(script)
        with open(SCRIPT_CONFIG) as f:
            config = yaml.safe_load(f)
        config["output"] = "/out"
        config["language_configs"] = os.path.abspath(CONFIGS)
        executor = script.build_executor(config)
        self.assertEqual(
            [type(step) for step in executor.pipeline],
            [
                WarcReader,
                URLFilter,
                Trafilatura,
                LanguageFilter,
                PerLanguageFilter,
                FTFYFormatter,
                PIIFormatter,
                SymbolLinesFormatter,
                ParquetWriter,
            ],
        )
        lid, per_language = executor.pipeline[3], executor.pipeline[4]
        self.assertEqual((lid.backend, lid.label_only), ("glotlid", True))
        self.assertEqual(per_language.config_folder, os.path.abspath(CONFIGS))
        self.assertEqual(per_language.exclusion_writer.output_folder.path, "/out/removed")
        self.assertEqual(executor.pipeline[-1].output_folder.path, "/out/output")


if __name__ == "__main__":
    unittest.main()
