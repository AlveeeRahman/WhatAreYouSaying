"""Paths, seeds and pinned model revisions shared by the study steps."""
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PAPER = REPO / "paper"
RESULTS = PAPER / "results"
CACHE = REPO / "experiments/cache/neurips"
LIBRISPEECH = REPO / "experiments/cache/librispeech/LibriSpeech"
SR = 16000

SEEDS = dict(split=8101, build=8102, bootstrap=8201, sample=8301, operators=8401)

REVISIONS = {
    "openai/whisper-tiny": "169d4a4341b33bc18d8881c4b69c2e104e1cc0af",
    "openai/whisper-base": "e37978b90ca9030d5170a5c07aadb050351a65bb",
    "openai/whisper-small": "973afd24965f72e36ca33b3055d56a652f456b4d",
    "openai/whisper-large-v3": "06f233fe06e710322aca913c1bc4249a0d71fce1",
    "Qwen/Qwen3-4B": "1cfa9a7208912126459214e8b04321603b3df60c",
    "microsoft/Phi-4-mini-instruct": "cfbefacb99257ffa30c83adab238a50856ac3083",
}
WHISPERS = ("openai/whisper-tiny", "openai/whisper-base", "openai/whisper-small", "openai/whisper-large-v3")


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=float) + "\n")


def provenance(path, dirty_at_start, **kw):
    """A provenance record with the state of the code when the step started (the step writes tracked
    result files, so the state at its end would always read as changed)."""
    from ways import provenance as prov

    m = prov.manifest(**kw)
    m["code_dirty"] = dirty_at_start
    write_json(path, m)
    return m
