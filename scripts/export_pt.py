"""Write a .pt copy of a run's adapter: the checkpoint as one PyTorch file.

train.py saves the adapter as the peft library does, in two files: adapter_model.safetensors (the trained tensors) and
adapter_config.json (rank, alpha, which matrices carry an adapter). This script writes <run>/adapter.pt, a plain
torch.save of one dict:
  state_dict      {name: tensor}: the adapter's tensors, with the same names and values as in adapter_model.safetensors
  adapter_config  the content of adapter_config.json
  base_model      the name of the base model the adapter was trained on
  run_config      the arguments of the training run (config.json without the logs), when the run folder has one
The base model's own weights are in neither file: both hold only what was trained, and both need the base model.
The dict holds tensors and plain values only, so torch.load reads it with weights_only=True (no code is run).

Usage:
  python scripts/export_pt.py runs/final            write runs/final/adapter.pt
  python scripts/export_pt.py runs/final --check    write it, read it back and compare every tensor with the
                                                    safetensors file
Neither loads a model. load_pt() below puts the .pt into the base model; the two ways of loading are printed.
"""
import json, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import torch
from safetensors.torch import load_file

NAME = "adapter.pt"
RUN_KEYS_LEFT_OUT = ("final_probe", "provenance")     # logs of the run, not part of the checkpoint


def export(run):
    """Write <run>/adapter.pt from the adapter files in the run folder; returns its path."""
    run = pathlib.Path(run)
    state = load_file(str(run / "adapter_model.safetensors"))
    adapter_config = json.loads((run / "adapter_config.json").read_text())
    base = adapter_config["base_model_name_or_path"]
    run_config = None
    if (run / "config.json").exists():
        run_config = {k: v for k, v in json.loads((run / "config.json").read_text()).items() if k not in RUN_KEYS_LEFT_OUT}
        assert run_config.get("model", base) == base, f"config.json names {run_config['model']}, adapter_config.json names {base}"
    torch.save({"state_dict": state, "adapter_config": adapter_config, "base_model": base, "run_config": run_config}, run / NAME)
    return run / NAME


def check(run):
    """Read <run>/adapter.pt back and compare it with the safetensors file: the same names, and for every name the
    same shape, type and values. Returns a line that says what was compared; stops with an error at any difference."""
    run = pathlib.Path(run)
    saved = torch.load(run / NAME, map_location="cpu", weights_only=True)
    state, reference = saved["state_dict"], load_file(str(run / "adapter_model.safetensors"))
    assert set(state) == set(reference), f"names differ: {sorted(set(state) ^ set(reference))[:5]}"
    assert list(state) == list(reference), "the tensors are not in the same order"
    for name, tensor in reference.items():
        assert state[name].shape == tensor.shape and state[name].dtype == tensor.dtype, f"{name}: shape or type differs"
        assert torch.equal(state[name], tensor), f"{name}: values differ"
    assert saved["adapter_config"] == json.loads((run / "adapter_config.json").read_text()), "adapter_config differs"
    assert saved["base_model"] == saved["adapter_config"]["base_model_name_or_path"]
    return (f"check passed: {len(reference)} tensors ({sum(t.numel() for t in reference.values()):,} numbers, "
            f"{', '.join(sorted({str(t.dtype).replace('torch.', '') for t in reference.values()}))}) have the same names, "
            f"shapes, types and values in {NAME} and adapter_model.safetensors; the adapter configuration is the same")


def load_pt(path):
    """The base model with the adapter of a .pt file written by this script, and its tokenizer: (model, tokenizer), as
    etlib.load_model(base, adapter=run folder) returns them. The base model is downloaded if it is not on disk.
    The adapter is built empty from the stored configuration, then filled with the stored tensors; an adapter tensor
    the model has no place for, or an adapter place left unfilled, is an error."""
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
    import etlib as E
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model, tok = E.load_model(saved["base_model"])
    model = get_peft_model(model, LoraConfig.from_peft_type(**saved["adapter_config"]))
    result = set_peft_model_state_dict(model, saved["state_dict"])
    unfilled = [k for k in result.missing_keys if "lora_" in k]
    assert not result.unexpected_keys and not unfilled, f"adapter does not fit the model: {result.unexpected_keys[:3]} {unfilled[:3]}"
    return model.eval(), tok


def how_to_load(run):
    base = json.loads((pathlib.Path(run) / "adapter_config.json").read_text())["base_model_name_or_path"]
    return f"""Two ways of loading (both give the same model; the base model {base} is downloaded when needed):

1. The adapter folder, with the peft library:
     from transformers import AutoModelForCausalLM, AutoTokenizer
     from peft import PeftModel
     tok = AutoTokenizer.from_pretrained("{base}")
     model = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained("{base}"), "{run}").eval()

2. The .pt file:
     import torch
     from transformers import AutoModelForCausalLM, AutoTokenizer
     from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
     saved = torch.load("{pathlib.Path(run) / NAME}", map_location="cpu", weights_only=True)
     tok = AutoTokenizer.from_pretrained(saved["base_model"])
     model = get_peft_model(AutoModelForCausalLM.from_pretrained(saved["base_model"]),
                            LoraConfig.from_peft_type(**saved["adapter_config"]))
     set_peft_model_state_dict(model, saved["state_dict"])
     model.eval()
   or, from the project root, with the device and number type this project uses:
     import sys; sys.path.insert(0, "scripts")
     from export_pt import load_pt
     model, tok = load_pt("{pathlib.Path(run) / NAME}")"""


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) != 1:
        sys.exit(__doc__)
    path = export(args[0])
    print(f"wrote {path} ({path.stat().st_size / 1e6:.1f} MB; adapter_model.safetensors is "
          f"{(path.parent / 'adapter_model.safetensors').stat().st_size / 1e6:.1f} MB)")
    if "--check" in sys.argv:
        print(check(args[0]))
    print()
    print(how_to_load(args[0]))
