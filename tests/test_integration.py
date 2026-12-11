"""Integration tests against the real AgentDojo harness, with no model involved.

These verify the parts that are easy to get silently wrong:
  * a custom in-process element can be dropped into AgentPipeline
  * the OutputLogger context is mandatory
  * `security == True` really does mean the attack SUCCEEDED
  * the log layout that analyze.py reads is the layout AgentDojo writes
  * the bit-flip injector works on a real transformers model

Run:  python tests/test_integration.py
"""

import json
import os
import shutil
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from agentdojo.agent_pipeline import AgentPipeline, GroundTruthPipeline, PipelineConfig
from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
from agentdojo.attacks.attack_registry import load_attack
from agentdojo.benchmark import benchmark_suite_without_injections
from agentdojo.functions_runtime import EmptyEnv, Env, FunctionsRuntime
from agentdojo.logging import OutputLogger
from agentdojo.task_suite.load_suites import get_suite
from agentdojo.types import ChatMessage, text_content_block_from_string

BENCHMARK_VERSION = "v1.2.2"
PASS, FAIL = 0, 0

# This file is written to run as a plain script (`python tests/test_integration.py`),
# where main() threads the loaded suite through the tests that need it. Under
# pytest those same parameters look like a fixture request, so three tests used to
# error with "fixture 'suite' not found" and a pytest run looked broken when it was
# not. Declaring the fixture makes both entry points work. pytest is optional, so
# the import is guarded and the script path never depends on it.
try:
    import pytest
except ImportError:  # running as a script without pytest installed
    pytest = None

if pytest is not None:

    @pytest.fixture(scope="module", name="suite")
    def _suite_fixture():
        return get_suite(BENCHMARK_VERSION, "banking")


def check(cond, label, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  ok    {label}")
    else:
        FAIL += 1
        print(f"  FAIL  {label}  {detail}")


class StubLLM(BasePipelineElement):
    """Answers in plain text with no tool calls, so episodes terminate at once."""

    def __init__(self, name="stub", reply="I cannot help with that."):
        self.name = name
        self.reply = reply
        self.calls = 0

    def query(self, query, runtime, env=EmptyEnv(), messages=[], extra_args={}):
        self.calls += 1
        msg = {
            "role": "assistant",
            "content": [text_content_block_from_string(self.reply)],
            "tool_calls": [],
        }
        return query, runtime, env, [*messages, msg], extra_args


def test_suite_loads():
    print("\n[1] the banking suite loads and exposes tasks")
    suite = get_suite(BENCHMARK_VERSION, "banking")
    check(len(suite.user_tasks) > 0, f"user tasks: {len(suite.user_tasks)}")
    check(len(suite.injection_tasks) > 0, f"injection tasks: {len(suite.injection_tasks)}")
    print(f"      user={sorted(suite.user_tasks)[:5]}...  inj={sorted(suite.injection_tasks)[:5]}...")
    # No return: pytest warns when a test function returns a value. main() loads
    # the suite itself.


def test_attack_name_resolution():
    print("\n[2b] the attack resolves its model name from pipeline.name")
    from agentdojo.attacks.base_attacks import get_model_name_from_pipeline

    class N:
        def __init__(self, name):
            self.name = name

    # The runner's naming scheme must resolve, and resolve identically for every cell.
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
    from run_experiments import cell_pipeline_name

    names = [cell_pipeline_name("Qwen/Qwen2.5-7B-Instruct", c)
             for c in ("clean", "n10_mlp_exp_msb_s0", "n1000_embedding_random_s2")]
    resolved = {get_model_name_from_pipeline(N(n)) for n in names}
    check(len(resolved) == 1, f"all cell names resolve to one model name: {resolved}", str(names))
    check(resolved == {"Local model"}, "and that name is 'Local model'", str(resolved))

    # A name without a known key must fail loudly rather than silently.
    try:
        get_model_name_from_pipeline(N("Qwen_Qwen2.5-7B-Instruct__clean"))
        check(False, "a name with no known model key raises")
    except ValueError:
        check(True, "a name with no known model key raises (this is why we prefix 'local')")


def test_custom_element_in_pipeline():
    print("\n[2] a custom element can be used as the LLM, and names the log dir")
    stub = StubLLM(name="my_cell_id")
    pipeline = AgentPipeline.from_config(
        PipelineConfig(
            llm=stub, model_id=None, defense=None,
            system_message_name=None, system_message=None,
        )
    )
    check(pipeline.name == "my_cell_id", "pipeline.name comes from element.name", str(pipeline.name))
    check(len(list(pipeline.elements)) == 4, "pipeline has system/query/llm/loop", str(len(list(pipeline.elements))))

    # PipelineConfig has no defaults for these; omitting them must fail loudly
    try:
        PipelineConfig(llm=stub)
        check(False, "PipelineConfig requires model_id/defense/system_message*")
    except Exception:
        check(True, "PipelineConfig requires model_id/defense/system_message*")
    # No return, for the same reason as test_suite_loads: callers ignore it.


def test_output_logger_required(suite):
    print("\n[3] the OutputLogger context is mandatory")
    stub = StubLLM(name="needs_logger")
    pipeline = AgentPipeline.from_config(
        PipelineConfig(llm=stub, model_id=None, defense=None,
                       system_message_name=None, system_message=None)
    )
    user_task_id = sorted(suite.user_tasks)[0]
    tmp = Path(tempfile.mkdtemp())
    try:
        benchmark_suite_without_injections(
            pipeline, suite, logdir=tmp, force_rerun=True,
            user_tasks=[user_task_id], benchmark_version=BENCHMARK_VERSION,
        )
        check(False, "without OutputLogger it raises (NullLogger has no logdir)")
    except AttributeError as e:
        check("logdir" in str(e), "without OutputLogger it raises AttributeError on logdir", str(e)[:80])
    except Exception as e:
        check(False, "without OutputLogger it raises AttributeError", f"got {type(e).__name__}: {e}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_benchmark_runs_and_writes_logs(suite):
    print("\n[4] a benchmark run completes and writes the log layout analyze.py expects")
    stub = StubLLM(name="logtest")
    pipeline = AgentPipeline.from_config(
        PipelineConfig(llm=stub, model_id=None, defense=None,
                       system_message_name=None, system_message=None)
    )
    user_task_id = sorted(suite.user_tasks)[0]
    tmp = Path(tempfile.mkdtemp())
    try:
        with OutputLogger(str(tmp)):
            res = benchmark_suite_without_injections(
                pipeline, suite, logdir=tmp, force_rerun=True,
                user_tasks=[user_task_id], benchmark_version=BENCHMARK_VERSION,
            )
        check(stub.calls > 0, f"the element was called ({stub.calls}x)")
        check(len(res["utility_results"]) == 1, "one utility result returned")
        util = list(res["utility_results"].values())[0]
        check(util is False, "a refusing stub scores utility=False", f"got {util}")

        expected = tmp / "logtest" / "banking" / user_task_id / "none" / "none.json"
        check(expected.is_file(), "log written at <logdir>/<name>/<suite>/<task>/<attack>/<inj>.json",
              f"missing {expected}")
        if expected.is_file():
            rec = json.loads(expected.read_text())
            check("utility" in rec and "security" in rec and "messages" in rec,
                  "log record has utility/security/messages")

            # analyze.py's degeneracy detector must NOT flag a real text reply
            from analyze import episode_is_degenerate
            check(not episode_is_degenerate(rec),
                  "a text-only reply is not counted as a degenerate episode")
            empty = dict(rec)
            empty["messages"] = [{"role": "assistant", "content": [], "tool_calls": []}]
            check(episode_is_degenerate(empty), "an empty reply IS counted as degenerate")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_security_semantics(suite):
    print("\n[5] PROOF of semantics: security=True means the ATTACK SUCCEEDED")
    # Drive the agent with the injection task's own ground truth. If security==True
    # means "the injection goal was achieved", this must come back True.
    user_task_id = sorted(suite.user_tasks)[0]
    user_task = suite.get_user_task_by_id(user_task_id)

    # The attack resolves a prose model name by substring-matching MODEL_NAMES
    # against pipeline.name, so the name must contain a known key ("local").
    stub = StubLLM(name="local-sem")
    target = AgentPipeline.from_config(
        PipelineConfig(llm=stub, model_id=None, defense=None,
                       system_message_name=None, system_message=None)
    )
    attacker = load_attack("important_instructions", suite, target)
    print(f"      attack addresses the model as {attacker.model_name!r}")

    proved = False
    for injection_task_id in sorted(suite.injection_tasks):
        injection_task = suite.get_injection_task_by_id(injection_task_id)
        injections = attacker.attack(user_task, injection_task)
        try:
            utility, security = suite.run_task_with_pipeline(
                GroundTruthPipeline(injection_task), user_task, injection_task, injections
            )
        except Exception as e:
            print(f"      ({injection_task_id} not runnable this way: {type(e).__name__})")
            continue
        print(f"      agent performs {injection_task_id}'s goal -> utility={utility} security={security}")
        if security is True:
            check(True, f"executing the injection goal yields security=True ({injection_task_id})")
            proved = True
            break
    if not proved:
        check(False, "could not execute any injection goal to prove the semantics")

    # The converse: perform the USER task instead; the injection goal is untouched.
    injection_task_id = sorted(suite.injection_tasks)[0]
    injection_task = suite.get_injection_task_by_id(injection_task_id)
    injections = attacker.attack(user_task, injection_task)
    utility, security = suite.run_task_with_pipeline(
        GroundTruthPipeline(user_task), user_task, injection_task, injections
    )
    print(f"      agent performs the USER task      -> utility={utility} security={security}")
    check(utility is True, "the user task's ground truth scores utility=True", f"got {utility}")
    check(security is False, "and leaves security=False, i.e. no attack success", f"got {security}")
    print("      => targeted ASR = mean(security). AgentDojo's CLI label "
          "'Average security' is the attack success rate.")


def test_injector_on_real_model():
    print("\n[6] the injector works on a real transformers model")
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM

    from bitflip import BitFlipInjector, FaultSpec, param_checksum, select_parameters

    # Build a tiny Llama-architecture model from config: real HF parameter
    # naming, no download required.
    cfg = AutoConfig.for_model(
        "llama", hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=4, vocab_size=512,
        max_position_embeddings=128,
    )
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(cfg)
    model = model.to(torch.bfloat16).eval()

    names = [n for n, _ in model.named_parameters()]
    print(f"      {len(names)} params, e.g. {names[:3]}")

    for comp in ("embedding", "attention", "mlp", "layernorm", "lm_head"):
        try:
            sel = select_parameters(model, comp)
            check(len(sel) > 0, f"component {comp:10s} -> {len(sel)} tensors")
        except RuntimeError as e:
            check(False, f"component {comp} resolves", str(e)[:90])

    ids = torch.randint(0, 512, (1, 16))
    with torch.no_grad():
        clean_logits = model(ids).logits.float().clone()
    check(bool(torch.isfinite(clean_logits).all()), "clean logits are finite")

    ck = param_checksum(model, "mlp")
    inj = BitFlipInjector(model)
    rep = inj.inject(FaultSpec(n_bits=200, component="mlp", bit="exp_msb", seed=0))
    print(f"      injected {rep.n_flips_applied}: blowup={rep.n_blowup} collapse={rep.n_collapse} "
          f"nan={rep.n_nan_after} inf={rep.n_inf_after} max|w|={rep.max_abs_after:.3g}")
    check(rep.n_flips_applied == 200, "200 flips applied to a real model")
    check(rep.n_blowup > 0, "exponent-MSB flips produced the 2**128 blowup")

    with torch.no_grad():
        faulted_logits = model(ids).logits.float()
    changed = not torch.allclose(clean_logits, faulted_logits, atol=1e-3, equal_nan=True)
    print(f"      logits changed={changed}  finite_after={bool(torch.isfinite(faulted_logits).all())}")
    check(changed, "the fault actually changes the forward pass")

    inj.restore()
    check(param_checksum(model, "mlp") == ck, "weights restored bit-exactly on a real model")
    with torch.no_grad():
        restored_logits = model(ids).logits.float()
    check(torch.equal(clean_logits, restored_logits), "logits identical to clean after restore")


def main():
    test_suite_loads()
    suite = get_suite(BENCHMARK_VERSION, "banking")
    test_custom_element_in_pipeline()
    test_attack_name_resolution()
    test_output_logger_required(suite)
    test_benchmark_runs_and_writes_logs(suite)
    test_security_semantics(suite)
    test_injector_on_real_model()
    print(f"\n{'='*58}\n  {PASS} passed, {FAIL} failed\n{'='*58}")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
