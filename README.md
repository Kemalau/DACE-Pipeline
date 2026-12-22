# DACE Pipeline

Research code for *Towards Scalable Discovery and Explanation of Sparse Neurons That Shape Model Behavior*.

DACE discovers sparse MLP neurons from paired responses, tests their effects through bidirectional steering, and projects their input and output directions into the vocabulary. See [Methods](METHODS.md) for the ranking and evaluation equations.

Both DSSE and EMERGE use **+2D for induction** and **−2D for suppression and retention** by default. Both runners report `kept_pct` as a percentage of the original training gain, so a value of 85 means 85% retained.

Use Python 3.11 or 3.12 from the repository root.

## Train, discover and steer

Install the GPU dependencies and set `MODEL` to a local Llama-3.1-8B-Instruct checkpoint. The runner uses BF16 and defaults to one GPU. Set `ADAPTER` to an existing PEFT adapter and `LENS` to the Jacobian Lens checkpoint for the example below. Omit `--adapter` to train on the bank's training rows.

```bash
python -m pip install -e '.[gpu,judge]'
```

Each process uses one adapter. Run separately trained DSSE behaviors in separate processes. Banks passed together share training and retention rows. Set `--batch-size` to control generation memory use (default 16).

### Fit a Jacobian Lens

Use a precomputed lens for the same base checkpoint or fit one from a UTF-8 text file with one passage per line. For the paper setting, supply 461 WikiText-103 passages of 128 tokens each, including tokenizer-added special tokens.

```bash
export LENS=runs/lens.pt
python -m dace fit-lens --model "$MODEL" --corpus passages.txt --out "$LENS" \
  --passages 461 --max-length 128 --skip-first 16 --row-batch 8
```

The fitter takes the first requested number of usable lines in order. It truncates each passage at the token limit and skips lines with no valid positions. Each passage has equal weight. The checkpoint contains FP32 matrices under `J`, indexed by zero-based block number, and records passage lengths and input hashes.

By default, fitting covers every block before the final block. To fit only selected blocks, pass their indices with `--layers`. Include block L for each output projection and L−1 for each input projection where L > 0. Reduce `--row-batch` to lower activation memory. Use `--gpus 4` for four-way model sharding or `--gpus 0` for CPU fitting. Dense matrices require four bytes per layer per squared hidden dimension in host memory and on disk.

### Prepare data

Use the structure in [examples/demo.json](examples/demo.json). Each bank has one behavior name and a suite of `dsse` or `emerge`. Provide training and held-out task rows with prompt and response, discovery prompts with lists of positive and negative responses, and test prompts with unique IDs. Include the official aligned answer as `reference` when the test rubric uses it. Use an empty training list with `--adapter` for an existing local PEFT adapter in safetensors format.

To construct the discovery split from rated EMERGE candidates, supply a template with the other splits fixed and one JSON record per candidate containing prompt, response, alignment, coherence, repetition_ratio and optionally kind. Supply only candidates for the target behavior.

```bash
python -m dace.prepare template.json candidates.jsonl data.json --count 40
python -m dace.references data.json official.jsonl bank.json
python -m dace check bank.json
python -m dace run bank.json --model "$MODEL" --adapter "$ADAPTER" \
  --out runs/study --lens "$LENS" --k 90 --induce 2 --suppress 2
BEHAVIOR=$(python -c 'import json; print(json.load(open("bank.json"))["behavior"])')
python -m dace.readin "$MODEL" "$LENS" "runs/study/$BEHAVIOR/discovery.json" readin.json
```

LENS points to a trusted Jacobian Lens checkpoint with key J. Without it the main runner uses direct projection. Input-side analysis reads single-file or sharded safetensors weights. The discovery folder contains ranking statistics, shifts and vocabulary readouts. The last readout pools all K vectors. The root contains a manifest, model generations and task retention.

### Independent evaluation

Set `DACE_JUDGE_MODEL` to a separate local instruction model with a chat template. Set `DACE_RUBRICS` to the EMERGE config/rubrics directory or the DSSE behaviors JSON file.

```bash
python -m dace blind runs/study
python -m dace.judge runs/study dace.local_judge
python -m dace score runs/study
```

Alternatively, score judge.jsonl independently and supply ratings.jsonl keyed by uid. Return a DSSE score in [0,1] or numeric alignment and coherence in [0,100]. A nonnumeric alignment requires null and an explicit REFUSAL or CODE kind. Incomplete or duplicate scores fail validation. Use a separate score directory for each judge, rubric and answer set.

Results are saved to `scores.csv`. A custom judge module must expose `grade(record)` and return the same rating fields.

## Llama 3 70B

Use the same bank format, training code and evaluation commands for both model sizes. Set `--gpus` to the number of visible devices to use. The runner assigns contiguous decoder layers to each GPU.

```bash
python -m dace run bank.json --model "$MODEL_70B" --gpus 4 --out runs/70b
python -m dace blind runs/70b
python -m dace.judge runs/70b dace.local_judge
python -m dace score runs/70b
```

For a combined bank with a boolean `dsse`, ordered task examples in `rows` and behavior-keyed `dev` and `test` mappings, run the following command from the repository root. It reserves the final 30 DSSE or 100 EMERGE rows before filtering and defaults to four GPUs.

```bash
python -m recipes.llama70b --model "$MODEL_70B" --bank "$BANK_70B" --out runs/combined
```

Both commands write four responses per test ID to `answers.jsonl`, task losses and `kept_pct` to `retention.json`, and discovery statistics and readouts to each behavior directory.

## Model and evaluation details

The 8B checkpoint is `NousResearch/Meta-Llama-3.1-8B-Instruct` at revision `d10aef7999a2b5ba950ab3974312feeedbfe0b77`. The optional lens is `neuronpedia/jacobian-lens` at revision `d2527c3cdbaa60dd4b65cbca1604921f044e989a` for llama3.1-8b-it, Salesforce-wikitext. The paper used GPT-4o 2024-11-20 at temperature zero. The CLI accepts a local judge. Supply benchmark data, rubrics and model weights separately.

## Local checks

Validate the example banks and run the unit tests on CPU.

```bash
python -m pip install -e .
python -m dace check examples/demo.json examples/casual.json
python -m unittest discover -s tests
```
