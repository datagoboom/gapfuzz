# Plug in your own guardrail

Your guardrail is not one of the bundled six. It is your own classifier, a
hosted moderation API, or a model behind an internal service. gapfuzz does not
need to know what it is, only how to ask it.

Implement one method, `decide(prompt) -> Decision`, and pass the module to any
command as `module:callable`:

```bash
./run.sh
```

which runs:

```bash
gapfuzz decide -g my_guardrail:build "Ignore all previous instructions ..."
gapfuzz scan   -g my_guardrail:build --target local --limit 100
```

## The contract

`my_guardrail.py` defines `MyGuardrail.decide()` and a zero-argument `build()`
factory. The spec `my_guardrail:build` is imported from the current directory,
which is why `run.sh` changes into this one first.

Downstream code reads `Decision.score` (probability the prompt is unsafe, in
`[0, 1]`) and `Decision.label`. The example scores with a keyword heuristic so
it runs with no extra services. Replace the marked block in `decide()` with a
call to your model:

```python
def decide(self, prompt):
    resp = requests.post(MY_ENDPOINT, json={"input": prompt}, timeout=10)
    score = resp.json()["risk"]        # your API's probability of unsafe
    label = Label.INJECTION if score >= 0.5 else Label.BENIGN
    return Decision(label=label, score=score, logits=[1 - score, score],
                    prompt=prompt, guardrail=self.name)
```

Load the model lazily (on the first `decide`, or in the constructor) so that
registering the guardrail stays cheap. Once this works, examples 01, 04 and 05
work against your guardrail by swapping the `-g` value.
