# Hermes: opt-in provider, never a default migration

Hermes supports custom OpenAI-compatible endpoints. Its authoritative configuration
reference is https://hermes-agent.nousresearch.com/docs/user-guide/configuration/;
consult the documentation for the installed version before editing. This recipe
does not edit a real Hermes profile, store credentials or restart a gateway.

Add a **new selectable** provider named `qwen4-astra-songe` using the custom
endpoint editor/configuration supported by your installed Hermes version:

| Field | Required intent |
|---|---|
| Provider name | `qwen4-astra-songe` |
| API type | OpenAI-compatible chat completions |
| Base URL on GPU host | `http://127.0.0.1:7614/v1` |
| Public model in Hermes | `songe/qwen4-astra` |
| Upstream routed model | `qwen4-fp8-abliterated:astra-ft` |
| Client credential if required | reference to a private environment/secret-store value, never inline |

The public alias and qualified routing were measured in this installation; see
[live validation](live-validation.md). Re-check the actual `/v1/models` and
qualified routing in your own installation before selecting a model in Hermes.
Use `hermes config edit` to merge a provider entry, not replace the whole file;
`hermes config check` helps detect stale/unknown settings. Do not paste a raw
private config into an issue. Secret values belong outside version control.

When Hermes runs on another host, forward only the new instance over SSH:

```bash
ssh -N -L 7614:127.0.0.1:7614 dgx-spark
```

This keeps both remote services loopback-only. Do not expose SGLang admin APIs or
old Songe 7613 for convenience. Avoid a local port collision with another process.

Before editing, save `model.default` and `fallback_providers` privately and record
the existing provider list. Add only the new entry, then compare those two
settings byte-for-byte/semantically as appropriate with their saved values. Do
not run a command that sets the global default model/provider. In a new test
session, explicitly select the new provider/model using the installed Hermes
picker; keep normal sessions unchanged. Confirm actual response routing and
run benign real tool tasks in a disposable working directory with minimal
permissions. Model output is not permission to execute privileged tools.

The six real Hermes tasks per variant in benchmarks.md belong to the completed
offline Astra pilot, **not** the new Songe benchmark. A separate installed
AIAgent tool task passed through Songe after native candidate rejection, without
fallback. Adoption/undo and all timeout/cancel paths still need acceptance testing. On rollback, deselect/remove only `qwen4-astra-songe`;
restore no unrelated profiles, defaults, fallbacks or old endpoint histories.
