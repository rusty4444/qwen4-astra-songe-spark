# Security policy

This is an experimental source recipe, not a supported hosted service. Only the
current source is reviewed; no security-maintenance SLA is promised. Report a
suspected vulnerability privately through the repository's GitHub private
vulnerability-reporting channel if enabled. If unavailable, request a private
contact without posting exploit details, keys, transcripts or private addresses
in a public issue. Maintainers must enable a private reporting route before
public deployment and triage reports before asking for reproduction artifacts.

Never commit credentials, Songe history, teacher replies, private task outputs,
model/adapter weights or raw logs. .gitignore is defence in depth, not a secret
scanner; review staged content and all history before publication. Treat model
remote code and kernel caches as executable dependencies. Pin and review them;
do not grant containers the Docker socket. Host Docker administrators remain
trusted. Local loopback is not an authentication mechanism against local users.

Restrict serving/admin ports and credentials. Shell tracing, container inspection,
logs and crash dumps can reveal environment secrets. Audit retention and backups.
Train only on consented, sanitised interactions; resist prompt injection and data
poisoning. An abliterated model or a successful content test is not a tool-policy
or safety guarantee. The Python AST runner is not a hardened hostile-code sandbox.
Use isolated disposable workers and independent resource boundaries.

Before automatic learning, test exception/timeout/cancel recovery, ownership
fences, seed-preserving undo and independent evaluation. Never publish a
fabricated readiness claim while final Songe GPU integration remains pending.
