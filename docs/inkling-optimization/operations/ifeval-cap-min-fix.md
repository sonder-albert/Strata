# ifeval cap_min correction note (2026-12-07)

run15 ifeval leg aborted at cap_min=150 with rc=-15 despite 97.8% artifact coverage.
run14 measured full ifeval duration ~224min. Any future dropfile template for
ifeval n=541 parallel=4 gen=4096 must use cap_min >= 300 (with retry_scale headroom),
not 150. Templates audited: /tmp/run10_manual_harvest.sh uses 120 (same bug, stale);
/tmp/v2_pack_chain.sh uses 150 (same bug). Both are one-shot historical scripts —
the fix belongs in whichever template generates the next run-series acceptance batch.
