# Stable campaign controllers

A campaign has one permanent root. New recovery attempts are created at
`attempts/<arm>/attempt_0001`, `attempt_0002`, etc., independently of the current
configuration's location. State and heartbeat live at `controllers/<arm>/`.
`current_<arm>` and `current_<arm>_memory` are stable result/store links;
`current_results.json` and `phase.json` summarize current state.

Old deep recovery directories, results, source candidates and memory remain in
place. `attempts/legacy_index.json` and `legacy_*` links catalog them without
moving or rewriting evidence. The current in-flight attempt may still physically
reside there; only subsequent recovery attempts use the flat layout.

Confirmed worker API timeouts and optimizer wall deadlines preserve the valid
prefix and original starting source, archive failures, reconstruct only the
committed memory prefix and retry. Ordinary candidate failures are not retried.
Repeated failure of the same task triggers an explicit cooldown; unrelated
failures do not accumulate toward a campaign-wide stop or cooldown. GPU waiting
publishes utilization, resident processes and quiet-sample counts every60s.

Controllers hold an exclusive ownership lock, adopt an identified live monitor
on restart, and inspect terminal health before deciding whether to recover. They
refuse to launch over incomplete output whose owner cannot be established. This
also covers the crash window between launching a monitor and publishing its PID.
A separate local guardian restarts dead controllers; it does not blindly restart
`requires_inspection` failures or completed runs. Stable-link observation is
separate from experiment execution. Neither observer nor guardian kills GPU work.

No model/token/search/deadline budget changes are part of this controller change.
The SDK still has at most one retry inside the fixed phase deadline, with read
timeout aligned to it. A controller cannot guarantee a remote API responds within
that deadline. Recovery attempts and their extra infrastructure costs remain
explicit evidence rather than successful-candidate resampling.
